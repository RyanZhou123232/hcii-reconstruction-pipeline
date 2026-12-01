"""T007 (H-H) and T008 (H-I): use FAB's single-frame output to help GVHMR. Needs fab_frames.npz (fab_frames.py).

python fab_assist.py <run_dir> kp     T007, before GVHMR's network: GVHMR's 2D input (gvhmr/clip/preprocess/vitpose.pt,
                                      COCO-17 x, y, conf) becomes FAB's keypoints, with FAB's P(visible) as the confidence,
                                      so occluded and out-of-crop joints fall below 0.5 and GVHMR's "missing" token takes
                                      them. Keypoints FAB places outside the 640x360 frame (an out-of-shot head, feet below
                                      the frame; FAB still says ~0.5 visible there) are marked missing too. ViTPose is kept
                                      as vitpose_orig.pt; frames FAB missed keep ViTPose. The caller
                                      reruns GVHMR on the cached preprocess (image features unchanged).
python fab_assist.py <run_dir> fuse   T008, after GVHMR, before world leveling: on frames where fewer than FUSE_MIN_VISIBLE
                                      (0.6) of FAB's 17 keypoints are visible (P > 0.5 and inside the frame), the body pose comes from FAB's SMPL
                                      fit (joints 1-21 map one to one onto SMPL-X's body_pose) and the root orientation from
                                      FAB's camera-frame orientation carried into GVHMR's world with GVHMR's own camera for
                                      that frame. GVHMR keeps the trajectory, betas and every other frame; 5-frame blends at
                                      each switch. The original is kept as gvhmr/clip/hmr4d_results_raw.pt.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

BLEND = 5


def kp(run):
    pre = run / "gvhmr/clip/preprocess"
    orig = pre / "vitpose_orig.pt"
    if not orig.exists():
        shutil.copyfile(pre / "vitpose.pt", orig)
    vp = torch.load(orig, map_location="cpu").clone()
    f = np.load(run / "fab_frames.npz")
    ok = torch.from_numpy(f["ok"][:len(vp)])
    vp[ok, :, :2] = torch.from_numpy(f["kp17"][:len(vp)][f["ok"][:len(vp)]]).to(vp.dtype)
    vp[ok, :, 2] = torch.from_numpy(f["vis17"][:len(vp), :, 0][f["ok"][:len(vp)]]).to(vp.dtype)
    W, H = 640, 360
    out = (vp[..., 0] < 0) | (vp[..., 0] > W - 1) | (vp[..., 1] < 0) | (vp[..., 1] > H - 1)
    vp[..., 2][ok[:, None] & out] = 0.0
    torch.save(vp, pre / "vitpose.pt")
    low = (vp[ok, :, 2] <= 0.5).float().mean().item()
    return dict(variant="kp", frames_from_fab=int(ok.sum()), of=len(vp), share_marked_missing=round(low, 3))


def slerp(a, b, w):
    return Slerp([0, 1], Rotation.from_rotvec(np.stack([a, b])))([w]).as_rotvec()[0]


def fuse(run):
    clip = run / "gvhmr/clip"
    raw = clip / "hmr4d_results_raw.pt"
    if not raw.exists():
        shutil.copyfile(clip / "hmr4d_results.pt", raw)
    pred = torch.load(raw, map_location="cpu", weights_only=True)
    g, c = pred["smpl_params_global"], pred["smpl_params_incam"]
    T = len(g["transl"])
    f = np.load(run / "fab_frames.npz")
    min_vis = float(os.environ.get("FUSE_MIN_VISIBLE", "0.6"))
    kp = f["kp17"][:T]   # visible = P(visible) > 0.5 and inside the frame (FAB gives ~0.5 to an out-of-shot head; see kp)
    inside = (kp[..., 0] >= 0) & (kp[..., 0] <= 639) & (kp[..., 1] >= 0) & (kp[..., 1] <= 359)
    use = f["ok"][:T] & (((f["vis17"][:T, :, 0] > 0.5) & inside).mean(1) < min_vis)
    if not use.any():
        torch.save(pred, clip / "hmr4d_results.pt")
        return dict(variant="fuse", fused_frames=0)
    Rg = Rotation.from_rotvec(g["global_orient"].numpy()).as_matrix()
    Ri = Rotation.from_rotvec(c["global_orient"].numpy()).as_matrix()
    R_wc = Rg @ np.transpose(Ri, (0, 2, 1))                         # GVHMR world <- camera, per frame
    fab_orient = Rotation.from_rotvec(f["smpl_pose"][:T, :3]).as_matrix()
    fab_world = Rotation.from_matrix(R_wc @ fab_orient).as_rotvec()
    fab_body = f["smpl_pose"][:T, 3:66].reshape(T, 21, 3)
    go = g["global_orient"].numpy().astype(float).copy(); bp = g["body_pose"].numpy().astype(float).reshape(T, 21, 3).copy()
    hard = use.astype(float)                                       # 1 on fused frames, ramped down over the neighbours
    ramp = np.convolve(np.pad(hard, BLEND // 2, mode="edge"), np.ones(BLEND) / BLEND, mode="valid")
    w = np.maximum(hard, ramp)
    for t in range(T):
        if w[t] <= 0 or not f["ok"][t]:
            continue
        go[t] = slerp(go[t], fab_world[t], w[t])
        bp[t] = np.stack([slerp(bp[t, j], fab_body[t, j], w[t]) for j in range(21)])
    g2 = dict(g)
    g2["global_orient"] = torch.tensor(go, dtype=g["global_orient"].dtype)
    g2["body_pose"] = torch.tensor(bp.reshape(T, -1), dtype=g["body_pose"].dtype)
    pred["smpl_params_global"] = g2
    torch.save(pred, clip / "hmr4d_results.pt")
    return dict(variant="fuse", min_visible=min_vis, fused_frames=int(use.sum()), blended_frames=int((w > 0).sum()))


if __name__ == "__main__":
    run, mode = Path(sys.argv[1]), sys.argv[2]
    info = kp(run) if mode == "kp" else fuse(run)
    (run / f"fab_assist_{mode}.json").write_text(json.dumps(info) + "\n")
    print(run.name, json.dumps(info), flush=True)
