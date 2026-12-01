"""H-B variants (T004 = B1, T005 = B2), each one change on top of v1.1. Needs visibility.npz (visibility.py).

python resist.py <run_dir> b1    before GVHMR's network: keypoints marked hidden get confidence 0 in
                                 gvhmr/clip/preprocess/vitpose.pt (the original is kept as vitpose_orig.pt), so GVHMR's
                                 own "missing keypoint" token replaces them and its temporal model fills them in from
                                 context. The caller then reruns GVHMR on the cached preprocess.
python resist.py <run_dir> b2    after GVHMR, before world leveling: untrusted frames (no target detected; fewer than
                                 B2_MIN_VISIBLE = 0.5 of its 17 keypoints visible per visibility.py; or fewer than
                                 B2_EDGE_VISIBLE = 0.7 visible while its box touches an image edge) stop following the
                                 network. Body pose and orientation hold the last trusted frame (the first one for a
                                 clip that starts absent); the pelvis keeps its last velocity, decaying with a 0.5 s time
                                 constant; when the person reappears the output blends back over 9 frames (0.3 s).
                                 The original result is kept as gvhmr/clip/hmr4d_results_raw.pt.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

FPS, BLEND, TAU_S = 30, 9, 0.5


def b1(run):
    pre = run / "gvhmr/clip/preprocess"
    orig = pre / "vitpose_orig.pt"
    if not orig.exists():
        shutil.copyfile(pre / "vitpose.pt", orig)
    kp = torch.load(orig, map_location="cpu")
    hidden = torch.from_numpy(np.load(run / "visibility.npz")["kp_hidden"][:len(kp)])
    kp = kp.clone(); kp[..., 2][hidden] = 0.0
    torch.save(kp, pre / "vitpose.pt")
    return dict(variant="b1", keypoints_zeroed=int(hidden.sum()), of=int(hidden.numel()))


def slerp_rows(a, b, w):  # per-joint rotation interpolation between rotvec arrays a, b (J,3) with weight w
    out = []
    for j in range(len(a)):
        s = Slerp([0, 1], Rotation.from_rotvec([a[j], b[j]]))
        out.append(s([w]).as_rotvec()[0])
    return np.array(out)


def b2(run):
    clip = run / "gvhmr/clip"
    raw = clip / "hmr4d_results_raw.pt"
    if not raw.exists():
        shutil.copyfile(clip / "hmr4d_results.pt", raw)
    pred = torch.load(raw, map_location="cpu", weights_only=True)
    g = pred["smpl_params_global"]
    vis = np.load(run / "visibility.npz")
    n = len(g["transl"])
    # untrusted frames: no detection at all, or fewer than B2_MIN_VISIBLE of the 17 keypoints actually visible
    # (T005 rerun: the first run used no-detection only, which almost never fired because a person leaving the frame
    # is still detected as a sliver of body)
    min_vis = float(os.environ.get("B2_MIN_VISIBLE", "0.5"))
    edge_vis = float(os.environ.get("B2_EDGE_VISIBLE", "0.7"))   # stricter when the box is cut by an image edge
    frac = 1 - vis["kp_hidden"][:n].mean(1)
    absent = vis["absent"][:n] | (frac < min_vis) | (vis["edge"][:n] & (frac < edge_vis))
    for i in range(1, n - 2):                         # close 1-2 frame trusted gaps inside an untrusted stretch
        if not absent[i] and absent[i - 1]:
            j = i
            while j < n and not absent[j] and j - i < 2: j += 1
            if j < n and absent[j] and j - i <= 2: absent[i:j] = True
    if not absent.any() or absent.all():
        torch.save(pred, clip / "hmr4d_results.pt")
        return dict(variant="b2", held_frames=0, note="no absent frames" if not absent.any() else "target never present")
    T = len(absent)
    orient = g["global_orient"].numpy().astype(float); pose = g["body_pose"].numpy().astype(float).reshape(T, -1, 3)
    transl = g["transl"].numpy().astype(float)
    new_o, new_p, new_t = orient.copy(), pose.copy(), transl.copy()
    held = np.zeros(T, bool); t = 0
    while t < T:
        if not absent[t]:
            t += 1; continue
        s = t
        while t < T and absent[t]:
            t += 1
        e = t                                            # absent run [s, e)
        k = s - 1 if s > 0 else e                        # last trusted frame (or the first one after a leading run)
        if k >= T:
            break
        v = (transl[k] - transl[max(k - 10, 0)]) / max(k - max(k - 10, 0), 1) if s > 0 else np.zeros(3)
        for i in range(s, e):
            new_o[i], new_p[i] = orient[k], pose[k]
            if s > 0:
                n = i - k
                new_t[i] = transl[k] + v * TAU_S * FPS * (1 - np.exp(-n / (TAU_S * FPS)))  # decaying drift
            else:
                new_t[i] = transl[k]
            held[i] = True
        for j in range(BLEND):                           # blend back into the network output after the run
            i = e + j
            if i >= T or absent[i]:
                break
            w = (j + 1) / (BLEND + 1)
            src_t = new_t[e - 1] + (new_t[e - 1] - new_t[e - 2] if e - 2 >= s else 0)
            new_o[i] = slerp_rows(new_o[e - 1][None], orient[i][None], w)[0]
            new_p[i] = slerp_rows(new_p[e - 1], pose[i], w)
            new_t[i] = (1 - w) * src_t + w * transl[i]
    g2 = dict(g)
    g2["global_orient"] = torch.tensor(new_o, dtype=g["global_orient"].dtype)
    g2["body_pose"] = torch.tensor(new_p.reshape(T, -1), dtype=g["body_pose"].dtype)
    g2["transl"] = torch.tensor(new_t, dtype=g["transl"].dtype)
    pred["smpl_params_global"] = g2
    torch.save(pred, clip / "hmr4d_results.pt")
    return dict(variant="b2", min_visible=min_vis, edge_visible=edge_vis, held_frames=int(held.sum()), untrusted_runs=int(np.sum(np.diff(np.r_[0, absent.astype(int)]) == 1)))


if __name__ == "__main__":
    run, mode = Path(sys.argv[1]), sys.argv[2]
    info = b1(run) if mode == "b1" else b2(run)
    (run / f"resist_{mode}.json").write_text(json.dumps(info) + "\n")
    print(run.name, json.dumps(info), flush=True)
