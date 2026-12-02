"""T012 / T013: FAB's body on GVHMR's path.

python merge_fab.py <run_dir> <fab_npz> <swap|lock>
<run_dir> is a copy of a v1.1 run (gvhmr/clip/hmr4d_results.pt = GVHMR after the T003 F2 leveling). <fab_npz> is FAB's
world output for the same clip (T011: results/T011/runs/<ep>/native/<ep>.npz; SMPL pose (T, 72), T_world_cam).
The v1.1 result is kept as gvhmr/clip/hmr4d_results_v11.pt; the merged one replaces hmr4d_results.pt, so the normal
deliver / view steps run unchanged.

Both modes (T012 = swap):
  pose       every body joint (1-21) from FAB: SMPL joints 1-21 map one to one onto SMPL-X body_pose.
  facing     FAB's own world orientation, turned into GVHMR's world by ONE rotation per clip: the robust mean of
             GVHMR camera (odometry rotation, after F2) x FAB camera^-1 over all frames, leaving out frames whose
             residual exceeds 3x median + 2 deg (twice). Per-frame camera-frame transfer was tried first and dropped:
             FAB's world orientation is smooth across ViPE's single-frame camera spikes (~25 deg in and out), so
             undoing FAB's camera per frame put those spikes into the body (engr_elev_5_51, 1_34_69).
  path       only GVHMR's horizontal pelvis path (x, z); body shape = GVHMR's SMPL-X betas.
  height     every frame the merged body's lowest vertex is put on GVHMR's floor (the median of v1.1's per-frame
             lowest vertex), lightly smoothed (Gaussian, sigma 1 frame).
lock (T013), on top of swap; FAB's legs are never changed:
  planted    from FAB's own feet: a foot is planted when its lowest vertex is within PLANT_H of the floor and it moves
             slower than PLANT_V horizontally; gaps up to 2 frames are bridged, runs shorter than 3 frames dropped.
  pelvis     while a foot is planted the pelvis moves so that foot stays put (the foot's step relative to the pelvis,
             negated; both feet planted: their mean); with no foot planted it moves with GVHMR's pelvis. The path is
             then pulled back to GVHMR's: the drift (path - GVHMR path) low-passed with a Gaussian of PULL_SIGMA frames
             is subtracted, so over a second or more the person follows GVHMR, frame to frame the planted foot.
The in-camera result gets the merged orientation seen through GVHMR's camera and FAB's pose, and its translation is shifted by one constant so
the frame-0 camera pose that places the robot (export_gv.py) is exactly v1.1's.
Diagnostics go to <run_dir>/merge_fab.json.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from hmr4d.utils.smplx_utils import make_smplx

PLANT_H, PLANT_V, PULL_SIGMA = 0.03, 1.0, 15.0
FPS = 30.0
body = make_smplx("supermotion").eval()


def fk(params):
    with torch.inference_mode():
        o = body(**{k: torch.as_tensor(np.asarray(v), dtype=torch.float32) for k, v in params.items()})
    return o.vertices.numpy().astype(float), o.joints.numpy().astype(float)


def runs(mask):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(idx[::2], idx[1::2]))   # [start, end)


def clean(mask, gap=2, min_len=3):
    m = mask.copy()
    for s, e in runs(~m):
        if s > 0 and e < len(m) and e - s <= gap:
            m[s:e] = True
    for s, e in runs(m):
        if e - s < min_len:
            m[s:e] = False
    return m


def foot_vertices():
    """SMPL-X vertices skinned mostly to each foot (ankle + toe-base joints)."""
    a = body.bm.lbs_weights.argmax(1).numpy()
    return {"L": np.isin(a, [7, 10]), "R": np.isin(a, [8, 11])}


def main(run, fab_path, mode):
    clip = run / "gvhmr/clip"
    keep = clip / "hmr4d_results_v11.pt"
    if not keep.exists():
        shutil.copyfile(clip / "hmr4d_results.pt", keep)
    pred = torch.load(keep, map_location="cpu", weights_only=True)
    g, c = pred["smpl_params_global"], pred["smpl_params_incam"]
    T = len(g["transl"])
    fab = np.load(fab_path, allow_pickle=True)
    assert len(fab["frames"]) == T and (fab["frames"] == np.arange(T)).all(), (len(fab["frames"]), T)

    Rg = Rotation.from_rotvec(g["global_orient"].numpy()).as_matrix()
    Ri = Rotation.from_rotvec(c["global_orient"].numpy()).as_matrix()
    R_wc = Rg @ np.transpose(Ri, (0, 2, 1))                                   # GVHMR world <- camera, per frame
    R_fc = fab["T_world_cam"][:, :3, :3]                                      # FAB world <- camera
    R_fab = Rotation.from_rotvec(fab["pose"][:, :3]).as_matrix()               # FAB world orientation
    cand = R_wc @ np.transpose(R_fc, (0, 2, 1))                                # GVHMR world <- FAB world, per frame
    keep_f = np.ones(T, bool)
    for it in range(3):
        U, _, Vt = np.linalg.svd(cand[keep_f].sum(0))
        A = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        res = np.degrees(Rotation.from_matrix(np.transpose(cand, (0, 2, 1)) @ A).magnitude())
        if it < 2:
            keep_f = res <= 3 * np.median(res) + 2.0
    world = A @ R_fab
    jump = np.degrees(Rotation.from_matrix(np.transpose(world[:-1], (0, 2, 1)) @ world[1:]).magnitude())
    orient = Rotation.from_matrix(world).as_rotvec()
    fab_cam = np.transpose(R_wc, (0, 2, 1)) @ world                            # in-camera, consistent with GVHMR's camera
    pose = fab["pose"][:, 3:66].astype(float)
    betas = g["betas"].numpy().astype(float)
    tr_gv = g["transl"].numpy().astype(float)

    v_gv, _ = fk({k: g[k].numpy() for k in ("global_orient", "body_pose", "betas", "transl")})
    floor = float(np.median(v_gv[..., 1].min(1)))
    v, j = fk(dict(global_orient=orient, body_pose=pose, betas=betas, transl=tr_gv))
    dy = gaussian_filter1d(floor - v[..., 1].min(1), 1.0, mode="nearest")
    tr = tr_gv.copy(); tr[:, 1] += dy
    v[..., 1] += dy[:, None]; j[..., 1] += dy[:, None]
    info = dict(ep=run.name, mode=mode, frames=T, fab_valid=round(float(fab["valid"].mean()), 3),
                facing_frame_jump_deg=dict(max=round(float(jump.max()), 1), frames_over_15=int((jump > 15).sum())),
                fab_to_gvhmr_rotation_residual_deg=dict(median=round(float(np.median(res)), 1), max=round(float(res.max()), 1),
                                                       frames_left_out=int((~keep_f).sum())),
                height_shift_cm=dict(median=round(float(np.median(dy)) * 100, 1), p5=round(float(np.percentile(dy, 5)) * 100, 1),
                                     p95=round(float(np.percentile(dy, 95)) * 100, 1)))

    if mode == "lock":
        fv = foot_vertices()
        feet = {}
        for s, jid in (("L", [7, 10]), ("R", [8, 11])):
            h = v[:, fv[s], 1].min(1) - floor
            pos = j[:, jid][:, :, [0, 2]].mean(1)                              # ankle + toe base, horizontal
            spd = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) * FPS]
            planted = clean((h < PLANT_H) & (spd < PLANT_V))
            feet[s] = dict(rel=pos - j[:, 0, [0, 2]], planted=planted, slide_before=spd)
        p_gv = j[:, 0, [0, 2]].copy()                                          # pelvis, horizontal (= GVHMR's)
        p = p_gv.copy()
        for t in range(1, T):
            steps = [-(f["rel"][t] - f["rel"][t - 1]) for f in feet.values() if f["planted"][t] and f["planted"][t - 1]]
            p[t] = p[t - 1] + (np.mean(steps, axis=0) if steps else p_gv[t] - p_gv[t - 1])
        drift = p - p_gv
        p = p - gaussian_filter1d(drift, PULL_SIGMA, axis=0, mode="nearest")
        d = p - p_gv
        tr[:, [0, 2]] += d
        for s, f in feet.items():
            pos = f["rel"] + p
            spd = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1) * FPS]
            m = f["planted"]
            info[f"foot_{s}"] = dict(planted_share=round(float(m.mean()), 2),
                                     planted_speed_cm_s_before=round(float(f["slide_before"][m].mean() * 100), 1) if m.any() else None,
                                     planted_speed_cm_s_after=round(float(spd[m].mean() * 100), 1) if m.any() else None)
        info["path_change_from_gvhmr_cm"] = dict(median=round(float(np.median(np.linalg.norm(d, axis=1))) * 100, 1),
                                                 max=round(float(np.linalg.norm(d, axis=1).max()) * 100, 1))
        info["params"] = dict(PLANT_H=PLANT_H, PLANT_V=PLANT_V, PULL_SIGMA=PULL_SIGMA)

    dt = torch.float32
    g2 = dict(global_orient=torch.tensor(orient, dtype=dt), body_pose=torch.tensor(pose, dtype=dt),
              betas=g["betas"].clone(), transl=torch.tensor(tr, dtype=dt))
    # keep v1.1's frame-0 camera (robot placement): camera0 = pelvis_w0 - R_wc0 @ pelvis_c0, so shift the in-camera path
    shift_c = R_wc[0].T @ (tr[0] - tr_gv[0])
    c2 = dict(global_orient=torch.tensor(Rotation.from_matrix(fab_cam).as_rotvec(), dtype=dt), body_pose=torch.tensor(pose, dtype=dt),
              betas=c["betas"].clone(), transl=c["transl"] + torch.tensor(shift_c, dtype=dt))
    pred["smpl_params_global"], pred["smpl_params_incam"] = g2, c2
    torch.save(pred, clip / "hmr4d_results.pt")
    np.savez(run / "merge_fab_diag.npz", facing_jump=np.r_[0, jump], align_residual=res, height_shift=dy,
             **({f"planted_{s}": f["planted"] for s, f in feet.items()} if mode == "lock" else {}))
    (run / "merge_fab.json").write_text(json.dumps(info) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
