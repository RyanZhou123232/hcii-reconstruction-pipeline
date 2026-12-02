"""T010: put FAB world's output (T009) into the robot's odometry world with one similarity transform.

python fab_world_align.py <run_dir> [--robust]
Reads <run_dir>/native/<ep>.npz (FAB world: T_world_cam camera -> FAB world, joints, pose, trans; z-up) and
<run_dir>/input/odometry.npz (map_from_camera, the ZED2 left optical frame in the odometry map, z-up). FAB itself is not
touched: its cameras, body and scene stay consistent with each other; only where the whole thing sits changes.
  rotation     chordal mean of R_map_cam(t) R_fab_cam(t)^T over all frames (the two cameras are the same camera)
  scale        least squares on the camera centres when the robot travels at least MIN_TRAVEL m; otherwise 1
               (FAB's world is already metric after its joint step, and a short path cannot fix a scale)
  translation  least squares on the camera centres, given rotation and scale
--robust (T011): the fit leaves out frames where FAB's camera jumps (ViPE single-frame spikes): after a first fit, frames
whose camera rotation is more than 3x the median + 2 deg off the odometry, or whose camera centre is more than 3x the
median + 0.10 m off, are dropped and the fit is repeated (twice). The output still has every frame.
Writes <run_dir>/aligned.npz (same fields as FAB's export, in the odometry map; the scale moves the body's path, never
its size) and align.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

MIN_TRAVEL = 1.0
ROBUST = False


def main(run):
    ep = run.name
    fab = dict(np.load(run / "native" / f"{ep}.npz", allow_pickle=False))
    odo = np.load(run / "input/odometry.npz")["map_from_camera"]
    fr = np.asarray(fab["frames"]).astype(int)
    Tf = fab["T_world_cam"]
    To = odo[fr]
    cf, co = Tf[:, :3, 3], To[:, :3, 3]
    travel = float(np.linalg.norm(np.diff(co, axis=0), axis=1).sum())

    def fit(keep):
        M = sum(To[i, :3, :3] @ Tf[i, :3, :3].T for i in np.flatnonzero(keep))
        U, _, Vt = np.linalg.svd(M)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        rf = (cf[keep] - cf[keep].mean(0)) @ R.T
        ro = co[keep] - co[keep].mean(0)
        s_ls = float((rf * ro).sum() / max((rf * rf).sum(), 1e-12))
        s = s_ls if travel >= MIN_TRAVEL else 1.0
        t = co[keep].mean(0) - s * cf[keep].mean(0) @ R.T
        return R, s_ls, s, t

    def residuals(R, s, t):
        res = np.linalg.norm(cf @ (s * R).T + t - co, axis=1)
        rot = np.array([np.degrees(Rotation.from_matrix(To[i, :3, :3].T @ R @ Tf[i, :3, :3]).magnitude()) for i in range(len(fr))])
        return res, rot

    keep = np.ones(len(fr), bool)
    R, s_ls, s, t = fit(keep)
    if ROBUST:
        for _ in range(2):
            res, rot = residuals(R, s, t)
            keep = (rot <= 3 * np.median(rot) + 2.0) & (res <= 3 * np.median(res) + 0.10)
            R, s_ls, s, t = fit(keep)
    S = np.eye(4); S[:3, :3] = s * R; S[:3, 3] = t
    out = dict(fab)
    Tw = S @ Tf
    Tw[:, :3, :3] /= s                                     # cameras stay rotations
    out["T_world_cam"] = Tw
    J = fab["joints"]                                      # (T, J, 3); the body keeps its size: only the root path is scaled
    root = J[:, :1] @ (s * R).T + t
    out["joints"] = (J - J[:, :1]) @ R.T + root
    pelvis_off = J[:, 0] - fab["trans"]                    # SMPL rest pelvis offset (constant, not rotated by the body)
    out["trans"] = out["joints"][:, 0] - pelvis_off
    pose = fab["pose"].reshape(len(fr), -1).copy()
    pose[:, :3] = (Rotation.from_matrix(R) * Rotation.from_rotvec(pose[:, :3])).as_rotvec()
    out["pose"] = pose.reshape(fab["pose"].shape)
    out["notes"] = json.dumps({**json.loads(str(fab["notes"])), "aligned_to": "odometry map (input/odometry.npz map_from_camera), "
                               "fab_world_align.py: one similarity transform; z-up"})
    np.savez(run / "aligned.npz", **out)
    res, rot_res = residuals(R, s, t)
    info = dict(ep=ep, frames=len(fr), robust=ROBUST, frames_left_out=int((~keep).sum()), robot_travel_m=round(travel, 2), scale_fit=round(s_ls, 3), scale_used=round(s, 3),
                yaw_deg=round(float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))), 1),
                tilt_deg=round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 1),
                cam_centre_residual_m=dict(median=round(float(np.median(res)), 3), max=round(float(res.max()), 3)),
                cam_rot_residual_deg=dict(median=round(float(np.median(rot_res)), 2), max=round(float(np.max(rot_res)), 2)))
    (run / "align.json").write_text(json.dumps(info) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    ROBUST = "--robust" in sys.argv[2:]
    main(Path(sys.argv[1]))
