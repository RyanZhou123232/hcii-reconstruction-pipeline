"""T003: turn GVHMR's world so its "up" is the true up, without rerunning GVHMR.

python level_world.py <run_dir> <gravity|floor>
GVHMR estimates the direction of gravity itself; in T001 its world floor was tilted by 1.7-5 deg, so walking people
drift up or down. This rotates the whole world-frame body (global_orient and the pelvis path) by one rotation about
the first frame's pelvis, so the body pose itself is unchanged.
  gravity  (F1) true up from the robot: the odometry map is level (planar wheel odometry; the IMU showed the base
           within ~1 deg of level), and map_from_camera holds the ZED2 mounting from tf_static, so the true up in the
           camera frame is known. It is moved into GVHMR's world with GVHMR's frame-0 camera pose.
  floor    (F2) true up from the person: fit a plane to the lowest body point over the clip (iteratively dropping the
           highest residuals, i.e. lifted feet) and make it horizontal. Skipped (identity) when the person moves
           less than 1 m or the plane explains less than half of the height variation.
The original result is kept as gvhmr/clip/hmr4d_results_orig.pt; the leveled one replaces hmr4d_results.pt, so the
normal export / retarget / viewer steps run unchanged. Diagnostics go to <run_dir>/level_world.json.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from hmr4d.utils.smplx_utils import make_smplx

UP = np.array([0.0, 1.0, 0.0])


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def main(run, mode):
    clip = run / "gvhmr/clip"
    orig = clip / "hmr4d_results_orig.pt"
    if not orig.exists():
        shutil.copyfile(clip / "hmr4d_results.pt", orig)
    pred = torch.load(orig, map_location="cpu", weights_only=True)
    glob, cam = pred["smpl_params_global"], pred["smpl_params_incam"]
    body = make_smplx("supermotion").eval()
    with torch.inference_mode():
        out = body(**glob)
    verts = out.vertices.numpy().astype(float); pelvis = out.joints[:, 0].numpy().astype(float)
    Rg = Rotation.from_rotvec(glob["global_orient"].numpy()).as_matrix()
    Ri = Rotation.from_rotvec(cam["global_orient"].numpy()).as_matrix()
    info = dict(mode=mode)
    if mode == "gravity":
        R_wc0 = Rg[0] @ Ri[0].T                                   # GVHMR world <- camera at frame 0
        mc = np.load(run / "input/odometry.npz")["map_from_camera"][0][:3, :3]
        up_cam = mc.T @ np.array([0.0, 0.0, 1.0])                 # true up (level map +z) in the camera frame
        up_true = R_wc0 @ up_cam
        R = rot_between(up_true, UP)
    else:
        idx = verts[..., 1].argmin(1); low = verts[np.arange(len(verts)), idx]
        travel = float(np.linalg.norm(pelvis[-1, [0, 2]] - pelvis[0, [0, 2]]))
        keep = np.ones(len(low), bool)
        for _ in range(3):                                        # drop lifted feet: residuals above the plane
            A = np.c_[low[keep, 0], low[keep, 2], np.ones(keep.sum())]
            coef, *_ = np.linalg.lstsq(A, low[keep, 1], rcond=None)
            res = low[:, 1] - np.c_[low[:, 0], low[:, 2], np.ones(len(low))] @ coef
            keep = res <= np.percentile(res, 70)
        A = np.c_[low[:, 0], low[:, 2], np.ones(len(low))]; pred_y = A @ coef
        r2 = 1 - np.var(low[:, 1] - pred_y) / max(np.var(low[:, 1]), 1e-12)
        normal = np.array([-coef[0], 1.0, -coef[1]])
        apply = travel >= 1.0 and r2 >= 0.5
        R = rot_between(normal, UP) if apply else np.eye(3)
        info.update(travel_m=round(travel, 2), plane_r2=round(float(r2), 2), applied=bool(apply))
    info["tilt_corrected_deg"] = round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2)
    # rotate about the frame-0 pelvis: global orientation and pelvis path; SMPL-X rotates the body about its pelvis
    p0 = pelvis[0]
    new_pelvis = (pelvis - p0) @ R.T + p0
    new_glob = dict(glob)
    new_glob["global_orient"] = torch.tensor(Rotation.from_matrix(R @ Rg).as_rotvec(), dtype=glob["global_orient"].dtype)
    new_glob["transl"] = glob["transl"] + torch.tensor(new_pelvis - pelvis, dtype=glob["transl"].dtype)
    with torch.inference_mode():
        check = body(**new_glob).joints[:, 0].numpy()
    assert np.allclose(check, new_pelvis, atol=1e-4), np.abs(check - new_pelvis).max()
    pred["smpl_params_global"] = new_glob
    torch.save(pred, clip / "hmr4d_results.pt")
    (run / "level_world.json").write_text(json.dumps(info) + "\n")
    print(run.name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
