"""Turn GVHMR's world output into the playback file the Rocketbox retarget reads.

python prepare_motion.py <run_dir> gvhmr
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body_models import load_smplx_npz

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("pipeline", choices=("gvhmr",))
args = parser.parse_args()
run = args.run
meta = json.loads((run / "input/metadata.json").read_text())
count, fps = meta["frame_count"], meta["fps"]
info = json.loads((run / "scene_info.json").read_text())
parents = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
import os
import torch

# SMPL-X model files of the GVHMR install (third_party); override with GVHMR_HOME
gv_path = Path(os.environ.get("GVHMR_HOME", "/tmp/acme-gvhmr-smoke.qKdu7cvm/upstream")) / "inputs/checkpoints/body_models"
model = load_smplx_npz(gv_path / "smplx/SMPLX_NEUTRAL.npz")
data = torch.load(run / "gvhmr/clip/hmr4d_results.pt", map_location="cpu", weights_only=True)
glob, cam = (data["smpl_params_" + key] for key in ("global", "incam"))
pose = np.hstack((glob["global_orient"], glob["body_pose"]))
betas = glob["betas"].numpy()
shaped_pelvis = model["J_regressor"][0] @ model["v_template"]
pelvis_shape_delta = np.einsum("v,vci->ic", model["J_regressor"][0], model["shapedirs"][..., :betas.shape[-1]])
pelvis = shaped_pelvis + betas @ pelvis_shape_delta + glob["transl"].numpy()
native_up = np.array([0., 1., 0.])
camera_rotation = Rotation.from_rotvec(glob["global_orient"][0]).as_matrix() @ Rotation.from_rotvec(cam["global_orient"][0]).as_matrix().T
to_z_up = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

assert pose.shape == (count, 66) and pelvis.shape == (count, 3)
assert np.isfinite(pose).all() and np.isfinite(pelvis).all()
betas = np.median(betas, axis=0) if betas.ndim > 1 else betas
rest = model["J_regressor"] @ (model["v_template"] + np.einsum("vci,i->vc", model["shapedirs"][..., :len(betas)], betas))
rest_offsets = rest[:22] - rest[parents]
assert rest_offsets[1, 0] > 0 and rest_offsets[15, 1] > 0
optical_forward = camera_rotation[:, 2]
horizontal_forward = to_z_up @ (optical_forward - (optical_forward @ native_up) * native_up)
yaw = np.arctan2(*info["heading"][::-1]) - np.arctan2(horizontal_forward[1], horizontal_forward[0])
align = Rotation.from_rotvec([0, 0, yaw]).as_matrix() @ to_z_up
rotations = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(count, 22, 3, 3)
rotations[:, 0] = align @ rotations[:, 0]
pelvis = pelvis @ align.T
pelvis[:, :2] += np.asarray(info["anchor"]) - pelvis[0, :2]

out = run / "playback" / args.pipeline
out.mkdir(parents=True, exist_ok=True)
timeline = np.arange(count) / fps
np.savez(out / (meta["source_id"] + "_pilot.npz"), robot_t=timeline, pilot_t=timeline,
         pilot_rot=rotations, pilot_rest=rest_offsets, pilot_pelvis=pelvis)
print(args.pipeline, count, "frames; pelvis bounds", pelvis.min(0).round(3), pelvis.max(0).round(3), flush=True)
