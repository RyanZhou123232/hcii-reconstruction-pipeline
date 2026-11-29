"""GVHMR world output per frame: SMPL-X vertices and joints, plus the frame-0 camera pose.

python export_gv.py <run_dir> <out_dir>
"""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from hmr4d.utils.smplx_utils import make_smplx

torch.set_num_threads(4)
run, out = map(Path, sys.argv[1:3])
pred = torch.load(run / "gvhmr/clip/hmr4d_results.pt", map_location="cpu", weights_only=True)
body = make_smplx("supermotion").eval()
with torch.inference_mode():
    result = body(**pred["smpl_params_global"])
world, incam = (pred["smpl_params_"+key]["global_orient"][0].numpy() for key in ("global","incam"))
cam = Rotation.from_rotvec(world).as_matrix() @ Rotation.from_rotvec(incam).as_matrix().T
# Camera pose in GVHMR's world at frame 0, from the two root poses of the same body (world and in-camera). This is the
# only GVHMR camera pose V1 uses: it anchors the robot's odometry path in GVHMR's world (viewer/build_viewer_data.py).
with torch.inference_mode():
    incam_pelvis0 = body(**{k: v[:1] for k, v in pred["smpl_params_incam"].items()}).joints[0, 0].numpy().astype(float)
camera0 = np.eye(4); camera0[:3, :3] = cam
camera0[:3, 3] = result.joints[0, 0].numpy().astype(float) - cam @ incam_pelvis0
np.savez(out / "gvhmr-world.npz", verts=result.vertices.numpy().astype(np.float16),
         joints=result.joints.numpy(), faces=np.asarray(body.faces), camera_forward=cam[:,2], world_from_camera0=camera0)
