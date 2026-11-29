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
np.savez(out / "gvhmr-world.npz", verts=result.vertices.numpy().astype(np.float16),
         joints=result.joints.numpy(), faces=np.asarray(body.faces), camera_forward=cam[:,2])
