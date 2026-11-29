"""Export GVHMR camera-to-world transforms inferred from its two root poses."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from hmr4d.utils.smplx_utils import make_smplx


def export(run, body, destination):
    prediction = torch.load(run / "gvhmr/clip/hmr4d_results.pt", map_location="cpu", weights_only=True)
    world = prediction["smpl_params_global"]
    camera = prediction["smpl_params_incam"]
    np.testing.assert_allclose(world["body_pose"], camera["body_pose"], atol=1e-5)
    np.testing.assert_allclose(world["betas"], camera["betas"], atol=1e-5)
    with torch.inference_mode():
        camera_pelvis = body(**camera).joints[:, 0].numpy().astype("float64")
    with np.load(run / "gvhmr-world.npz") as stored:
        world_pelvis = stored["joints"][:, 0].astype("float64")
    world_rot = Rotation.from_rotvec(world["global_orient"].numpy()).as_matrix()
    camera_rot = Rotation.from_rotvec(camera["global_orient"].numpy()).as_matrix()
    rotation = world_rot @ camera_rot.transpose(0, 2, 1)
    mat = np.repeat(np.eye(4)[None], len(rotation), axis=0)
    mat[:, :3, :3] = rotation
    mat[:, :3, 3] = world_pelvis - (rotation @ camera_pelvis[..., None])[..., 0]
    np.testing.assert_allclose(
        (mat[:, :3, :3] @ camera_pelvis[..., None])[..., 0] + mat[:, :3, 3], world_pelvis, atol=1e-5)
    with torch.inference_mode():
        selected = np.unique([0, len(rotation) // 2, len(rotation) - 1])
        cam_vertices = body(**{k: v[selected] for k, v in camera.items()}).vertices.numpy()
        world_vertices = body(**{k: v[selected] for k, v in world.items()}).vertices.numpy()
    mapped = cam_vertices @ rotation[selected].transpose(0, 2, 1) + mat[selected, None, :3, 3]
    np.testing.assert_allclose(mapped, world_vertices, atol=2e-4)
    np.savez_compressed(destination / (run.name + ".npz"), T_world_cam=mat, joints=world_pelvis)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)  # version2: one run directory
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    export(args.run, make_smplx("supermotion").eval(), args.destination)
