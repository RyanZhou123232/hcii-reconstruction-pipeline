"""Write an orbitable mesh sequence of GVHMR's native SMPL-X world output (gvhmr-world.npz from export_gv.py).

python export_native.py <run_dir> <out_dir>
"""
import json
from pathlib import Path
import sys

import numpy as np



def export(run, output):
    meta = json.loads((run / "input/metadata.json").read_text())
    count = meta["frame_count"]
    with np.load(run / "gvhmr-world.npz") as body:
        verts = body["verts"].astype("float32")
        pelvis = body["joints"][0, 0]
        faces = body["faces"]
        camera = body["camera_forward"]
    axes = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    assert len(verts) == count and np.isfinite(verts).all()
    assert faces.min() >= 0 and faces.max() < verts.shape[1] < 65536
    forward = axes @ camera
    angle = np.pi / 2 - np.arctan2(forward[1], forward[0])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ axes
    shift = rotation @ pelvis
    shift[2] = 0
    verts = (verts @ rotation.T - shift)[..., [0, 2, 1]]
    verts[..., 2] *= -1
    lower, upper = verts.min(axis=(0, 1)), verts.max(axis=(0, 1))
    center = (lower + upper) / 2
    scale = max(.0001, float(np.abs(verts - center).max()) / 32760)
    np.rint((verts - center) / scale).astype("<i2").tofile(output / "motion.bin")
    faces.astype("<u2").tofile(output / "faces.bin")
    info = {"frames": count, "fps": meta["fps"], "vertices": verts.shape[1],
            "origin": center.tolist(), "scale": scale, "bounds": [lower.tolist(), upper.tolist()]}
    (output / "mesh.json").write_text(json.dumps(info) + "\n")


if __name__ == "__main__":
    run, output = sys.argv[1:]
    export(Path(run), Path(output))
