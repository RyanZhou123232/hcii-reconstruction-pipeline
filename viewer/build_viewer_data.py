"""Pack one finished version2 run into compact files for the 3D review page.

python build_viewer_data.py <run_dir> <out_dir> gvhmr [<faces_cache.npz>]
Writes <out_dir>/: mesh.bin (int16 vertex positions, decimated native body), faces.bin (uint16), anim.bin (float32
Rocketbox tracks) and scene.json (frame count, fps, mesh dequantization, robot poses in both scenes, track index).

Scenes use three.js conventions: metres, y up.
- native scene: the model's own world, shifted so the first-frame pelvis sits above the origin and the floor is y = 0
- avatar scene: the Rocketbox GLB's own frame (Blender z-up world exported with +Y up)
The Scout Mini is placed once at the first frame from the model's first camera pose and the camera-to-base extrinsic,
then follows the recorded wheel odometry (yaw-only, on the floor). This is the same rule the previous replay used.
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

TARGET_TRIANGLES = 5000
TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # GVHMR y-up world -> z-up (prepare_motion.py)
Z_UP_TO_Y_UP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # z-up -> three.js y-up (glTF export_yup)


def rotvec_to_matrix(r):
    r = np.asarray(r, float); th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def decimate(verts0, faces, cache):
    if cache and Path(cache).is_file():
        with np.load(cache) as c:
            return c["keep"], c["faces"]
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts0.astype(float)), o3d.utility.Vector3iVector(faces))
    small = mesh.simplify_quadric_decimation(TARGET_TRIANGLES)
    sv = np.asarray(small.vertices)
    from scipy.spatial import cKDTree
    keep_idx = cKDTree(verts0).query(sv)[1]          # each decimated vertex follows its nearest original vertex
    keep, remap = np.unique(keep_idx, return_inverse=True)
    f = remap[np.asarray(small.triangles)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if cache:
        np.savez(cache, keep=keep, faces=f)
    return keep, f


def read_glb(path):
    b = Path(path).read_bytes()
    off = 12; chunks = []
    while off < len(b):
        n, t = struct.unpack("<I4s", b[off:off + 8]); chunks.append(b[off + 8:off + 8 + n]); off += 8 + n
    g = json.loads(chunks[0]); data = chunks[1]

    def acc(i):
        a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(data, np.float32, a["count"] * n, start).reshape(a["count"], n)
    return g, acc


def main(run, out, method, cache=None):
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "input/metadata.json").read_text())
    count, fps = meta["frame_count"], meta["fps"]
    odom = np.load(run / "input/odometry.npz")
    with np.load(run / "gvhmr-world.npz") as body:
        verts = body["verts"].astype(np.float32); faces = np.asarray(body["faces"])
        pelvis = body["joints"][:, 0].astype(float)
    with np.load(run / "deliver/gvhmr/model-camera.npz") as cam:
        T_world_cam = cam["T_world_cam"].astype(float)
    to_display = Z_UP_TO_Y_UP @ TO_Z_UP  # the GVHMR world is already y-up; this is the identity
    to_z_up = TO_Z_UP
    import torch
    pred = torch.load(run / "gvhmr/clip/hmr4d_results.pt", map_location="cpu", weights_only=True)
    cam_rot0 = rotvec_to_matrix(pred["smpl_params_global"]["global_orient"][0]) @ \
        rotvec_to_matrix(pred["smpl_params_incam"]["global_orient"][0]).T
    native_up = np.array([0., 1., 0.])
    assert len(verts) == count == len(T_world_cam) == len(odom["map_from_base"]), (len(verts), count)

    # --- native body, display frame
    v = verts @ to_display.T
    floor = float(np.percentile(v[..., 1].min(axis=1), 5))
    p0 = pelvis[0] @ to_display.T
    shift = np.array([p0[0], floor, p0[2]])
    v -= shift
    keep, small_faces = decimate(verts[0], faces, cache)
    v = v[:, keep]
    lo, hi = v.min(axis=(0, 1)), v.max(axis=(0, 1)); center = (lo + hi) / 2
    scale = max(1e-4, float(np.abs(v - center).max()) / 32760)
    np.rint((v - center) / scale).astype("<i2").tofile(out / "mesh.bin")
    small_faces.astype("<u2").tofile(out / "faces.bin")

    # --- Scout Mini: model-world placement from the first camera, then wheel odometry
    M_cam, M_base, B2F = odom["map_from_camera"], odom["map_from_base"], odom["base_to_footprint"]
    if T_world_cam.shape[1:] == (3, 4):
        T_world_cam = np.concatenate([T_world_cam, np.tile([[[0, 0, 0, 1]]], (len(T_world_cam), 1, 1))], 1)
    P = T_world_cam[0] @ np.linalg.inv(M_cam[0])
    foot = P @ M_base @ B2F                       # model world
    pos = foot[:, :3, 3] @ to_display.T - shift
    fwd = (foot[:, :3, :3] @ np.array([1., 0, 0])) @ to_display.T
    native_robot = [[round(float(x), 4), round(float(z), 4), round(float(np.arctan2(-fz, fx)), 5)]
                    for (x, _, z), (fx, _, fz) in zip(pos, fwd)]   # x, z on the floor; yaw about +y

    # --- the same robot in the Rocketbox scene: avatar = A2 @ model + d (prepare_motion.py + floor alignment)
    f = cam_rot0[:, 2]; hf = to_z_up @ (f - (f @ native_up) * native_up)
    yaw = np.pi / 2 - np.arctan2(hf[1], hf[0])
    c, s = np.cos(yaw), np.sin(yaw)
    A2 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ to_z_up
    with np.load(run / "playback" / method / f"{meta['source_id']}_pilot.npz") as pb:
        pp = pb["pilot_pelvis"]
    log = (run / "logs" / f"deliver_{method}.log").read_text()
    floor_offset = float(re.findall(r"Constant floor alignment \(meters\) (-?[\d.]+)", log)[-1])
    d = np.array([*(pp[0, :2] - (A2 @ pelvis[0])[:2]), floor_offset])
    av = (foot[:, :3, 3] @ A2.T + d) @ Z_UP_TO_Y_UP.T
    avf = (foot[:, :3, :3] @ np.array([1., 0, 0])) @ A2.T @ Z_UP_TO_Y_UP.T
    avatar_robot = [[round(float(x), 4), round(float(z), 4), round(float(np.arctan2(-fz, fx)), 5)]
                    for (x, _, z), (fx, _, fz) in zip(av, avf)]

    # --- Rocketbox animation tracks from the exported GLB
    g, acc = read_glb(run / f"{method}_rocketbox.glb")
    anim = g["animations"][0]
    times = None; tracks = []; blob = []; offset = 0
    for ch in anim["channels"]:
        sm = anim["samplers"][ch["sampler"]]
        t = acc(sm["input"])[:, 0]; val = acc(sm["output"])
        if times is None or len(t) > len(times):
            times = t
        name = g["nodes"][ch["target"]["node"]].get("name")
        path = ch["target"]["path"]
        if path == "scale" and np.allclose(val, 1, atol=1e-4):
            continue
        if np.ptp(val, axis=0).max() < 1e-6:   # constant track: keep one key
            val = val[:1]; t = t[:1]
        blob.append(val.astype("<f4").tobytes()); tracks.append(dict(node=name, path=path, keys=len(t), offset=offset, t0=float(t[0])))
        offset += val.size
    blob.insert(0, times.astype("<f4").tobytes())
    (out / "anim.bin").write_bytes(b"".join(blob))
    scene = dict(method=method, frames=count, fps=fps, variant=meta["variant"], source_id=meta["source_id"],
                 mesh=dict(vertices=int(len(keep)), triangles=int(len(small_faces)), origin=center.round(6).tolist(), scale=scale),
                 native_robot=native_robot, avatar_robot=avatar_robot, floor_offset=floor_offset,
                 anim=dict(times=int(len(times)), tracks=tracks),
                 native_person=[[round(float(x), 4), round(float(z), 4)] for x, _, z in (pelvis @ to_display.T - shift)])
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")) + "\n")
    print(run.name, method, f"{count} frames, mesh {len(keep)} v / {len(small_faces)} f, {len(tracks)} tracks", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
