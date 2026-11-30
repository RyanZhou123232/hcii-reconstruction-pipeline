import sys
from pathlib import Path

base = Path(sys.argv[1])
source = (Path(__file__).resolve().parent / "blender_scene.py").read_text()  # version2: the copy next to this script
before, marker, _ = source.partition("    # grounding: the character")
assert marker
before = before.replace("    # alignment rotations (world)", '    REST_OFF = M[f"{h}_rest"]\n    # alignment rotations (world)', 1)
before = before.replace("; zmed = np.median(P[:, 2])", "", 1)
before = before.replace("pel = MAP[0]; pel_rest_w = np.array(W @ Vector(head[pel]))", "pel = MAP[0]", 1)
old = "tgt_w = Vector((P[k, 0], P[k, 1], pel_rest_w[2] + (P[k, 2] - zmed)))"
assert old in before
before = before.replace(old, """posed_object = W.copy()
        posed_object.translation = W.translation + Vector(P[k] - P[0])
        arm.matrix_world = posed_object
        arm.keyframe_insert('location', frame=fr(T[k]))
        tgt_w = Vector(P[0])""", 1)
after = r'''
    sample_frames = np.unique(np.r_[np.arange(0, len(T), 3), len(T) - 1])
    soles = []
    for k in sample_frames:
        sc.frame_set(fr(T[k]))
        sample_pelvis = np.asarray(arm.matrix_world @ arm.pose.bones[MAP[0]].head)
        assert np.allclose(sample_pelvis, P[k], atol=2e-4), (k, sample_pelvis, P[k])
        # T002: the lowest point of the skinned mesh (the sole), not the toe bone's tail. Rocketbox FBX toe tails point
        # up and sit 17.4 cm above the sole in Female_Adult_02's bind pose, which sank every avatar by ~15 cm.
        dg = bpy.context.evaluated_depsgraph_get(); low = []
        for o in [o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == arm]:
            e = o.evaluated_get(dg); m = e.to_mesh()
            low.append(min((e.matrix_world @ v.co).z for v in m.vertices)); e.to_mesh_clear()
        soles.append(min(low))
    floor_offset = 0.0 - float(np.percentile(soles, 10))
    for k in range(len(T)):
        sc.frame_set(fr(T[k]))
        arm.location.z += floor_offset
        arm.keyframe_insert("location", frame=fr(T[k]))
    print("Constant floor alignment (meters)", round(floor_offset, 4), flush=True)

sc.frame_set(1)
bpy.ops.wm.usd_export(filepath=outp, export_animation=True, export_armatures=True, export_materials=True,
                      export_textures=False, relative_paths=True, generate_preview_surface=True)
from pxr import Usd, UsdGeom, UsdSkel, UsdUtils
stage = Usd.Stage.Open(outp)
count = len(M["robot_t"])
assert stage and stage.GetStartTimeCode() == 1 and stage.GetEndTimeCode() == count
assert stage.GetTimeCodesPerSecond() == FPS
roots = [UsdSkel.Root(p) for p in stage.Traverse() if p.IsA(UsdSkel.Root)]
assert len(roots) == 1
root = roots[0]
skeleton = next(UsdSkel.Skeleton(p) for p in Usd.PrimRange(root.GetPrim()) if p.IsA(UsdSkel.Skeleton))
cache = UsdSkel.Cache()
cache.Populate(root, Usd.PrimDefaultPredicate)
query = cache.GetSkelQuery(skeleton)
pelvis_index = next(i for i, name in enumerate(query.GetJointOrder()) if str(name) == "Bip01_Pelvis")
for k in (0, len(T)//2, len(T)-1):
    transform = query.ComputeJointWorldTransforms(UsdGeom.XformCache(Usd.TimeCode(k + 1)))[pelvis_index]
    assert np.allclose(np.array(transform.ExtractTranslation()), P[k] + [0, 0, floor_offset], atol=5e-4), (k, transform)
_, assets, unresolved = UsdUtils.ComputeAllDependencies(outp)
assert assets and not unresolved, unresolved
print("Verified Rocketbox USD", count, "frames", flush=True)
'''
(base / "animate_avatar.py").write_text(before + after)
