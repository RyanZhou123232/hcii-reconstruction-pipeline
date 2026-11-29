"""Blender (headless): drive characters with reconstructed SMPL-X motions (generic retarget); export animated USD.

blender -b -P blender_scene.py -- MOTION.npz OUT.usd [human=rb:Male_Adult_12 | human=sb:0000024 ...]
Characters: characters.json next to this script ({"<sess>_<run>": {"humanN": "rb:<Rocketbox avatar>"}}), else SynBody.

Retarget: for SMPL-X joint j with world rotation delta D_j (from its T-pose rest), the mapped target bone b gets the
world orientation  D_j @ Align_b @ Rest_b, where Align_b turns the target's rest bone direction onto SMPL-X's rest
direction (this absorbs A-pose vs T-pose). World orientations are then converted to local rotations through the
target's own hierarchy, so hierarchy differences (e.g. Biped thighs under Spine) do not matter.
"""
import sys, os, json, shutil, numpy as np, bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index('--') + 1:]
motp, outp = argv[0], argv[1]
PEOPLE = os.path.expanduser('~/unity_export/Assets/UrbanSimAssets/People')
SB_CHARS = ['0000001', '0000020', '0000024', '0000045', '0000064', '0000065', '0000083', '0000117', '0000235']
import re as _re
_mm = _re.match(r'^([a-z_]+_\d+)_(\d+)(?:_.*)?$', os.path.splitext(os.path.basename(motp))[0])
SESSION = _mm.group(1); key = f'{SESSION}_{_mm.group(2)}'  # e.g. jc_4_1 from jc_4_1_recorded.npz
cj = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'characters.json')
charmap = json.load(open(cj)).get(key, {}) if os.path.exists(cj) else {}
charmap.update(dict(a.split('=') for a in argv[2:]))
print(f'characters for {key}: {charmap or "(none -> SynBody)"}')
BONES = ['pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle', 'spine3',
         'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder', 'right_shoulder', 'left_elbow',
         'right_elbow', 'left_wrist', 'right_wrist']
PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# rest offsets of each SMPL-X joint from its parent, canonical body frame (X left, Y up, Z fwd), metres
REST_OFF = np.array([[0, 0, 0], [0.0523, -0.09394, -0.02761], [-0.05719, -0.10655, -0.02222], [-0.0015, 0.11293, -0.02498],
                     [0.05887, -0.41644, -0.00656], [-0.04807, -0.39756, -0.01406], [0.0069, 0.14564, -0.00686], [-0.04174, -0.43758, -0.02951],
                     [0.01449, -0.44685, -0.01803], [-0.01033, 0.05608, 0.02112], [0.04929, -0.06528, 0.12626], [-0.04058, -0.06529, 0.12708],
                     [-0.01103, 0.17137, -0.02883], [0.04772, 0.08764, -0.00838], [-0.04664, 0.08661, -0.01486], [0.02465, 0.17539, 0.02446],
                     [0.12628, 0.05768, -0.01389], [-0.10934, 0.05367, -0.00912], [0.27291, -0.06985, -0.03909], [-0.29203, -0.03544, -0.02456],
                     [0.27617, 0.02125, -0.00248], [-0.27188, -0.00483, -0.01645]])
# bone direction = towards this child joint; ('inherit', k) = reuse joint k's alignment; None = no alignment (pelvis)
CHILD = {0: None, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 10: ('inherit', 7), 11: ('inherit', 8), 12: 15,
         13: 16, 14: 17, 15: ('inherit', 12), 16: 18, 17: 19, 18: 20, 19: 21, 20: ('inherit', 18), 21: ('inherit', 19)}
MAP_RB = ['Bip01 Pelvis', 'Bip01 L Thigh', 'Bip01 R Thigh', 'Bip01 Spine', 'Bip01 L Calf', 'Bip01 R Calf', 'Bip01 Spine1',
          'Bip01 L Foot', 'Bip01 R Foot', 'Bip01 Spine2', 'Bip01 L Toe0', 'Bip01 R Toe0', 'Bip01 Neck', 'Bip01 L Clavicle',
          'Bip01 R Clavicle', 'Bip01 Head', 'Bip01 L UpperArm', 'Bip01 R UpperArm', 'Bip01 L Forearm', 'Bip01 R Forearm',
          'Bip01 L Hand', 'Bip01 R Hand']
A = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # SMPL-X canonical -> Blender world rest (character faces -Y, Z up)
FPS = 30

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.fps = FPS
M = np.load(motp)
people = sorted({k[:-2] for k in M.files if k.endswith('_t') and k != 'robot_t'})
t_end = float(M['robot_t'][-1]); sc.frame_start = 1; sc.frame_end = int(round(t_end * FPS)) + 1
fr = lambda t: int(round(t * FPS)) + 1
texdir = os.path.join(os.path.dirname(os.path.abspath(outp)), 'textures'); os.makedirs(texdir, exist_ok=True)


def m3(R): return Matrix([list(r) for r in R])


def import_char(spec, h):
    kind, name = spec.split(':')
    fp = f'{PEOPLE}/Rocketbox/Avatars/Adults/{name}/{name}.fbx' if kind == 'rb' else f'{PEOPLE}/SynBody/SynBody_{name}/SynBody_{name}.fbx'
    before = set(bpy.data.objects); imgs_before = set(bpy.data.images)
    bpy.ops.import_scene.fbx(filepath=fp)
    # per-person texture files (embedded or external), so characters never overwrite each other's textures on export
    for img in set(bpy.data.images) - imgs_before:
        base = bpy.path.basename(img.filepath) or f'{img.name}.png'; dst = os.path.join(texdir, f'{h}_{base}')
        if img.packed_file:
            open(dst, 'wb').write(img.packed_file.data); img.unpack(method='REMOVE')
        else:
            src = bpy.path.abspath(img.filepath)
            if not os.path.exists(src): print('   missing texture', src); continue
            shutil.copy(src, dst)
        img.filepath = dst; img.reload()
    new = [o for o in bpy.data.objects if o not in before]
    for o in [o for o in new if o.type == 'EMPTY']:  # e.g. Rocketbox 'Bip01 Footsteps' helper
        bpy.data.objects.remove(o); new.remove(o)
    arm = [o for o in new if o.type == 'ARMATURE'][0]
    # bake each skinned mesh's own local offset relative to its armature (Rocketbox Male_Adult_12: ~0.9 m + 90 deg) into
    # the vertices. Isaac 4.5 and Blender read that nested transform differently (Isaac displaced such characters by
    # 10-20 deg in the robot's view). The armature transform itself is kept (applying it breaks the animation).
    bpy.ops.object.select_all(action='DESELECT')
    meshes = [o for o in new if o.type == 'MESH']
    for o in meshes: o.select_set(True)
    if meshes:
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in new:
        if o is not arm: o.name = f'{h}_mesh_{o.name}'[:60]
    arm.name = h
    return arm, (MAP_RB if kind == 'rb' else BONES)


def plant_feet(arm, MAP, frames, h_contact=0.035, min_len=4, blend=4, max_len=24):
    """Foot planting: the body follows the measured trajectory, but NLF's legs don't match it exactly, so planted
    feet slide. For each foot: find ground-contact phases (ankle within h_contact of its lowest height, >= min_len
    frames), pin the ankle to the phase's mean position (blended in/out over `blend` frames), and solve thigh+calf with
    analytic two-bone IK in the original knee plane. The foot keeps its world orientation."""
    W = arm.matrix_world; Wi = W.inverted()
    legs = [(MAP[1], MAP[4], MAP[7]), (MAP[2], MAP[5], MAP[8])]
    A = {leg: [] for leg in legs}; pel = []
    for f in frames:
        sc.frame_set(f)
        for leg in legs: A[leg].append(np.array(W @ arm.pose.bones[leg[2]].head))
        pel.append(np.array(W @ arm.pose.bones[MAP[0]].head))
    pel = np.array(pel); spd = np.r_[0, np.linalg.norm(np.diff(pel[:, :2], axis=0), axis=1) * FPS]
    spd = np.convolve(np.pad(spd, 7, mode='edge'), np.ones(15) / 15, mode='valid')
    walking = spd > 0.25  # standing people keep NLF's own legs: pinning them over long spans bends knees / leans the body
    stats = []
    for leg in legs:
        a = np.array(A[leg]); z = a[:, 2]; con = (z - z.min() < h_contact) & walking
        tgt = a.copy(); w = np.zeros(len(a))
        k = 0
        while k < len(a):  # contact segments
            if not con[k]: k += 1; continue
            e = k
            while e < len(a) and con[e] and e - k < max_len: e += 1  # cap a contact phase (max_len frames)
            if e - k >= min_len:
                pin = a[k:e].mean(0); pin[2] = a[k:e, 2].min()
                for i in range(max(0, k - blend), min(len(a), e + blend)):
                    wi = 1.0 if k <= i < e else max(0.0, 1 - (k - i if i < k else i - e + 1) / (blend + 1))
                    if wi > w[i]: w[i] = wi; tgt[i] = pin
            k = e
        tgt = a + w[:, None] * (tgt - a)
        A[leg] = (a, tgt, w)
        stats.append(float(np.mean(w > 0.99)))
    for i, f in enumerate(frames):
        sc.frame_set(f)
        for leg in legs:
            a, tgt, w = A[leg]
            if w[i] <= 0: continue
            th, ca, ft = (arm.pose.bones[n] for n in leg)
            Hh = np.array(th.head); K = np.array(ca.head); An = np.array(ft.head)   # armature space
            Tg = np.array(Wi @ Vector(tgt[i]))
            l1, l2 = np.linalg.norm(K - Hh), np.linalg.norm(An - K)
            d = np.clip(np.linalg.norm(Tg - Hh), abs(l1 - l2) + 1e-4, 0.999 * (l1 + l2))
            e_ = (Tg - Hh) / np.linalg.norm(Tg - Hh); Tg = Hh + e_ * d
            pole = (K - Hh) - ((K - Hh) @ e_) * e_
            pole = pole / np.linalg.norm(pole) if np.linalg.norm(pole) > 1e-6 else np.cross(e_, [1.0, 0, 0])
            aa = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d); K2 = Hh + aa * e_ + np.sqrt(max(l1 ** 2 - aa ** 2, 0)) * pole
            foot_m = ft.matrix.copy()
            d1 = Vector(K - Hh).rotation_difference(Vector(K2 - Hh)).to_matrix().to_4x4()
            m = th.matrix.copy(); t = m.translation.copy(); m = d1 @ m; m.translation = t; th.matrix = m
            bpy.context.view_layer.update()
            Kc = np.array(ca.head); Ac = np.array(ft.head)
            d2 = Vector(Ac - Kc).rotation_difference(Vector(Tg - Kc)).to_matrix().to_4x4()
            m = ca.matrix.copy(); t = m.translation.copy(); m = d2 @ m; m.translation = t; ca.matrix = m
            bpy.context.view_layer.update()
            m = foot_m.copy(); m.translation = ft.matrix.translation; ft.matrix = m   # keep foot's world orientation
            bpy.context.view_layer.update()
            for b in (th, ca, ft): b.keyframe_insert('rotation_quaternion', frame=f)
    print(f'   foot planting: walking {walking.mean():.0%} of frames; pinned share L {stats[0]:.0%}, R {stats[1]:.0%}')


for n, h in enumerate(people):
    spec = charmap.get(h, f'sb:{SB_CHARS[n % len(SB_CHARS)]}')
    arm, MAP = import_char(spec, h)
    bpy.context.view_layer.update()
    W = arm.matrix_world.copy(); Rw = np.array(W.to_quaternion().to_matrix()); Wi = W.inverted()
    bones = arm.data.bones
    Mb = {b.name: np.array(b.matrix_local.to_3x3().normalized()) for b in bones}
    head = {b.name: np.array(b.head_local) for b in bones}
    # alignment rotations (world): target rest bone direction -> SMPL-X rest bone direction
    align = {}
    for j in range(22):
        c = CHILD[j]
        if isinstance(c, int):
            u = Rw @ (head[MAP[c]] - head[MAP[j]]); v = A @ REST_OFF[c]
            align[j] = np.array(Vector(u).normalized().rotation_difference(Vector(v).normalized()).to_matrix())
        elif c is None: align[j] = np.eye(3)
    for j in range(22):
        if isinstance(CHILD[j], tuple): align[j] = align[CHILD[j][1]]
    # version2: only the arms (shoulder, elbow, wrist) need a rest-pose alignment (Rocketbox binds in an A-pose, SMPL-X
    # in a T-pose). Aligning the spine, neck, head, collars, legs and feet to SMPL-X's rest joint segments copied the
    # SMPL-X skeleton's built-in kinks (spine2->spine3 leans 24-44 deg forward, collar->shoulder 26 deg up, ankle->foot
    # 24 deg down) onto Rocketbox's straight bones: a constant folded back, raised shoulders and pitched feet.
    for j in range(16): align[j] = np.eye(3)
    ang = {BONES[j]: round(float(np.degrees(np.arccos(np.clip((np.trace(align[j]) - 1) / 2, -1, 1)))), 0) for j in (1, 4, 13, 16, 18)}
    print(f'{h}: {spec}  rest alignment (deg) {ang}')
    jidx = {MAP[j]: j for j in range(22)}
    order = sorted(bones, key=lambda b: len(b.parent_recursive))
    for nm in MAP: arm.pose.bones[nm].rotation_mode = 'QUATERNION'
    pel = MAP[0]; pel_rest_w = np.array(W @ Vector(head[pel]))
    T = M[f'{h}_t']; rot = M[f'{h}_rot']; P = M[f'{h}_pelvis']; zmed = np.median(P[:, 2])
    for k in range(len(T)):
        G = [None] * 22
        for j in range(22): G[j] = rot[k, 0] if j == 0 else G[PARENT[j]] @ rot[k, j]
        Qa = {}
        for b in order:
            p = b.parent; Mp = Mb[p.name] if p else np.eye(3); Qp = Qa[p.name] if p else np.eye(3)
            rel = Mp.T @ Mb[b.name]
            if b.name in jidx:
                j = jidx[b.name]; Qa[b.name] = Rw.T @ (G[j] @ A.T) @ align[j] @ Rw @ Mb[b.name]
                pb = arm.pose.bones[b.name]; pb.rotation_quaternion = m3(rel.T @ Qp.T @ Qa[b.name]).to_quaternion()
                pb.keyframe_insert('rotation_quaternion', frame=fr(T[k]))
            else:
                Qa[b.name] = Qp @ rel
        tgt_w = Vector((P[k, 0], P[k, 1], pel_rest_w[2] + (P[k, 2] - zmed)))
        d_arm = np.array(Wi @ tgt_w) - head[pel]
        pb = arm.pose.bones[pel]; pb.location = Vector(Mb[pel].T @ d_arm); pb.keyframe_insert('location', frame=fr(T[k]))
    # grounding: the character's legs differ from SMPL-X, so shift the pelvis vertically until the lower of
    # (heel, toe) of either foot touches the floor, measured against the same bones' rest heights (smoothed)
    feet_b = [MAP[7], MAP[8], MAP[10], MAP[11]]
    rest_z = {b: float((W @ Vector(head[b])).z) for b in feet_b}
    dz = []
    for k in range(len(T)):
        sc.frame_set(fr(T[k]))
        dz.append(-min(float((W @ arm.pose.bones[b].head).z) - rest_z[b] for b in feet_b))
    dz = np.array(dz)
    seated = f'{h}_seated' in M.files and M[f'{h}_seated'][0] > 0.5
    if seated: dz[:] = 0.0  # feet rest on the stool, not the floor: no grounding, no foot planting
    if len(dz) > 9:  # 9-frame moving average (Blender's python has no scipy)
        dz = np.convolve(np.pad(dz, 4, mode='edge'), np.ones(9) / 9, mode='valid')
    for k in range(len(T)):
        tgt_w = Vector((P[k, 0], P[k, 1], pel_rest_w[2] + (P[k, 2] - zmed) + dz[k]))
        d_arm = np.array(Wi @ tgt_w) - head[pel]
        pb = arm.pose.bones[pel]; pb.location = Vector(Mb[pel].T @ d_arm); pb.keyframe_insert('location', frame=fr(T[k]))
    print(f'   {len(T)} keys, frames {fr(T[0])}-{fr(T[-1])}, grounding shift median {np.median(dz):+.3f} m (p5 {np.percentile(dz, 5):+.3f}, p95 {np.percentile(dz, 95):+.3f})')
    if not os.environ.get('NO_PLANT') and not seated: plant_feet(arm, MAP, [fr(t) for t in T])
    if seated:  # stool under a seated person: seat ~0.12 m below the pelvis joint, post to the floor
        sc.frame_set(fr(T[len(T) // 2])); pw = arm.matrix_world @ arm.pose.bones[MAP[0]].head
        seat_z = max(0.35, float(pw.z) - 0.12)
        smat = bpy.data.materials.new(f'{h}_stool'); smat.use_nodes = True
        smat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.12, 0.12, 0.13, 1)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.19, depth=0.05, location=(pw.x, pw.y, seat_z - 0.025)); o = bpy.context.object; o.name = f'{h}_stool_seat'; o.data.materials.append(smat)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.03, depth=seat_z - 0.05, location=(pw.x, pw.y, (seat_z - 0.05) / 2)); o = bpy.context.object; o.name = f'{h}_stool_post'; o.data.materials.append(smat)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.22, depth=0.02, location=(pw.x, pw.y, 0.01)); o = bpy.context.object; o.name = f'{h}_stool_base'; o.data.materials.append(smat)
        print(f'   {h}: seated -> stool, seat height {seat_z:.2f} m')

# robot proxy (AgileX Scout Mini footprint 0.61 x 0.58 m + sensor mast with 360 cam at 0.85 m)
bpy.ops.object.empty_add(location=(0, 0, 0)); rob = bpy.context.object; rob.name = 'robot'
mat = bpy.data.materials.new('robot_mat'); mat.use_nodes = True
mat.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.05, 0.2, 0.8, 1)
for name, loc, dim in [('chassis', (0, 0, 0.17), (0.61, 0.58, 0.20)), ('mast', (0, 0, 0.52), (0.04, 0.04, 0.54))]:  # mast ends below the 360 camera (0.848 m) so the robot-view render is not blocked
    bpy.ops.mesh.primitive_cube_add(location=loc); o = bpy.context.object; o.name = f'robot_{name}'; o.scale = [d / 2 for d in dim]
    o.data.materials.append(mat); o.parent = rob
rt, rxy, rth = M['robot_t'], M['robot_xy'], M['robot_th']
for k in range(len(rt)):
    rob.location = (rxy[k, 0], rxy[k, 1], 0); rob.rotation_euler = (0, 0, rth[k])
    rob.keyframe_insert('location', frame=fr(rt[k])); rob.keyframe_insert('rotation_euler', frame=fr(rt[k]))

c = rxy.mean(0)
bpy.ops.mesh.primitive_plane_add(size=40, location=(c[0], c[1], 0)); g = bpy.context.object; g.name = 'ground'
gm = bpy.data.materials.new('ground_mat'); gm.use_nodes = True
gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.72, 0.69, 0.63, 1); g.data.materials.append(gm)
tile_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'floor_tile.png')
if os.path.exists(tile_src):  # 0.6 m floor tiles (texture covers 2.4 m, repeated via the plane's UVs)
    dst = os.path.join(texdir, 'floor_tile.png'); shutil.copy(tile_src, dst)
    tex = gm.node_tree.nodes.new('ShaderNodeTexImage'); tex.image = bpy.data.images.load(dst); tex.extension = 'REPEAT'
    gm.node_tree.links.new(tex.outputs['Color'], gm.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
    for l in g.data.uv_layers.active.data: l.uv = (l.uv[0] * 40 / 2.4, l.uv[1] * 40 / 2.4)

# corridor walls measured from the robot's 360 camera (skel/fit_walls.py): boxes 0.12 m thick
wj = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'walls_{SESSION}.json')
if os.path.exists(wj) and not os.environ.get('NO_WALLS'):
    def wall_mat(name, rgb):
        m = bpy.data.materials.new(name); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (*rgb, 1); return m
    mats = {'wall': wall_mat('wall_mat', (0.86, 0.85, 0.82)), 'end': wall_mat('end_wall_mat', (0.62, 0.08, 0.10)),
            'barrier': wall_mat('barrier_mat', (0.80, 0.84, 0.88))}
    nw = 0
    for w in json.load(open(wj))['walls']:
        a, b = np.array(w['p0'], float), np.array(w['p1'], float); L = np.linalg.norm(b - a)
        if L < 0.05: continue
        mid = (a + b) / 2; ang = np.arctan2(*(b - a)[::-1])
        bpy.ops.mesh.primitive_cube_add(location=(mid[0], mid[1], w['h'] / 2)); o = bpy.context.object
        o.name = f'wall_{nw:02d}'; o.scale = (L / 2 + 0.06, 0.06, w['h'] / 2); o.rotation_euler = (0, 0, ang)
        o.data.materials.append(mats['barrier'] if w['kind'] == 'barrier' else mats['end'] if w['side'] == 'end' else mats['wall']); nw += 1
    print(f'walls: {nw} segments from {wj}')

bpy.ops.wm.save_as_mainfile(filepath=outp.replace('.usd', '.blend'))
bpy.ops.wm.usd_export(filepath=outp, export_animation=True, export_armatures=True, export_materials=True,
                      export_textures=False, relative_paths=True, generate_preview_surface=True)
from pxr import Usd, UsdGeom
stage = Usd.Stage.Open(outp)
for h in people:
    if f'{h}_vis' not in M.files: continue
    f0, f1 = fr(M[f'{h}_vis'][0]), fr(M[f'{h}_vis'][1])
    prim = stage.GetPrimAtPath(f'/root/{h}')
    if not prim: print('   no prim for', h); continue
    a = UsdGeom.Imageable(prim).CreateVisibilityAttr()
    a.Set(UsdGeom.Tokens.invisible if f0 > sc.frame_start else UsdGeom.Tokens.inherited, Usd.TimeCode(sc.frame_start))
    a.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(f0))
    if f1 < sc.frame_end: a.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(f1 + 1))
    print(f'   {h}: visible frames {f0}-{f1}')
stage.Save()
print('exported', outp, 'frames', sc.frame_start, sc.frame_end)
