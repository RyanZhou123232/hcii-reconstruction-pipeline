# GVHMR V1 (original + Rocketbox avatar)

Reconstruct a chosen person in an ACME GMU robot episode as a Rocketbox avatar, together with the robot and both trajectories.

## What V1 is

- **Model:** official GVHMR, weights unchanged (`pipeline/demo.py` is the official demo with a guard for SimpleVO two-view failures and a float `--f_mm`).
- **Inputs:**
  - the raw ZED2 RGB clip (640×360), cut from the bag with nothing else changed: no resampling, no stray-frame repair;
  - the calibrated focal length (fx 261.73 px, `calib/gmu/gmu_zed2_rgb_camera_info.txt`), passed as `--f_mm 15.4215`;
  - the robot's wheel odometry as GVHMR's camera rotation, in place of SimpleVO. We interpolate `/odom` to each frame's timestamp and convert base_link to the ZED2 left optical frame through `calib/gmu/gmu_tf_static.txt` (`pipeline/extract_clip.py`, `pipeline/camera_input.py`);
  - the target person, given as one box on the clip's first frame. GVHMR's own tracker (YOLOv8x + ultralytics' default BoT-SORT) follows that track id from there (`pipeline/track.py`); gaps are filled and smoothed exactly as GVHMR's `get_one_track` does.
- **World leveling (T003, on by default):** GVHMR's own world floor comes out tilted by a few degrees, so walking people drift up or down. After GVHMR, `pipeline/level_world.py floor` fits a plane to the body's lowest point over the clip (dropping lifted feet) and rotates the whole world about the first-frame pelvis so that plane is level; the body pose is unchanged. It is skipped when the person moves less than 1 m or the plane explains less than half of the height variation (thresholds chosen on T001's 30 episodes; if grounding problems come back, start by revisiting them). `LEVEL_MODE=none` turns it off; `LEVEL_MODE=gravity` (true gravity from the robot) was tested in T003 and made things worse.
- **Avatar grounding (T002):** the Rocketbox avatar is shifted vertically once per clip so the 10th percentile of its skinned mesh's lowest point sits on the floor (the toe bone tail used before is 17.4 cm above the sole).
- **Outputs (per episode):** GVHMR's SMPL-X result, the native mesh sequence, the Rocketbox `Female_Adult_02` animation (GLB, arm-only rest alignment, Howard's `blender_scene.py`), the Scout Mini placed from the first camera pose and moved by odometry, and the person and robot trajectories (`view/scene.json`: `native_person`, `native_robot`, `avatar_robot`).

## Run

```
bash run_v1.sh extract     <test_dir> <ep>...   # bag -> data/processed/<ep>/ (clip, first_frame.jpg, odometry)
bash run_v1.sh track       <test_dir> <ep>...   # stage 1: tracker from the first-frame box -> runs/<ep>/track_overlay.mp4
bash run_v1.sh reconstruct <test_dir> <ep>...   # stage 2: GVHMR, world leveling, native mesh, Rocketbox, robot, trajectories
```

`<test_dir>` holds `episodes.json` (`[{"ep", "run", "first", "last"}]` in avi frames, or `start_s` / `end_s`) and `first_boxes.json` (`{"<ep>": [x1, y1, x2, y2]}` on frame 0). Paths: `RP_DATA` (data root), `GVHMR_HOME` (GVHMR install), `BLENDER`. Defaults are the CMU 4090 workstation's.

## Layout

| Folder | Contents |
|---|---|
| `pipeline/` | clip extraction, odometry, tracking, GVHMR demo, exporters |
| `retarget/` | SMPL-X → Rocketbox (`prepare_motion.py`, `make_avatar_script.py`, `blender_scene.py`) |
| `viewer/` | packs a run for the 3D review page |
| `calib/gmu/` | GMU ZED2 intrinsics, static transforms, Scout Mini description |

Branches: `main` is the current best version; each test gets `test/T00x-<name>`. Tests are logged in `../tests/TESTLOG.md`.
