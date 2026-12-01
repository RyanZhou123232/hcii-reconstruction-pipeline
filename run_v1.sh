#!/usr/bin/env bash
# GVHMR V1 (original + Rocketbox avatar) on GMU episodes.
#   bash run_v1.sh <stage> <test_dir> <ep>...
#     stage  extract | track | track_given | level | resist | reconstruct | all
#   <test_dir>/episodes.json   [{"ep", "run", "first", "last"} or {"ep", "run", "start_s", "end_s"}]
#   <test_dir>/first_boxes.json {"<ep>": [x1, y1, x2, y2], ...}  target box on the clip's frame 0 (640x360 pixels)
# Paths (override with environment variables):
#   RP_DATA     data root holding raw/gmu/<run>_filtered.zip and processed/<ep>/
#   GVHMR_HOME  GVHMR install (upstream/ with checkpoints, venv/, bin/ffmpeg)
#   BLENDER     Blender 4.2 binary; Rocketbox FBX files are read from ~/unity_export/Assets/UrbanSimAssets/People
# Runs go to <test_dir>/runs/<ep>/; each finished stage leaves <stage>.done and is skipped on rerun.
#   extract      bag -> processed/<ep>/{clip.mp4, first_frame.jpg, metadata.json, robot-odometry.json}
#   track        GVHMR's tracker from the first-frame box -> runs/<ep>/gvhmr/clip/preprocess/bbx.pt + track_overlay.mp4
#   track_given  instead of track: use a track chosen beforehand, <test_dir>/tracks/<ep>.npz (frame, box), e.g. the
#                whole-video track checked on the selection page; same fill and smoothing as GVHMR's tracker
#   level        (T003) after GVHMR only: turn its world to the true up, LEVEL_MODE=gravity (robot) or floor (fitted floor);
#                pipeline/level_world.py
#   resist       (T004/T005, H-B) RESIST_MODE=b1|b2, on a run whose GVHMR has run: visibility.py finds hidden keypoints and
#                absent frames (needs <test_dir>/tracks/<ep>.npz); b1 zeroes hidden keypoints' confidence and reruns GVHMR,
#                b2 holds the last trusted pose while the person is absent. Then run reconstruct as usual.
#   reconstruct  GVHMR (calibrated focal, odometry camera rotation instead of SimpleVO), then level the world by the fitted
#                floor (T003 F2, on by default; LEVEL_MODE=none skips it), then native mesh, Rocketbox GLB (grounded by its
#                mesh sole, T002), robot and trajectories (runs/<ep>/deliver/, runs/<ep>/view/)
set -uo pipefail
step=$1; T=$(cd "$2" && pwd); shift 2; eps=("$@")
code=$(cd "$(dirname "$0")" && pwd)
data=${RP_DATA:-$HOME/hcii/reconstruction_pipeline/data}
gv=${GVHMR_HOME:-/tmp/acme-gvhmr-smoke.qKdu7cvm}
blender=${BLENDER:-$HOME/tools/blender-4.2/blender}
py="$gv/venv/bin/python"; ffmpeg="$gv/bin/ffmpeg"
F_MM=15.4215   # ZED2 left rect fx 261.73 px at 640x360 (calib/gmu/gmu_zed2_rgb_camera_info.txt) as a 36x24 mm full-frame focal
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PATH="$gv/bin:$PATH" GVHMR_HOME="$gv/upstream"

stage() {  # stage <run> <name> <command...>
    local run=$1 name=$2; shift 2
    [[ -f "$run/$name.done" ]] && return 0
    mkdir -p "$run/logs"; echo "$(date -Is) START $(basename "$run") $name"
    if ( "$@" ) > "$run/logs/$name.log" 2>&1; then touch "$run/$name.done"; echo "$(date -Is) OK $(basename "$run") $name"
    else echo "$(date -Is) FAILED $(basename "$run") $name (see logs/$name.log)"; return 1; fi
}

extract() { cd "$code/pipeline" && "$py" extract_clip.py "$T/episodes.json" "$data/raw/gmu" "$data/processed" "$ffmpeg" "$1"; }

track() {
    local ep=$1 run=$2 box
    box=$(python3 -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1]))[sys.argv[2]])))" "$T/first_boxes.json" "$ep") || return 1
    "$py" "$code/pipeline/camera_input.py" "$data/processed/$ep" "$run" || return 1
    cd "$gv/upstream" && PYTHONPATH="$PWD" "$py" "$code/pipeline/track.py" "$run/input/clip.mp4" "$box" \
        "$run/gvhmr/clip/preprocess" "$run/track_overlay.mp4" "$run/track.json" || return 1
    grep -q '"status": "ok"' "$run/track.json"
}

track_given() {
    local ep=$1 run=$2 box
    box=$(python3 -c "import json,sys; print(','.join(map(str, json.load(open(sys.argv[1]))[sys.argv[2]])))" "$T/first_boxes.json" "$ep") || return 1
    "$py" "$code/pipeline/camera_input.py" "$data/processed/$ep" "$run" || return 1
    rm -rf "$run/gvhmr"
    cd "$gv/upstream" && PYTHONPATH="$PWD" "$py" "$code/pipeline/given_track.py" "$run/input/clip.mp4" "$T/tracks/$ep.npz" "$box" \
        "$run/gvhmr/clip/preprocess" "$run/track_overlay.mp4" "$run/track.json"
}

gvhmr() {
    local run=$1 pre="$1/gvhmr/clip/preprocess"
    "$py" -c "import sys, numpy, torch; torch.save(numpy.load(sys.argv[1]), sys.argv[2])" "$run/input/slam_results.npy" "$pre/slam_results.pt"
    cd "$gv/upstream" && PYTHONPATH="$PWD" "$py" "$code/pipeline/demo.py" --video "$run/input/clip.mp4" --output_root "$run/gvhmr" --f_mm "$F_MM"
}

deliver() {
    local run=$1 dest="$1/deliver/gvhmr"
    mkdir -p "$dest"
    (cd "$gv/upstream" && PYTHONPATH="$PWD:$code/pipeline" "$py" "$code/pipeline/export_gv.py" "$run" "$run") || return 1
    cp "$run/gvhmr/clip/hmr4d_results.pt" "$dest/SMPL-X.pt"
    (cd "$code/pipeline" && "$py" export_native.py "$run" "$dest") || return 1
    printf '%s\n' '{"anchor":[0,0],"heading":[0,1]}' > "$run/scene_info.json"
    (cd "$code/retarget" && "$py" prepare_motion.py "$run" gvhmr) || return 1
    python3 "$code/retarget/make_avatar_script.py" "$run" || return 1
    cat >> "$run/animate_avatar.py" <<'PY'
glb_path = sys.argv[sys.argv.index("--") + 2].replace(".usd", ".glb")
bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB", export_yup=True,
                         export_animations=True, export_animation_mode="SCENE",
                         export_frame_range=True, export_force_sampling=True)
PY
    local src; src=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['source_id'])" "$run/input/metadata.json")
    "$blender" -b -t 8 --python-exit-code 1 -P "$run/animate_avatar.py" -- \
        "$run/playback/gvhmr/${src}_pilot.npz" "$run/gvhmr_rocketbox.usd" pilot=rb:Female_Adult_02 || return 1
    test -s "$run/gvhmr_rocketbox.glb" && cp "$run/gvhmr_rocketbox.glb" "$dest/Rocketbox.glb"
}

level() { cd "$gv/upstream" && PYTHONPATH="$PWD" "$py" "$code/pipeline/level_world.py" "$1" "${LEVEL_MODE:?set LEVEL_MODE=gravity|floor}"; }

resist() {
    local run=$1 m=${RESIST_MODE:?set RESIST_MODE=b1|b2}
    (cd "$gv/upstream" && PYTHONPATH="$PWD" "$py" "$code/pipeline/visibility.py" "$run" "$T/tracks/$(basename "$run").npz" \
        "$gv/upstream/inputs/checkpoints/yolo/yolov8x.pt") || return 1
    "$py" "$code/pipeline/resist.py" "$run" "$m" || return 1
    if [[ $m == b1 ]]; then   # rerun GVHMR's network on the cached preprocess with the masked keypoints
        find "$run/gvhmr/clip" -maxdepth 1 -type f \( -name "hmr4d_results*.pt" -o -name "*.mp4" \) -delete
        gvhmr "$run" || return 1
    fi
}

view() { "$py" "$code/viewer/build_viewer_data.py" "$1" "$1/view" gvhmr "$T/faces_gvhmr.npz"; }

status=0
for ep in "${eps[@]}"; do
    run="$T/runs/$ep"; mkdir -p "$run"
    if [[ $step == extract || $step == all ]]; then stage "$run" extract extract "$ep" || { status=1; continue; }; fi
    if [[ $step == track || $step == all ]]; then stage "$run" track track "$ep" "$run" || { status=1; continue; }; fi
    if [[ $step == track_given ]]; then stage "$run" track_given track_given "$ep" "$run" || { status=1; continue; }; fi
    if [[ $step == resist ]]; then stage "$run" gvhmr gvhmr "$run" && stage "$run" "resist_$RESIST_MODE" resist "$run" || status=1; fi
    if [[ $step == level ]]; then stage "$run" gvhmr gvhmr "$run" && stage "$run" "level_$LEVEL_MODE" level "$run" || status=1; fi
    if [[ $step == reconstruct || $step == all ]]; then
        lv=${LEVEL_MODE:-floor}
        stage "$run" gvhmr gvhmr "$run" && { [[ $lv == none ]] || LEVEL_MODE=$lv stage "$run" "level_$lv" level "$run"; } \
            && stage "$run" deliver_gvhmr deliver "$run" && stage "$run" view view "$run" || status=1
    fi
done
echo "$(date -Is) $step DONE status=$status"
exit $status
