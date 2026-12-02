#!/usr/bin/env bash
# T012 / T013: FAB's body on GVHMR v1.1's path (pipeline/merge_fab.py), then the normal deliver + view steps.
#   bash run_T012_T013.sh <T012|T013> [ep...]     (default: all 30 T001 episodes)
# Inputs, read only: v1.1 runs (results/T003/F2/runs/<ep>) and FAB T011 (results/T011/runs/<ep>/native/<ep>.npz).
# CPU only (SMPL-X forward passes and Blender); GVHMR and FAB are not rerun.
set -uo pipefail
test=$1; shift
mode=$([[ $test == T012 ]] && echo swap || echo lock)
R=$HOME/hcii/reconstruction_pipeline
C=$R/code_T012
V11=$R/results/T003/F2
OUT=$R/results/$test
gv=/tmp/acme-gvhmr-smoke.qKdu7cvm
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$OUT/runs"
cp --update=none "$V11/episodes.json" "$V11/first_boxes.json" "$V11/faces_gvhmr.npz" "$OUT/"
eps=("$@"); [[ ${#eps[@]} -eq 0 ]] && eps=($(ls "$V11/runs"))
for ep in "${eps[@]}"; do
  src=$V11/runs/$ep; run=$OUT/runs/$ep
  [[ -f $run/view.done ]] && { echo "$ep done"; continue; }
  mkdir -p "$run/gvhmr/clip" "$run/logs"
  cp -r "$src/input" "$run/"
  cp "$src/gvhmr/clip/hmr4d_results.pt" "$run/gvhmr/clip/"
  cp "$src"/{extract,track_given,gvhmr,level_floor}.done "$src/level_world.json" "$run/" 2>/dev/null
  (cd "$gv/upstream" && PYTHONPATH="$PWD" "$gv/venv/bin/python" "$C/pipeline/merge_fab.py" "$run" \
      "$R/results/T011/runs/$ep/native/$ep.npz" "$mode") > "$run/logs/merge_fab.log" 2>&1 \
    || { echo "$ep merge FAILED"; tail -n 3 "$run/logs/merge_fab.log"; continue; }
  touch "$run/merge_fab.done"
  bash "$C/run_v1.sh" reconstruct "$OUT" "$ep" | grep -E "OK|FAILED"
done
echo "$test ALL DONE $(date -Is)"
