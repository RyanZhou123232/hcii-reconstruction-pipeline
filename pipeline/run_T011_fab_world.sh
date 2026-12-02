#!/usr/bin/env bash
# T011: FAB world pipeline with the calibrated focal (--focal 261.7), own cameras, target picked by our verified track boxes.
# then into the odometry map with the jump-robust similarity fit (fab_world_align.py --robust).
set -uo pipefail
F=/tmp/acme-fab-smoke.6IxaeD17
export FAB_HOME="$F/fab-home" FAB_ENVS="$F/fab-home/envs" FAB_PY="$F/venv/bin/python"
export TMPDIR="$F/tmp" XDG_CACHE_HOME="$F/cache" HF_HOME="$F/cache/hf" TORCH_HOME="$F/cache/torch"
export UV_CACHE_DIR="$F/cache/uv" UV_PYTHON_INSTALL_DIR="$F/python" CUDA_HOME="$F/cuda-12.8" TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3
export PATH="$F/venv/bin:$F/cuda-12.8/bin:/tmp/acme-gvhmr-smoke.qKdu7cvm/bootstrap/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
R=/home/adcs-publicrobot/hcii/reconstruction_pipeline
C=$R/code_T009/pipeline
OUT=$R/results/T011/runs
mkdir -p $OUT
for src in $R/results/T001/runs/*/; do
  ep=$(basename $src); run=$OUT/$ep
  [ -f $run/align.json ] && { echo "$ep done"; continue; }
  mkdir -p $run/input
  cp $src/input/clip.mp4 $src/input/odometry.npz $src/input/metadata.json $run/input/
  T=$(python -c "import json;print(json.load(open('$run/input/metadata.json'))['frame_count'])")
  python $C/fab_world_boxes.py $R/results/T001/tracks/$ep.npz $T $run/subject_boxes.npz
  t0=$(date +%s)
  if [ ! -f $run/native/$ep.npz ]; then
    (cd $F/upstream && bash scripts/fab_world.sh $run/input/clip.mp4 --out $run/native --name $ep --fps 30 \
       --subject_boxes $run/subject_boxes.npz --focal 261.726715) > $run/fab_world.log 2>&1
  fi
  if [ -f $run/native/$ep.npz ]; then
    echo "$ep fab_world ok $(( $(date +%s) - t0 ))s"
    python $C/fab_world_align.py $run --robust || echo "$ep align FAILED"
  else
    echo "$ep fab_world FAILED"; tail -n 4 $run/fab_world.log
  fi
done
echo ALL DONE
