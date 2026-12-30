#!/bin/bash
# bash run.sh demo [red|green|white] [layout number]   no trained weights needed
# bash run.sh colors                          SmolVLA, one used layout x 3 colours x 4 arms (needs the weights)
# bash run.sh wording                         SmolVLA, two used layouts x 3 kinds of unseen requests (needs the weights)
set -eu
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
export TMPDIR="$PWD/tmp" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$TMPDIR/hf" XDG_CACHE_HOME="$TMPDIR/cache" MUJOCO_LOG_FILE="$TMPDIR/MUJOCO_LOG.TXT"
export PYTHONPATH="$(printf "$PWD/%s:" sim/nearest sim/e2e sim/capture sim/grasp2 sim/hier sim/hier2 sim/hier3 sim/demo5 sim/demo4 sim/run5 work/smolvla/run3prep work/smolvla/run4prep work/smolvla work/demo2/replay sim/probe)"
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" MALLOC_ARENA_MAX=2
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=0 MESA_SHADER_CACHE_DISABLE=true mesa_glthread=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
mkdir -p "$TMPDIR"
# The evaluators assert at most two threads; this small library makes that hold for every dependency.
[ -f "$TMPDIR/limit.so" ] || gcc -O2 -shared -fPIC sim/video/thread_limit_v2.c -o "$TMPDIR/limit.so" -pthread -ldl
export LD_PRELOAD="$TMPDIR/limit.so"
case "${1:-}" in
  demo) shift; exec "$PY" -Bu demo.py "$@" ;;
  colors) LD_PRELOAD= sha256sum --quiet -c WEIGHTS.sha256; exec "$PY" -Bu sim/final/run.py dev ;;
  wording) LD_PRELOAD= sha256sum --quiet -c WEIGHTS.sha256; exec "$PY" -Bu sim/flex/run.py dev ;;
  *) sed -n 2,4p "$0"; exit 2 ;;
esac
