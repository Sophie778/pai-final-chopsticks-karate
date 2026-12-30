#!/usr/bin/env bash
# run.sh demo [SEED] | test [N] | form [N] | push FORCE FRAME | eval100 | train [SECONDS] | arms oizuki|gedan OUT.npz
set -eu; cd "$(dirname "$0")"; PY=${PY:-.venv/bin/python}; C=${1:-}; shift || true
OPT="--reference reference/move12.npz --recipe bm --pd-mode bm_stiff --stiff-hz 20 --start-sampling uniform --kime-weight 2 --body-tracking --com-tracking --kime-speed-scale 4 --kime-window legacy --collision-proxy v3 --hand-position-weight 1 --posture-weight 2"
case "$C" in
  demo|test|form|push) exec "$PY" scripts/kata.py "$C" "$@" ;;
  arms) exec "$PY" scripts/arm_feedforward.py "$@" ;;
  eval100) exec "$PY" scripts/evaluate_step2.py $OPT --checkpoint weights/oizuki.npz --first-checkpoint weights/gedan.npz --trials 100 --kime-metric v2 --no-video --out results/eval100 ;;
  train) # one more round for the lunge punch, from the distributed weights. Needs an NVIDIA GPU (pip install "jax[cuda12]==0.12.1")
    exec env JAX_PLATFORMS=cuda "$PY" scripts/train_step2.py --mode production $OPT --scene data/unitree_g1/scene.xml --out results/train --steps 983040000 --envs 4096 --eval-envs 256 --evals 1251 --batch-size 1024 --num-minibatches 4 --learning-rate 1e-4 --disable-stop-line --seconds "${1:-9000}" --restore weights/oizuki.npz --start-bank reference/start_bank.npz ;;
  *) sed -n 2p "$0"; exit 1 ;;
esac
