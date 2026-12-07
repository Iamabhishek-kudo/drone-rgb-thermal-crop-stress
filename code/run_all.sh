#!/usr/bin/env bash
# Runs the whole experiment. Expects data/RGB, data/TIR, data/PC (see GUIDE.md).
set -e
CODE=$(dirname "$0")
python "$CODE/prepare_data.py" --root data
python "$CODE/baseline_rf.py"  --data data/patches.npz --out results
for M in rgb thermal fusion; do
  python "$CODE/train_cnn.py" --modality $M --data data/patches.npz --out results
done
python "$CODE/evaluate.py" --data data/patches.npz --res results
# extra: how sensitive is the comparison to the 2 % labelling threshold? (Random Forest only, fast)
for T in 0.01 0.05; do
  python "$CODE/baseline_rf.py" --data data/patches.npz --out results/thr_$T --thr $T
done
python "$CODE/bootstrap_test.py" --data data/patches.npz --res results
