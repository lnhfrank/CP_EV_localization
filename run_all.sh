#!/bin/bash
# Runs every step of the final report in order (see README.md), on one GPU.
# Usage: PY=/path/to/main/python LP=/path/to/lirpa/python GPU=0 bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
LP=${LP:-python}
GPU=${GPU:-0}
D=results/robust/dense
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. Logits under random noise and PGD, and IBP bounds, with the error on all buses and on one bus at a time
for bus in 34bus 123bus; do
  for arm in clean_trained noise_trained; do
    $PY scripts/robust_eval.py --bus $bus --backbone GCN --arm $arm --gpu $GPU
    $PY scripts/robust_eval.py --bus $bus --backbone GCN --arm $arm --gpu $GPU --single
  done
done

# 2. CROWN bounds on the 34-bus feeder: noise-trained models with the error on all buses and on one bus at a
#    time, clean-trained models with error-free substation buses
$PY scripts/export_dense.py --bus 34bus --backbone GCN --arm noise_trained --seeds 42 43 44 45 46
$PY scripts/export_dense.py --bus 34bus --backbone GCN --arm clean_trained --seeds 42 43 44
for s in 42 43 44 45 46; do
  $LP scripts/crown_eval.py $D/34bus_GCN_noise_trained_$s.pt --methods CROWN --snr 90 80 70 60 50 40 30 --batch 2 --gpu $GPU
  $LP scripts/crown_eval.py $D/34bus_GCN_noise_trained_$s.pt --methods CROWN --snr 60 40 20 5 --batch 2 --scope single --buses 0 22 --gpu $GPU
  $LP scripts/crown_eval.py $D/34bus_GCN_noise_trained_$s.pt --methods CROWN --snr 60 40 20 5 --batch 2 --scope single --buses 22 37 --gpu $GPU
done
for s in 42 43 44; do
  $LP scripts/crown_eval.py $D/34bus_GCN_clean_trained_$s.pt --methods CROWN --snr 90 80 70 60 50 40 30 --batch 2 --scope nosub --gpu $GPU
done

# 3. Run times of the forward pass, IBP and PGD
$PY scripts/timing.py --gpu $GPU

# 4. Conformal metrics over 100 random calibration and test cuts
$PY scripts/robust_analysis.py

# 5. Other inspection rules, attack types, calibration size
$PY scripts/conformal_extra.py

# 6. Tables and figures of the report
$PY scripts/make_tables.py
$PY scripts/plot_robust.py
$PY scripts/plot_power.py
$PY scripts/plot_extra.py
