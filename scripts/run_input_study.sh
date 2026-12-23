#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/zhujunmiao/longitudinal-mri-rsi
test "$(pwd -P)" = /data/workspace/zhujunmiao/longitudinal-mri-rsi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
gpu="${1:?Pass the GPU index authorized for this run}"
if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
  printf 'GPU must be a numeric index; automatic device switching is disabled.\n' >&2
  exit 2
fi
.venv/bin/python -m mri_exp.cli run-input-study --gpu "$gpu" --confirm-gpu-use
