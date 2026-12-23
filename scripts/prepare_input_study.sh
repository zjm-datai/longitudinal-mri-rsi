#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/zhujunmiao/longitudinal-mri-rsi
test "$(pwd -P)" = /data/workspace/zhujunmiao/longitudinal-mri-rsi
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
mkdir -p logs
.venv/bin/python -m unittest discover -s tests -v > logs/input-study-tests.log 2>&1
tail -5 logs/input-study-tests.log
.venv/bin/python -m mri_exp.cli prepare-input-study > logs/input-study-prepare.json
printf 'All four input representations rendered.\n'
for variant in axial8_mosaic axial16_mosaic triplane16_mosaic axial8_independent; do
  printf 'CPU processor audit: %s\n' "$variant"
  .venv/bin/python -m mri_exp.cli audit-input-budget --variant "$variant"
done
.venv/bin/python -m mri_exp.cli input-study-status
