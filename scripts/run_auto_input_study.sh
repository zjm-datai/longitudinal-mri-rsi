#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/zhujunmiao/longitudinal-mri-rsi
test "$(pwd -P)" = /data/workspace/zhujunmiao/longitudinal-mri-rsi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
test ! -e .project-lock
.venv/bin/python -m unittest discover -s tests -v > logs/auto-input-tests.log 2>&1
tail -5 logs/auto-input-tests.log
for variant in axial8_mosaic axial16_mosaic triplane16_mosaic axial8_independent; do
  .venv/bin/python -m mri_exp.cli auto-qc --variant "$variant"
  .venv/bin/python -m mri_exp.cli audit-input-budget --variant "$variant"
done
.venv/bin/python -u -m mri_exp.cli run-input-study --gpu 0 --confirm-gpu-use
.venv/bin/python -m mri_exp.cli input-study-status
test ! -e .project-lock
