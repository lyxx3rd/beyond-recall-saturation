#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" Full_Rerun_3A_3B/scripts/split_positive_only_data.py \
  --input-jsonl Full_Rerun_3A_3B/data/stage2_positive_only.jsonl \
  --train-output Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl \
  --eval-output Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl \
  --report-json Full_Rerun_3A_3B/reports/positive_only_split_report.json \
  --train-ratio 0.95 \
  --seed 42 \
  --test-ref-dir Full_Rerun_3A_3B/data/test_refs
