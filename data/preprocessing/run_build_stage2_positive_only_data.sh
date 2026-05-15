#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"

"${PYTHON_BIN}" Full_Rerun_3A_3B/scripts/build_stage2_positive_only_data.py \
  --output-jsonl Full_Rerun_3A_3B/data/stage2_positive_only.jsonl \
  --report-json Full_Rerun_3A_3B/reports/stage2_positive_only_report.json
