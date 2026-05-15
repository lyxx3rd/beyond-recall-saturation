#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/online_ab_test/logs"
mkdir -p "${LOG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-Full_Rerun_3A_3B/online_ab_test/output}"
JUDGMENT_JSONL="${JUDGMENT_JSONL:-${OUTPUT_DIR}/judge_qwen36_flash_full.jsonl}"
SUMMARY_JSON="${SUMMARY_JSON:-${OUTPUT_DIR}/judge_qwen36_flash_full_summary.json}"

setsid bash -c '
  set -euo pipefail
  echo "[qwen_flash_judge_full] step 1/2: judge online AB pairs"
  "'"${PYTHON_BIN}"'" -u Full_Rerun_3A_3B/online_ab_test/judge_online_ab_qwen_flash.py \
    --output-jsonl "'"${JUDGMENT_JSONL}"'" "$@"
  echo "[qwen_flash_judge_full] step 2/2: summarize judgments"
  "'"${PYTHON_BIN}"'" Full_Rerun_3A_3B/online_ab_test/summarize_online_ab_judgments.py \
    --judgment-jsonl "'"${JUDGMENT_JSONL}"'" \
    --output-json "'"${SUMMARY_JSON}"'"
  echo "[qwen_flash_judge_full] summary_json='"${SUMMARY_JSON}"'"
' bash "$@" > "${LOG_DIR}/qwen_flash_judge_full.log" 2>&1 &
echo "$!" > "${LOG_DIR}/qwen_flash_judge_full.pid"
echo "[qwen_flash_judge_full] started pid=$(cat "${LOG_DIR}/qwen_flash_judge_full.pid") log=${LOG_DIR}/qwen_flash_judge_full.log"
echo "[qwen_flash_judge_full] judgment=${JUDGMENT_JSONL}"
echo "[qwen_flash_judge_full] summary=${SUMMARY_JSON}"
