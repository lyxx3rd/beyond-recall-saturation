#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/reranker_4b_pipeline/scripts/run_4b_stage_standard_eval.sh "$@" > "${LOG_DIR}/4b_stage_standard_eval.log" 2>&1 &
echo "$!" > "${LOG_DIR}/4b_stage_standard_eval.pid"
echo "[4B_stage_standard_eval] started pid=$(cat "${LOG_DIR}/4b_stage_standard_eval.pid") log=${LOG_DIR}/4b_stage_standard_eval.log"

