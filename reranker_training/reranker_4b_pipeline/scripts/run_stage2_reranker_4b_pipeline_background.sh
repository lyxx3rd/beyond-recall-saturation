#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/reranker_4b_pipeline/scripts/run_stage2_reranker_4b_pipeline.sh "$@" > "${LOG_DIR}/stage2_reranker_4b_pipeline.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage2_reranker_4b_pipeline.pid"
echo "[4B_stage2_pipeline] started pid=$(cat "${LOG_DIR}/stage2_reranker_4b_pipeline.pid") log=${LOG_DIR}/stage2_reranker_4b_pipeline.log"

