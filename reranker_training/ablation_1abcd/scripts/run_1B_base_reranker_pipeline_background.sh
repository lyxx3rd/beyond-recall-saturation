#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/ablation_1abcd_0p6b/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_1B_base_reranker_pipeline.sh "$@" > "${LOG_DIR}/1B_base_reranker_pipeline.log" 2>&1 &
echo "$!" > "${LOG_DIR}/1B_base_reranker_pipeline.pid"
echo "[1B_pipeline] started pid=$(cat "${LOG_DIR}/1B_base_reranker_pipeline.pid") log=${LOG_DIR}/1B_base_reranker_pipeline.log"
