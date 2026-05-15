#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/ablation_1abcd_0p6b/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_mine_1B_base_reranker_negatives.sh "$@" > "${LOG_DIR}/1B_base_reranker_mining.log" 2>&1 &
echo "$!" > "${LOG_DIR}/1B_base_reranker_mining.pid"
echo "[1B_mining] started pid=$(cat "${LOG_DIR}/1B_base_reranker_mining.pid") log=${LOG_DIR}/1B_base_reranker_mining.log"
