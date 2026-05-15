#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/negative_mining/stage2_reranker/run_mine_stage2_reranker.sh "$@" > "${LOG_DIR}/stage2_reranker_mining.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage2_reranker_mining.pid"
echo "[stage2_mining] started pid=$(cat "${LOG_DIR}/stage2_reranker_mining.pid") log=${LOG_DIR}/stage2_reranker_mining.log"
