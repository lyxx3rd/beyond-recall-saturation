#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/negative_mining/stage2_reranker/run_mine_stage2_reranker_sharded.sh "$@" > "${LOG_DIR}/stage2_reranker_mining_sharded.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage2_reranker_mining_sharded.pid"
echo "[stage2_mining_sharded] started pid=$(cat "${LOG_DIR}/stage2_reranker_mining_sharded.pid") log=${LOG_DIR}/stage2_reranker_mining_sharded.log"
