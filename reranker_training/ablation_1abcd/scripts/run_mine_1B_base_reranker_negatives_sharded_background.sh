#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/ablation_1abcd_0p6b/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_mine_1B_base_reranker_negatives_sharded.sh "$@" > "${LOG_DIR}/1B_base_reranker_mining_sharded.log" 2>&1 &
echo "$!" > "${LOG_DIR}/1B_base_reranker_mining_sharded.pid"
echo "[1B_mining_sharded] started pid=$(cat "${LOG_DIR}/1B_base_reranker_mining_sharded.pid") log=${LOG_DIR}/1B_base_reranker_mining_sharded.log"
