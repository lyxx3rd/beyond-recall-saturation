#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/negative_mining/stage1_embedding/run_mine_stage1_embedding.sh > "${LOG_DIR}/stage1_embedding_mining.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage1_embedding_mining.pid"
echo "[stage1_embedding_mining] started pid=$(cat "${LOG_DIR}/stage1_embedding_mining.pid") log=${LOG_DIR}/stage1_embedding_mining.log"
