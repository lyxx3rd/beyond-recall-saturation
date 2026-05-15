#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/training/stage2/train_stage2_reranker.sh > "${LOG_DIR}/stage2_reranker_train.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage2_reranker_train.pid"
echo "[stage2_reranker_train] started pid=$(cat "${LOG_DIR}/stage2_reranker_train.pid") log=${LOG_DIR}/stage2_reranker_train.log"
