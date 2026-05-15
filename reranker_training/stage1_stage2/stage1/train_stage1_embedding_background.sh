#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/training/stage1/train_stage1_embedding.sh > "${LOG_DIR}/stage1_embedding_train.log" 2>&1 &
echo "$!" > "${LOG_DIR}/stage1_embedding_train.pid"
echo "[stage1_embedding_train] started pid=$(cat "${LOG_DIR}/stage1_embedding_train.pid") log=${LOG_DIR}/stage1_embedding_train.log"
