#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/embedding_tradeoff/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/embedding_tradeoff/run_embedding_tradeoff.sh > "${LOG_DIR}/embedding_tradeoff.log" 2>&1 &
echo "$!" > "${LOG_DIR}/embedding_tradeoff.pid"
echo "[embedding_tradeoff] started pid=$(cat "${LOG_DIR}/embedding_tradeoff.pid") log=${LOG_DIR}/embedding_tradeoff.log"
