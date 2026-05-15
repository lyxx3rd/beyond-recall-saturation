#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/online_ab_test/logs"
mkdir -p "${LOG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export CUDA_VISIBLE_DEVICES

setsid "${PYTHON_BIN}" -u Full_Rerun_3A_3B/online_ab_test/run_online_ab_retrieval.py "$@" > "${LOG_DIR}/online_ab_retrieval.log" 2>&1 &
echo "$!" > "${LOG_DIR}/online_ab_retrieval.pid"
echo "[online_ab] started pid=$(cat "${LOG_DIR}/online_ab_retrieval.pid") log=${LOG_DIR}/online_ab_retrieval.log"

