#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/logs"
mkdir -p "${LOG_DIR}"

RUN_NAME="${RUN_NAME:-stage1_embedding_4b}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/${RUN_NAME}.log}"
PID_PATH="${PID_PATH:-${LOG_DIR}/${RUN_NAME}.pid}"

setsid bash Full_Rerun_3A_3B/reranker_4b_pipeline/scripts/run_stage1_embedding_4b_pipeline.sh > "${LOG_PATH}" 2>&1 &
echo "$!" > "${PID_PATH}"
echo "[${RUN_NAME}] started pid=$(cat "${PID_PATH}") log=${LOG_PATH}"
