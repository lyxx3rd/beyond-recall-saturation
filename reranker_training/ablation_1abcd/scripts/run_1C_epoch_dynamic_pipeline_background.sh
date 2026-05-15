#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/ablation_1abcd_0p6b/logs"
mkdir -p "${LOG_DIR}"

RUN_NAME="${RUN_NAME:-1C_epoch_dynamic_negatives_0p6b}"
LOG_PATH="${LOG_PATH:-${LOG_DIR}/${RUN_NAME}.log}"
PID_PATH="${PID_PATH:-${LOG_DIR}/${RUN_NAME}.pid}"

setsid bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_1C_epoch_dynamic_pipeline.sh "$@" > "${LOG_PATH}" 2>&1 &
echo "$!" > "${PID_PATH}"
echo "[${RUN_NAME}] started pid=$(cat "${PID_PATH}") log=${LOG_PATH}"
