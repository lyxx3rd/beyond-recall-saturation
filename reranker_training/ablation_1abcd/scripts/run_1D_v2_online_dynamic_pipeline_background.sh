#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${RUN_NAME:-1D_v2_online_dynamic_schedule_0_1_2_2_2_0p6b}"
RUN_DIR="${RUN_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/runs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${RUN_NAME}.log}"

mkdir -p "${LOG_DIR}" "${RUN_DIR}"
RUN_NAME="${RUN_NAME}" RUN_DIR="${RUN_DIR}" nohup bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_1D_v2_online_dynamic_pipeline.sh > "${LOG_FILE}" 2>&1 &
PID="$!"
echo "[1D_v2_bg] pid=${PID}"
echo "[1D_v2_bg] log=${LOG_FILE}"
echo "[1D_v2_bg] run_dir=${RUN_DIR}"
