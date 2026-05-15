#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-Full_Rerun_3A_3B}"
ABLATION_DIR="${ABLATION_DIR:-${ROOT_DIR}/ablation_1abcd_0p6b}"
LOG_DIR="${LOG_DIR:-${ABLATION_DIR}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/ablation_1abcd_0p6b_standard_eval_4gpu.log}"

mkdir -p "${LOG_DIR}"
nohup bash "${ABLATION_DIR}/scripts/run_ablation_standard_eval_4gpu.sh" > "${LOG_FILE}" 2>&1 &
PID="$!"
echo "[ablation_eval_4gpu_bg] pid=${PID}"
echo "[ablation_eval_4gpu_bg] log=${LOG_FILE}"
