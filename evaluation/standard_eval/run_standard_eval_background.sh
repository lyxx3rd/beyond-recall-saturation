#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

LOG_DIR="Full_Rerun_3A_3B/logs"
mkdir -p "${LOG_DIR}"

setsid bash Full_Rerun_3A_3B/evaluation/run_standard_eval.sh "$@" > "${LOG_DIR}/standard_eval.log" 2>&1 &
echo "$!" > "${LOG_DIR}/standard_eval.pid"
echo "[standard_eval] started pid=$(cat "${LOG_DIR}/standard_eval.pid") log=${LOG_DIR}/standard_eval.log"
