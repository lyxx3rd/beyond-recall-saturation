#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-Full_Rerun_3A_3B}"
ABLATION_DIR="${ABLATION_DIR:-${ROOT_DIR}/ablation_1abcd_0p6b}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SWIFT_BIN="${SWIFT_BIN:-swift}"
CUDA_VISIBLE_DEVICES_FOR_MERGE="${CUDA_VISIBLE_DEVICES_FOR_MERGE:-0}"

"${PYTHON_BIN}" "${ABLATION_DIR}/scripts/prepare_ablation_eval_models.py" \
  --manifest "${ABLATION_DIR}/configs/eval_model_manifest.json" \
  --resolved-output "${ABLATION_DIR}/configs/eval_model_manifest.resolved.json" \
  --merge \
  --skip-existing \
  --swift-bin "${SWIFT_BIN}" \
  --cuda-visible-devices "${CUDA_VISIBLE_DEVICES_FOR_MERGE}"
