#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
STAGE2_LORA_PATH="${STAGE2_LORA_PATH:-${REPO_ROOT}/Full_Rerun_3A_3B/reranker_4b_pipeline/output/reranker_4b_stage2_reranker_mined/v0-20260506-183714/checkpoint-350}"
OUTPUT_DIR="${OUTPUT_DIR:-${STAGE2_4B_RERANKER_PATH}}"
FORCE_MERGE="${FORCE_MERGE:-0}"

if [[ -f "${OUTPUT_DIR}/config.json" && "${FORCE_MERGE}" != "1" ]]; then
  echo "[4B_stage2_merge] merged model already exists: ${OUTPUT_DIR}"
  echo "[4B_stage2_merge] set FORCE_MERGE=1 to rebuild it"
  exit 0
fi

echo "[4B_stage2_merge] adapter=${STAGE2_LORA_PATH}"
echo "[4B_stage2_merge] output=${OUTPUT_DIR}"

"${SWIFT_BIN}" export \
  --adapters "${STAGE2_LORA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --merge_lora true

