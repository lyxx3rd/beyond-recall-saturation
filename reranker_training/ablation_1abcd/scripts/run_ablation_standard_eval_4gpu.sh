#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${ROOT_DIR:-Full_Rerun_3A_3B}"
ABLATION_DIR="${ABLATION_DIR:-${ROOT_DIR}/ablation_1abcd_0p6b}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"

MANIFEST="${MANIFEST:-${ABLATION_DIR}/configs/eval_model_manifest.json}"
RESOLVED_MANIFEST="${RESOLVED_MANIFEST:-${ABLATION_DIR}/configs/eval_model_manifest.resolved.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${ABLATION_DIR}/reports/standard_eval}"
SHARD_DIR="${SHARD_DIR:-${OUTPUT_DIR}/shards}"
LOG_DIR="${LOG_DIR:-${ABLATION_DIR}/logs}"

RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
DATASETS="${DATASETS:-STARD,CSAID,EVAL}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TOP_K_RERANK="${TOP_K_RERANK:-30}"
METRIC_KS="${METRIC_KS:-10,20,30}"
MAX_QUERY_CHARS="${MAX_QUERY_CHARS:-384}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
GENERATION_TOKEN_BUFFER="${GENERATION_TOKEN_BUFFER:-8}"
SAVE_PREDICTIONS="${SAVE_PREDICTIONS:-0}"
REFRESH_MANIFEST="${REFRESH_MANIFEST:-1}"
SKIP_COMPLETED_REPORTS="${SKIP_COMPLETED_REPORTS:-1}"
SKIP_COMPLETED_SHARDS="${SKIP_COMPLETED_SHARDS:-1}"
VLLM_BASE_PORT="${VLLM_BASE_PORT:-45100}"
SHARD_START_DELAY_SECONDS="${SHARD_START_DELAY_SECONDS:-2}"

EVAL_SCRIPT="${ROOT_DIR}/evaluation/evaluate_reranker_standard.py"
PREPARE_SCRIPT="${ABLATION_DIR}/scripts/prepare_ablation_eval_models.py"
MERGE_SCRIPT="${ABLATION_DIR}/scripts/merge_standard_eval_shards.py"
SUMMARY_SCRIPT="${ABLATION_DIR}/scripts/summarize_standard_eval_reports.py"

mkdir -p "${OUTPUT_DIR}" "${SHARD_DIR}" "${LOG_DIR}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
NUM_SHARDS="${#GPUS[@]}"
if [ "${NUM_SHARDS}" -lt 1 ]; then
  echo "[ablation_eval_4gpu] empty GPU_LIST=${GPU_LIST}" >&2
  exit 1
fi

if [ "${REFRESH_MANIFEST}" = "1" ] || [ ! -f "${RESOLVED_MANIFEST}" ]; then
  "${PYTHON_BIN}" "${PREPARE_SCRIPT}" \
    --manifest "${MANIFEST}" \
    --resolved-output "${RESOLVED_MANIFEST}"
fi

mapfile -t MODEL_LINES < <("${PYTHON_BIN}" - "${RESOLVED_MANIFEST}" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    manifest = json.load(f)
for model in manifest["models"]:
    print(f"{model['name']}\t{model['eval_model_path']}")
PY
)

REPORTS=()
MODEL_INDEX=0
for line in "${MODEL_LINES[@]}"; do
  RUN_NAME="${line%%$'\t'*}"
  MODEL_PATH="${line#*$'\t'}"
  REPORT_JSON="${OUTPUT_DIR}/${RUN_NAME}_standard_eval.json"
  if [ "${SKIP_COMPLETED_REPORTS}" = "1" ] && [ -s "${REPORT_JSON}" ]; then
    echo "[ablation_eval_4gpu] skip completed report model=${RUN_NAME} report=${REPORT_JSON}"
    REPORTS+=("${REPORT_JSON}")
    MODEL_INDEX=$((MODEL_INDEX + 1))
    continue
  fi

  echo "[ablation_eval_4gpu] model=${RUN_NAME}"
  echo "[ablation_eval_4gpu] path=${MODEL_PATH}"

  PIDS=()
  SHARD_JSONS=()
  for SHARD_ID in "${!GPUS[@]}"; do
    GPU="${GPUS[${SHARD_ID}]}"
    SHARD_JSON="${SHARD_DIR}/${RUN_NAME}.shard${SHARD_ID}-of-${NUM_SHARDS}.json"
    SHARD_LOG="${LOG_DIR}/${RUN_NAME}_standard_eval_shard${SHARD_ID}-of-${NUM_SHARDS}.log"
    SHARD_JSONS+=("${SHARD_JSON}")
    if [ "${SKIP_COMPLETED_SHARDS}" = "1" ] && [ -s "${SHARD_JSON}" ]; then
      echo "[ablation_eval_4gpu] skip completed shard ${RUN_NAME} shard=${SHARD_ID}/${NUM_SHARDS} json=${SHARD_JSON}"
      continue
    fi

    CMD=(
      "${PYTHON_BIN}" "${EVAL_SCRIPT}"
      --run-name "${RUN_NAME}"
      --reranker-model "${MODEL_PATH}"
      --output-dir "${OUTPUT_DIR}"
      --output-json "${SHARD_JSON}"
      --rag-url "${RAG_URL}"
      --datasets "${DATASETS}"
      --top-k-embedding "${TOP_K_EMBEDDING}"
      --top-k-rerank "${TOP_K_RERANK}"
      --metric-ks "${METRIC_KS}"
      --max-query-chars "${MAX_QUERY_CHARS}"
      --max-doc-chars "${MAX_DOC_CHARS}"
      --max-model-len "${MAX_MODEL_LEN}"
      --score-batch-size "${SCORE_BATCH_SIZE}"
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
      --generation-token-buffer "${GENERATION_TOKEN_BUFFER}"
      --shard-id "${SHARD_ID}"
      --num-shards "${NUM_SHARDS}"
    )
    if [ "${SAVE_PREDICTIONS}" = "1" ]; then
      CMD+=(--save-predictions)
    fi

    PORT=$((VLLM_BASE_PORT + MODEL_INDEX * 100 + SHARD_ID * 10))
    echo "[ablation_eval_4gpu] start ${RUN_NAME} shard=${SHARD_ID}/${NUM_SHARDS} gpu=${GPU} log=${SHARD_LOG}"
    CUDA_VISIBLE_DEVICES="${GPU}" VLLM_PORT="${PORT}" MASTER_PORT="${PORT}" "${CMD[@]}" > "${SHARD_LOG}" 2>&1 &
    PIDS+=("$!")
    if [ "${SHARD_START_DELAY_SECONDS}" != "0" ]; then
      sleep "${SHARD_START_DELAY_SECONDS}"
    fi
  done

  FAIL=0
  for PID in "${PIDS[@]}"; do
    if ! wait "${PID}"; then
      FAIL=1
    fi
  done
  if [ "${FAIL}" -ne 0 ]; then
    echo "[ablation_eval_4gpu] failed model=${RUN_NAME}; inspect ${LOG_DIR}/${RUN_NAME}_standard_eval_shard*.log" >&2
    exit 1
  fi
  for SHARD_JSON in "${SHARD_JSONS[@]}"; do
    if [ ! -s "${SHARD_JSON}" ]; then
      echo "[ablation_eval_4gpu] missing shard json model=${RUN_NAME}: ${SHARD_JSON}" >&2
      exit 1
    fi
  done

  "${PYTHON_BIN}" "${MERGE_SCRIPT}" --output-json "${REPORT_JSON}" "${SHARD_JSONS[@]}"
  REPORTS+=("${REPORT_JSON}")
  MODEL_INDEX=$((MODEL_INDEX + 1))
done

"${PYTHON_BIN}" "${SUMMARY_SCRIPT}" \
  --output-json "${OUTPUT_DIR}/ablation_1abcd_0p6b_standard_eval_summary.json" \
  --output-csv "${OUTPUT_DIR}/ablation_1abcd_0p6b_standard_eval_summary.csv" \
  "${REPORTS[@]}"

echo "[ablation_eval_4gpu] done"
echo "[ablation_eval_4gpu] summary=${OUTPUT_DIR}/ablation_1abcd_0p6b_standard_eval_summary.csv"
