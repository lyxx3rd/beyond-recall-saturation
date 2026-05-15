#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
RERANKER_MODEL="${RERANKER_MODEL:-${STAGE1_4B_RERANKER_PATH}}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TARGET_NEGATIVES="${TARGET_NEGATIVES:-12}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
SEED="${SEED:-42}"
EVAL_SEED="${EVAL_SEED:-43}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
NUM_SHARDS="${NUM_SHARDS:-${#GPUS[@]}}"
if [[ "${NUM_SHARDS}" -ne "${#GPUS[@]}" ]]; then
  echo "[4B_stage2_mining_sharded] NUM_SHARDS must match GPU_LIST length for one-vLLM-per-GPU runs" >&2
  exit 1
fi

SHARD_DATA_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/data/mined/stage2_reranker_negatives/shards"
SHARD_REPORT_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/reports/stage2_reranker_shards"
mkdir -p "${SHARD_DATA_DIR}" "${SHARD_REPORT_DIR}" "Full_Rerun_3A_3B/reranker_4b_pipeline/logs"

run_split() {
  local split="$1"
  local input_jsonl="$2"
  local output_jsonl="$3"
  local output_report="$4"
  local seed="$5"
  shift 5

  mkdir -p "$(dirname "${output_jsonl}")" "$(dirname "${output_report}")"

  echo "[4B_stage2_mining_sharded] split=${split} shards=${NUM_SHARDS} gpus=${GPU_LIST}"
  echo "[4B_stage2_mining_sharded] reranker=${RERANKER_MODEL}"
  local pids=()
  local shard_jsonls=()
  local shard_reports=()

  for shard_id in $(seq 0 $((NUM_SHARDS - 1))); do
    local gpu="${GPUS[$shard_id]}"
    local shard_jsonl="${SHARD_DATA_DIR}/${split}_stage2_4b_reranker_mined.shard${shard_id}-of-${NUM_SHARDS}.jsonl"
    local shard_report="${SHARD_REPORT_DIR}/${split}_stage2_4b_reranker_mining_report.shard${shard_id}-of-${NUM_SHARDS}.json"
    local shard_log="Full_Rerun_3A_3B/reranker_4b_pipeline/logs/stage2_4b_reranker_mining_${split}_shard${shard_id}-of-${NUM_SHARDS}.log"
    shard_jsonls+=("${shard_jsonl}")
    shard_reports+=("${shard_report}")

    echo "[4B_stage2_mining_sharded] start split=${split} shard=${shard_id}/${NUM_SHARDS} gpu=${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" Full_Rerun_3A_3B/negative_mining/stage2_reranker/mine_stage2_reranker_negatives.py \
      --input-jsonl "${input_jsonl}" \
      --output-jsonl "${shard_jsonl}" \
      --report-json "${shard_report}" \
      --rag-url "${RAG_URL}" \
      --reranker-model "${RERANKER_MODEL}" \
      --top-k-embedding "${TOP_K_EMBEDDING}" \
      --target-negatives "${TARGET_NEGATIVES}" \
      --max-doc-chars "${MAX_DOC_CHARS}" \
      --max-model-len "${MAX_MODEL_LEN}" \
      --score-batch-size "${SCORE_BATCH_SIZE}" \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --seed "$((seed + shard_id))" \
      --shard-id "${shard_id}" \
      --num-shards "${NUM_SHARDS}" \
      "$@" > "${shard_log}" 2>&1 &
    pids+=("$!")
  done

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    echo "[4B_stage2_mining_sharded] split=${split} failed; see shard logs" >&2
    exit 1
  fi

  "${PYTHON_BIN}" Full_Rerun_3A_3B/negative_mining/stage2_reranker/merge_stage2_reranker_shards.py \
    --output-jsonl "${output_jsonl}" \
    --output-report "${output_report}" \
    --shard-jsonls "${shard_jsonls[@]}" \
    --shard-reports "${shard_reports[@]}"
}

run_split \
  train \
  Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl \
  Full_Rerun_3A_3B/reranker_4b_pipeline/data/mined/stage2_reranker_negatives/train_stage2_4b_reranker_mined.jsonl \
  Full_Rerun_3A_3B/reranker_4b_pipeline/reports/stage2_4b_reranker_mining_train_report.json \
  "${SEED}" \
  "$@"

run_split \
  eval \
  Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl \
  Full_Rerun_3A_3B/reranker_4b_pipeline/data/mined/stage2_reranker_negatives/eval_stage2_4b_reranker_mined.jsonl \
  Full_Rerun_3A_3B/reranker_4b_pipeline/reports/stage2_4b_reranker_mining_eval_report.json \
  "${EVAL_SEED}" \
  "$@"

