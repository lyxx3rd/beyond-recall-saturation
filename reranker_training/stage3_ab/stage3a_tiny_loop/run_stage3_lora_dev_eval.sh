#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

RUN_NAME="${RUN_NAME:-stage3a_full_5round}"
RUN_DIR="${RUN_DIR:-Full_Rerun_3A_3B/training/stage3/tiny_loop/runs/${RUN_NAME}}"
REPORT_DIR="${RUN_DIR}/reports"
LOG_DIR="${RUN_DIR}/logs"
EVAL_OUT_DIR="${REPORT_DIR}/stage3_lora_dev_eval"
mkdir -p "${EVAL_OUT_DIR}" "${LOG_DIR}"

PYTHON_VLLM="${PYTHON_VLLM:-python}"
PYTHON_SWIFT="${PYTHON_SWIFT:-python}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
STAGE2_BASE_MODEL="${STAGE2_BASE_MODEL:-${STAGE2_RERANKER_PATH}}"

GPU_LIST="${GPU_LIST:-0,1,2,3}"
ROUND_IDS="${ROUND_IDS:-0,1,2,3,4}"
DEV_JSONL="${DEV_JSONL:-${RUN_DIR}/data/eval_tiny.jsonl}"

TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-100}"
TOP_K_RERANK="${TOP_K_RERANK:-10}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
GENERATION_TOKEN_BUFFER="${GENERATION_TOKEN_BUFFER:-8}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-64}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
SELECT_METRIC="${SELECT_METRIC:-NDCG}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
IFS=',' read -r -a ROUNDS <<< "${ROUND_IDS}"
GPU_COUNT="${#GPUS[@]}"
if [[ "${GPU_COUNT}" -lt 1 ]]; then
  echo "[stage3-lora-dev-eval] empty GPU_LIST" >&2
  exit 1
fi

echo "[stage3-lora-dev-eval] run_dir=${RUN_DIR}"
echo "[stage3-lora-dev-eval] dev_jsonl=${DEV_JSONL}"
echo "[stage3-lora-dev-eval] rounds=${ROUND_IDS} gpu_list=${GPU_LIST}"
echo "[stage3-lora-dev-eval] output_dir=${EVAL_OUT_DIR}"

pids=()
launched=0
for idx in "${!ROUNDS[@]}"; do
  round_id="${ROUNDS[$idx]}"
  round_name="round${round_id}"
  ckpt_file="${REPORT_DIR}/${round_name}_best_checkpoint.txt"
  if [[ ! -s "${ckpt_file}" ]]; then
    echo "[stage3-lora-dev-eval] missing checkpoint file: ${ckpt_file}" >&2
    exit 1
  fi
  lora_path="$(tr -d '\n' < "${ckpt_file}")"
  output_json="${EVAL_OUT_DIR}/${round_name}_eval.json"
  log_path="${LOG_DIR}/stage3_lora_dev_eval_${round_name}.log"

  if [[ "${SKIP_EXISTING}" == "1" && -s "${output_json}" ]]; then
    echo "[stage3-lora-dev-eval] skip ${round_name}: existing ${output_json}"
  else
    gpu="${GPUS[$((launched % GPU_COUNT))]}"
    echo "[stage3-lora-dev-eval] start ${round_name} gpu=${gpu} lora=${lora_path}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_VLLM}" Stage3/evaluate_stage3_dev.py \
      --dev-jsonl "${DEV_JSONL}" \
      --output-json "${output_json}" \
      --reranker-model "${STAGE2_BASE_MODEL}" \
      --enable-lora \
      --lora-path "${lora_path}" \
      --rag-url "${RAG_URL}" \
      --top-k-embedding "${TOP_K_EMBEDDING}" \
      --top-k-rerank "${TOP_K_RERANK}" \
      --max-doc-chars "${MAX_DOC_CHARS}" \
      --tensor-parallel-size 1 \
      --max-model-len "${MAX_MODEL_LEN}" \
      --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --score-batch-size "${SCORE_BATCH_SIZE}" \
      > "${log_path}" 2>&1 &
    pids+=("$!")
    launched=$((launched + 1))
  fi

  if [[ "${#pids[@]}" -ge "${GPU_COUNT}" ]]; then
    failed=0
    for pid in "${pids[@]}"; do
      if ! wait "${pid}"; then
        failed=1
      fi
    done
    pids=()
    if [[ "${failed}" -ne 0 ]]; then
      echo "[stage3-lora-dev-eval] eval batch failed; see ${LOG_DIR}/stage3_lora_dev_eval_round*.log" >&2
      exit 1
    fi
  fi
done

if [[ "${#pids[@]}" -gt 0 ]]; then
  failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if [[ "${failed}" -ne 0 ]]; then
    echo "[stage3-lora-dev-eval] eval batch failed; see ${LOG_DIR}/stage3_lora_dev_eval_round*.log" >&2
    exit 1
  fi
fi

"${PYTHON_SWIFT}" Full_Rerun_3A_3B/training/stage3/tiny_loop/summarize_stage3_lora_dev_eval.py \
  --run-dir "${RUN_DIR}" \
  --eval-dir "${EVAL_OUT_DIR}" \
  --round-ids "${ROUND_IDS}" \
  --metric "${SELECT_METRIC}" \
  --output-json "${EVAL_OUT_DIR}/selection_summary.json"

echo "[stage3-lora-dev-eval] done summary=${EVAL_OUT_DIR}/selection_summary.json"
