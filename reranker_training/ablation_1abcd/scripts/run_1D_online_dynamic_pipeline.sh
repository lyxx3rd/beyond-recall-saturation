#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_SWIFT="${PYTHON_SWIFT:-python}"
PYTHON_VLLM="${PYTHON_VLLM:-python}"

RUN_NAME="${RUN_NAME:-1D_online_dynamic_negatives_0p6b}"
RUN_DIR="${RUN_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/runs/${RUN_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-${RUN_DIR}/output}"
REPORT_DIR="${REPORT_DIR:-${RUN_DIR}/reports}"
LOG_DIR="${LOG_DIR:-${RUN_DIR}/logs}"
mkdir -p "${OUTPUT_DIR}" "${REPORT_DIR}" "${LOG_DIR}"

BASE_MODEL="${BASE_MODEL:-${QWEN3_RERANKER_0P6B_PATH}}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
TRAIN_JSONL="${TRAIN_JSONL:-Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl}"
DEV_JSONL="${DEV_JSONL:-Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export CUDA_VISIBLE_DEVICES
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-0}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-0}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-5}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TOP_K_RERANK="${TOP_K_RERANK:-10}"
NUM_NEGATIVES_PER_QUERY="${NUM_NEGATIVES_PER_QUERY:-12}"
MAX_POSITIVES_PER_QUERY="${MAX_POSITIVES_PER_QUERY:-2}"
GLOBAL_QUERY_UPDATE_SIZE="${GLOBAL_QUERY_UPDATE_SIZE:-8}"
TRAIN_PAIR_BATCH_SIZE="${TRAIN_PAIR_BATCH_SIZE:-32}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-8}"
LR="${LR:-3e-6}"
MIN_LR_RATIO="${MIN_LR_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
MAX_LENGTH="${MAX_LENGTH:-1536}"
MAX_QUERY_CHARS="${MAX_QUERY_CHARS:-384}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
GENERATION_TOKEN_BUFFER="${GENERATION_TOKEN_BUFFER:-8}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
ROUND_ID="${ROUND_ID:-1}"
ROUND_SCHEDULE="${ROUND_SCHEDULE:-}"
EVAL_SHARDS="${EVAL_SHARDS:-${NPROC_PER_NODE}}"
EVAL_STEPS="${EVAL_STEPS:-50}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-5}"
EARLY_STOPPING_METRIC="${EARLY_STOPPING_METRIC:-NDCG}"
EARLY_STOPPING_MIN_DELTA="${EARLY_STOPPING_MIN_DELTA:-0.0}"
QUERY_BATCH_SIZE=1
GRAD_ACCUM_STEPS=$(( (GLOBAL_QUERY_UPDATE_SIZE + NPROC_PER_NODE * QUERY_BATCH_SIZE - 1) / (NPROC_PER_NODE * QUERY_BATCH_SIZE) ))

TRAIN_REPORT="${REPORT_DIR}/train_report.json"
INTERNAL_EVAL_DIR="${REPORT_DIR}/internal_eval"
EXTERNAL_EVAL_JSON="${REPORT_DIR}/external_eval.json"

cat > "${RUN_DIR}/run_config.json" <<JSON
{
  "run_name": "${RUN_NAME}",
  "base_model": "${BASE_MODEL}",
  "train_jsonl": "${TRAIN_JSONL}",
  "dev_jsonl": "${DEV_JSONL}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES}",
  "nproc_per_node": ${NPROC_PER_NODE},
  "max_train_samples": ${MAX_TRAIN_SAMPLES},
  "max_eval_samples": ${MAX_EVAL_SAMPLES},
  "train_epochs": ${TRAIN_EPOCHS},
  "top_k_embedding": ${TOP_K_EMBEDDING},
  "top_k_rerank": ${TOP_K_RERANK},
  "num_negatives_per_query": ${NUM_NEGATIVES_PER_QUERY},
  "max_positives_per_query": ${MAX_POSITIVES_PER_QUERY},
  "global_query_update_size": ${GLOBAL_QUERY_UPDATE_SIZE},
  "query_batch_size": ${QUERY_BATCH_SIZE},
  "gradient_accumulation_steps": ${GRAD_ACCUM_STEPS},
  "train_pair_batch_size": ${TRAIN_PAIR_BATCH_SIZE},
  "score_batch_size": ${SCORE_BATCH_SIZE},
  "learning_rate": ${LR},
  "min_lr_ratio": ${MIN_LR_RATIO},
  "weight_decay": ${WEIGHT_DECAY},
  "max_grad_norm": ${MAX_GRAD_NORM},
  "max_length": ${MAX_LENGTH},
  "max_query_chars": ${MAX_QUERY_CHARS},
  "max_doc_chars": ${MAX_DOC_CHARS},
  "generation_token_buffer": ${GENERATION_TOKEN_BUFFER},
  "lora_rank": ${LORA_RANK},
  "lora_alpha": ${LORA_ALPHA},
  "lora_dropout": ${LORA_DROPOUT},
  "round_id": ${ROUND_ID},
  "round_schedule": "${ROUND_SCHEDULE}",
  "eval_shards": ${EVAL_SHARDS},
  "eval_steps": ${EVAL_STEPS},
  "early_stopping_patience": ${EARLY_STOPPING_PATIENCE},
  "early_stopping_metric": "${EARLY_STOPPING_METRIC}",
  "early_stopping_min_delta": ${EARLY_STOPPING_MIN_DELTA}
}
JSON

echo "[1D_online] run_dir=${RUN_DIR}"
echo "[1D_online] base_model=${BASE_MODEL}"
echo "[1D_online] train_jsonl=${TRAIN_JSONL} max_train_samples=${MAX_TRAIN_SAMPLES}"
echo "[1D_online] dev_jsonl=${DEV_JSONL} max_eval_samples=${MAX_EVAL_SAMPLES}"
echo "[1D_online] cuda=${CUDA_VISIBLE_DEVICES} nproc=${NPROC_PER_NODE}"
echo "[1D_online] top_k_embedding=${TOP_K_EMBEDDING} top_k_rerank=${TOP_K_RERANK} negatives=${NUM_NEGATIVES_PER_QUERY}"
echo "[1D_online] update_size=${GLOBAL_QUERY_UPDATE_SIZE} grad_accum=${GRAD_ACCUM_STEPS} lr=${LR} min_lr_ratio=${MIN_LR_RATIO} round_id=${ROUND_ID} round_schedule=${ROUND_SCHEDULE:-<none>}"
echo "[1D_online] lora_rank=${LORA_RANK} lora_alpha=${LORA_ALPHA} lora_dropout=${LORA_DROPOUT} weight_decay=${WEIGHT_DECAY} max_grad_norm=${MAX_GRAD_NORM}"
echo "[1D_online] train_epochs=${TRAIN_EPOCHS} eval_steps=${EVAL_STEPS} early_stop_patience=${EARLY_STOPPING_PATIENCE} metric=${EARLY_STOPPING_METRIC}"

"${PYTHON_SWIFT}" -m torch.distributed.run \
  --nproc_per_node "${NPROC_PER_NODE}" \
  Stage3/train_stage3_online_hf.py \
  --train-jsonl "${TRAIN_JSONL}" \
  --dev-jsonl "${DEV_JSONL}" \
  --output-dir "${OUTPUT_DIR}" \
  --report-json "${TRAIN_REPORT}" \
  --eval-output-dir "${INTERNAL_EVAL_DIR}" \
  --model "${BASE_MODEL}" \
  --rag-url "${RAG_URL}" \
  --top-k-embedding "${TOP_K_EMBEDDING}" \
  --max-query-chars "${MAX_QUERY_CHARS}" \
  --max-doc-chars "${MAX_DOC_CHARS}" \
  --max-train-samples "${MAX_TRAIN_SAMPLES}" \
  --max-dev-samples "${MAX_EVAL_SAMPLES}" \
  --num-train-epochs "${TRAIN_EPOCHS}" \
  --query-batch-size "${QUERY_BATCH_SIZE}" \
  --train-pair-batch-size "${TRAIN_PAIR_BATCH_SIZE}" \
  --global-query-update-size "${GLOBAL_QUERY_UPDATE_SIZE}" \
  --learning-rate "${LR}" \
  --min-lr-ratio "${MIN_LR_RATIO}" \
  --warmup-ratio 0.03 \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-grad-norm "${MAX_GRAD_NORM}" \
  --max-length "${MAX_LENGTH}" \
  --score-batch-size "${SCORE_BATCH_SIZE}" \
  --num-negatives-per-query "${NUM_NEGATIVES_PER_QUERY}" \
  --max-positives-per-query "${MAX_POSITIVES_PER_QUERY}" \
  --round-id "${ROUND_ID}" \
  --round-schedule "${ROUND_SCHEDULE}" \
  --lora-rank "${LORA_RANK}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --target-modules q_proj,k_proj,v_proj \
  --fp16 \
  --gradient-checkpointing \
  --logging-steps 5 \
  --eval-steps "${EVAL_STEPS}" \
  --early-stopping-patience "${EARLY_STOPPING_PATIENCE}" \
  --early-stopping-metric "${EARLY_STOPPING_METRIC}" \
  --early-stopping-min-delta "${EARLY_STOPPING_MIN_DELTA}" \
  --eval-top-k-embedding "${TOP_K_EMBEDDING}" \
  --eval-top-k-rerank "${TOP_K_RERANK}" \
  --save-steps 10 \
  2>&1 | tee "${LOG_DIR}/train.log"

echo "[1D_online] external eval shards=${EVAL_SHARDS}"
EVAL_LORA_PATH="${OUTPUT_DIR}"
if [ -s "${OUTPUT_DIR}/best_checkpoint.txt" ]; then
  EVAL_LORA_PATH="$(tr -d '\n' < "${OUTPUT_DIR}/best_checkpoint.txt")"
fi
echo "[1D_online] external eval lora_path=${EVAL_LORA_PATH}"
IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if [ "${EVAL_SHARDS}" -lt 1 ]; then
  echo "[1D_online] EVAL_SHARDS must be >= 1" >&2
  exit 1
fi
if [ "${EVAL_SHARDS}" -gt "${#GPU_IDS[@]}" ]; then
  echo "[1D_online] EVAL_SHARDS=${EVAL_SHARDS} exceeds gpu count=${#GPU_IDS[@]}" >&2
  exit 1
fi

eval_reports=()
eval_pids=()
for ((shard=0; shard<EVAL_SHARDS; shard++)); do
  shard_json="${REPORT_DIR}/external_eval_shard${shard}.json"
  shard_log="${LOG_DIR}/external_eval_shard${shard}.log"
  eval_reports+=("${shard_json}")
  CUDA_VISIBLE_DEVICES="${GPU_IDS[$shard]}" "${PYTHON_VLLM}" Stage3/evaluate_stage3_dev.py \
    --dev-jsonl "${DEV_JSONL}" \
    --output-json "${shard_json}" \
    --reranker-model "${BASE_MODEL}" \
    --enable-lora \
    --lora-path "${EVAL_LORA_PATH}" \
    --rag-url "${RAG_URL}" \
    --top-k-embedding "${TOP_K_EMBEDDING}" \
    --top-k-rerank "${TOP_K_RERANK}" \
    --max-doc-chars "${MAX_DOC_CHARS}" \
    --max-samples "${MAX_EVAL_SAMPLES}" \
    --shard-id "${shard}" \
    --num-shards "${EVAL_SHARDS}" \
    --tensor-parallel-size 1 \
    --max-model-len "${MAX_LENGTH}" \
    --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
    --gpu-memory-utilization 0.8 \
    --score-batch-size 64 \
    > "${shard_log}" 2>&1 &
  eval_pids+=("$!")
  echo "[1D_online] eval shard=${shard}/${EVAL_SHARDS} gpu=${GPU_IDS[$shard]} pid=${eval_pids[$shard]} log=${shard_log}"
done

for pid in "${eval_pids[@]}"; do
  wait "${pid}"
done

"${PYTHON_SWIFT}" Stage3/merge_stage3_eval_shards.py \
  --inputs "${eval_reports[@]}" \
  --output-json "${EXTERNAL_EVAL_JSON}" \
  > "${LOG_DIR}/external_eval_merge.log" 2>&1

"${PYTHON_SWIFT}" - "${EXTERNAL_EVAL_JSON}" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
m = data.get("metrics", {})
print(
    "[1D_online] external_eval: "
    f"n={data.get('num_samples')} miss={data.get('embedding_recall_miss')} "
    f"MRR={m.get('MRR', 0):.6f} NDCG={m.get('NDCG', 0):.6f} "
    f"Recall@10={m.get('Recall@10', 0):.6f} HitRate={m.get('HitRate', 0):.6f}"
)
PY

echo "[1D_online] done"
echo "[1D_online] train_report=${TRAIN_REPORT}"
echo "[1D_online] eval_report=${EXTERNAL_EVAL_JSON}"
