#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

RUN_NAME="${RUN_NAME:-1C_epoch_dynamic_negatives_0p6b}"
RUN_DIR="${RUN_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/runs/${RUN_NAME}}"
DATA_DIR="${RUN_DIR}/data"
REPORT_DIR="${RUN_DIR}/reports"
CACHE_ROOT="${RUN_DIR}/cache"
OUTPUT_ROOT="${RUN_DIR}/output"
LOG_DIR="${RUN_DIR}/logs"

PYTHON_VLLM="${PYTHON_VLLM:-python}"
PYTHON_SWIFT="${PYTHON_SWIFT:-python}"
SWIFT_BIN="${SWIFT_BIN:-swift}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"

GPU_LIST="${GPU_LIST:-0,1,2,3}"
TRAIN_CUDA_VISIBLE_DEVICES="${GPU_LIST}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAGE2_BASE_MODEL="${STAGE2_BASE_MODEL:-${QWEN3_RERANKER_0P6B_PATH}}"
STAGE2_INIT_CKPT="${STAGE2_INIT_CKPT:-}"

ROUNDS="${ROUNDS:-5}"
TRAIN_SIZE="${TRAIN_SIZE:-0}"
EVAL_SIZE="${EVAL_SIZE:-0}"
MAX_QUERY_CHARS="${MAX_QUERY_CHARS:-384}"
MAX_POSITIVES="${MAX_POSITIVES:-2}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TOP_K_RERANK="${TOP_K_RERANK:-10}"
TARGET_NEGATIVES="${TARGET_NEGATIVES:-12}"
EASY_ANCHOR_KEEP_RATIO="${EASY_ANCHOR_KEEP_RATIO:-0.4}"
MINING_POLICY_SCHEDULE="${MINING_POLICY_SCHEDULE:-0,1,2,2,2}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
GENERATION_TOKEN_BUFFER="${GENERATION_TOKEN_BUFFER:-1}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
MINING_TENSOR_PARALLEL_SIZE="${MINING_TENSOR_PARALLEL_SIZE:-1}"
SEED="${SEED:-42}"

TRAIN_MAX_STEPS="${TRAIN_MAX_STEPS:-0}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-1}"
TRAIN_EVAL_STEPS="${TRAIN_EVAL_STEPS:-50}"
TRAIN_SAVE_STEPS="${TRAIN_SAVE_STEPS:-50}"
TRAIN_LOGGING_STEPS="${TRAIN_LOGGING_STEPS:-50}"
TRAIN_LR="${TRAIN_LR:-1e-5}"
TRAIN_MIN_LR="${TRAIN_MIN_LR:-5e-7}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-64}"
CACHE_VAL_RATIO="${CACHE_VAL_RATIO:-0.05}"

IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
NPROC_PER_NODE="${#GPUS[@]}"
MINING_NUM_SHARDS="${#GPUS[@]}"
if [[ "${MINING_NUM_SHARDS}" -ne "${#GPUS[@]}" ]]; then
  echo "[stage3a-tiny] MINING_NUM_SHARDS must match GPU_LIST length for one-vLLM-per-GPU mining" >&2
  exit 1
fi
EVAL_CUDA_VISIBLE_DEVICES="${GPUS[0]}"
IFS=',' read -r -a MINING_POLICIES <<< "${MINING_POLICY_SCHEDULE}"

policy_for_round() {
  local round_idx="$1"
  local last_idx=$(( ${#MINING_POLICIES[@]} - 1 ))
  if [[ "${round_idx}" -le "${last_idx}" ]]; then
    echo "${MINING_POLICIES[$round_idx]}"
  else
    echo "${MINING_POLICIES[$last_idx]}"
  fi
}

print_eval_summary() {
  local label="$1"
  local path="$2"
  "${PYTHON_SWIFT}" - "${label}" "${path}" <<'PY'
import json
import sys
label, path = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
m = data.get("metrics", {})
print(
    f"[stage3a-tiny] {label}: "
    f"n={data.get('num_samples')} miss={data.get('embedding_recall_miss')} "
    f"MRR={m.get('MRR', 0):.6f} NDCG={m.get('NDCG', 0):.6f} "
    f"Recall@{data.get('settings', {}).get('top_k_rerank')}={m.get('Recall@10', 0):.6f} "
    f"HitRate={m.get('HitRate', 0):.6f}"
)
PY
}

print_mine_summary() {
  local label="$1"
  local path="$2"
  "${PYTHON_SWIFT}" - "${label}" "${path}" <<'PY'
import json
import sys
label, path = sys.argv[1], sys.argv[2]
with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)
last = data.get("last_pos", {})
neg = data.get("negatives", {})
print(
    f"[stage3a-tiny] {label}: "
    f"queries={data.get('num_queries')} kept={data.get('num_kept_queries')} "
    f"skipped={data.get('num_skipped_queries')} recall_miss={data.get('num_recall_miss')} "
    f"last_pos_median={last.get('median')} last_pos_p90={last.get('p90')} "
    f"neg_total={neg.get('total')} neg_mean={neg.get('mean_per_query')}"
)
PY
}

print_train_summary() {
  local label="$1"
  local output_dir="$2"
  "${PYTHON_SWIFT}" - "${label}" "${output_dir}" <<'PY'
import json
import sys
from pathlib import Path
label, output_dir = sys.argv[1], Path(sys.argv[2])
states = list(output_dir.rglob("trainer_state.json"))
if not states:
    print(f"[stage3a-tiny] {label}: no trainer_state.json found")
    raise SystemExit(0)
state_path = max(states, key=lambda p: p.stat().st_mtime)
with state_path.open("r", encoding="utf-8") as f:
    state = json.load(f)
print(
    f"[stage3a-tiny] {label}: "
    f"global_step={state.get('global_step')} best_step={state.get('best_global_step')} "
    f"best_metric={state.get('best_metric')} "
    f"best_model_checkpoint={state.get('best_model_checkpoint')} state={state_path}"
)
PY
}

write_best_checkpoint_meta() {
  local label="$1"
  local output_dir="$2"
  local best_lora="$3"
  local output_json="$4"
  "${PYTHON_SWIFT}" - "${label}" "${output_dir}" "${best_lora}" "${output_json}" <<'PY'
import json
import sys
from pathlib import Path

label, output_dir, best_lora, output_json = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
states = list(output_dir.rglob("trainer_state.json"))
state_path = max(states, key=lambda p: p.stat().st_mtime) if states else None
state = {}
if state_path is not None:
    with state_path.open("r", encoding="utf-8") as f:
        state = json.load(f)

meta = {
    "round": label,
    "best_checkpoint": best_lora,
    "best_model_checkpoint": state.get("best_model_checkpoint") or best_lora,
    "best_metric": state.get("best_metric"),
    "best_global_step": state.get("best_global_step"),
    "global_step": state.get("global_step"),
    "trainer_state_path": str(state_path) if state_path else "",
}
output_json.parent.mkdir(parents=True, exist_ok=True)
output_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(
    f"[stage3a-tiny] {label}: "
    f"best_model_checkpoint={meta['best_model_checkpoint']} "
    f"best_metric={meta['best_metric']} best_step={meta['best_global_step']} "
    f"meta={output_json}"
)
PY
}

mkdir -p "${DATA_DIR}" "${REPORT_DIR}" "${CACHE_ROOT}" "${OUTPUT_ROOT}" "${LOG_DIR}"

cat > "${RUN_DIR}/run_config.json" <<JSON
{
  "run_name": "${RUN_NAME}",
  "rounds": ${ROUNDS},
  "stage2_base_model": "${STAGE2_BASE_MODEL}",
  "stage2_init_ckpt": "${STAGE2_INIT_CKPT}",
  "top_k_embedding": ${TOP_K_EMBEDDING},
  "top_k_rerank": ${TOP_K_RERANK},
  "target_negatives": ${TARGET_NEGATIVES},
  "mining_policy_schedule": "${MINING_POLICY_SCHEDULE}",
  "gpu_list": "${GPU_LIST}",
  "mining_num_shards": ${MINING_NUM_SHARDS},
  "eval_cuda_visible_devices": "${EVAL_CUDA_VISIBLE_DEVICES}",
  "train_cuda_visible_devices": "${TRAIN_CUDA_VISIBLE_DEVICES}",
  "nproc_per_node": ${NPROC_PER_NODE},
  "train_size": ${TRAIN_SIZE},
  "eval_size": ${EVAL_SIZE},
  "train_max_steps": ${TRAIN_MAX_STEPS},
  "train_epochs": ${TRAIN_EPOCHS},
  "train_lr": ${TRAIN_LR},
  "train_min_lr": ${TRAIN_MIN_LR},
  "train_eval_steps": ${TRAIN_EVAL_STEPS},
  "train_save_steps": ${TRAIN_SAVE_STEPS},
  "per_device_train_batch_size": ${PER_DEVICE_TRAIN_BATCH_SIZE},
  "per_device_eval_batch_size": ${PER_DEVICE_EVAL_BATCH_SIZE},
  "gradient_accumulation_steps": ${GRADIENT_ACCUMULATION_STEPS},
  "dataset_num_proc": ${DATASET_NUM_PROC},
  "cache_val_ratio": ${CACHE_VAL_RATIO},
  "max_model_len": ${MAX_MODEL_LEN},
  "generation_token_buffer": ${GENERATION_TOKEN_BUFFER},
  "max_query_chars": ${MAX_QUERY_CHARS},
  "max_doc_chars": ${MAX_DOC_CHARS},
  "max_positives": ${MAX_POSITIVES},
  "seed": ${SEED}
}
JSON

echo "[stage3a-tiny] run_dir=${RUN_DIR}"
echo "[stage3a-tiny] gpu_list=${GPU_LIST} mining_shards=${MINING_NUM_SHARDS} eval_gpu=${EVAL_CUDA_VISIBLE_DEVICES}"
echo "[stage3a-tiny] train_gpus=${TRAIN_CUDA_VISIBLE_DEVICES} nproc_per_node=${NPROC_PER_NODE}"
echo "[stage3a-tiny] rounds=${ROUNDS} mining_policy_schedule=${MINING_POLICY_SCHEDULE}"
echo "[stage3a-tiny] data split train_size=${TRAIN_SIZE} eval_size=${EVAL_SIZE} (0 means full split)"
"${PYTHON_SWIFT}" Full_Rerun_3A_3B/training/stage3/tiny_loop/make_tiny_split.py \
  --train-out "${DATA_DIR}/train_tiny.jsonl" \
  --eval-out "${DATA_DIR}/eval_tiny.jsonl" \
  --report-json "${REPORT_DIR}/tiny_split_report.json" \
  --train-size "${TRAIN_SIZE}" \
  --eval-size "${EVAL_SIZE}" \
  --max-query-chars "${MAX_QUERY_CHARS}" \
  --max-positives "${MAX_POSITIVES}" \
  --seed "${SEED}" \
  > "${LOG_DIR}/tiny_split.log" 2>&1

eval_model_args=(--reranker-model "${STAGE2_BASE_MODEL}")
if [[ -n "${STAGE2_INIT_CKPT}" ]]; then
  eval_model_args+=(--enable-lora --lora-path "${STAGE2_INIT_CKPT}")
fi

echo "[stage3a-tiny] initial external eval"
CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" "${PYTHON_VLLM}" Stage3/evaluate_stage3_dev.py \
  --dev-jsonl "${DATA_DIR}/eval_tiny.jsonl" \
  --output-json "${REPORT_DIR}/initial_eval.json" \
  "${eval_model_args[@]}" \
  --rag-url "${RAG_URL}" \
  --top-k-embedding "${TOP_K_EMBEDDING}" \
  --top-k-rerank "${TOP_K_RERANK}" \
  --max-doc-chars "${MAX_DOC_CHARS}" \
  --tensor-parallel-size "${MINING_TENSOR_PARALLEL_SIZE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --score-batch-size "${SCORE_BATCH_SIZE}" \
  > "${LOG_DIR}/initial_eval.log" 2>&1
print_eval_summary "initial_eval" "${REPORT_DIR}/initial_eval.json"

current_lora="${STAGE2_INIT_CKPT}"

for round_idx in $(seq 0 $((ROUNDS - 1))); do
  round_name="round${round_idx}"
  round_policy="$(policy_for_round "${round_idx}")"
  echo "[stage3a-tiny] ${round_name}: mining policy=${round_policy} current_lora=${current_lora:-<none>}"

  mining_args=(--reranker-model "${STAGE2_BASE_MODEL}")
  if [[ -n "${current_lora}" ]]; then
    mining_args+=(--enable-lora --lora-path "${current_lora}")
  fi

  if [[ "${MINING_NUM_SHARDS}" -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" "${PYTHON_VLLM}" Stage3/mine_stage3_negatives.py \
      --input-jsonl "${DATA_DIR}/train_tiny.jsonl" \
      --output-jsonl "${DATA_DIR}/${round_name}_train_mined.jsonl" \
      --report-json "${REPORT_DIR}/${round_name}_mine_report.json" \
      "${mining_args[@]}" \
      --rag-url "${RAG_URL}" \
      --top-k-embedding "${TOP_K_EMBEDDING}" \
      --max-doc-chars "${MAX_DOC_CHARS}" \
      --round-id "${round_policy}" \
      --target-negatives "${TARGET_NEGATIVES}" \
      --easy-anchor-keep-ratio "${EASY_ANCHOR_KEEP_RATIO}" \
      --tensor-parallel-size "${MINING_TENSOR_PARALLEL_SIZE}" \
      --max-model-len "${MAX_MODEL_LEN}" \
      --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --score-batch-size "${SCORE_BATCH_SIZE}" \
      --seed "$((SEED + round_idx))" \
      > "${LOG_DIR}/${round_name}_mine.log" 2>&1
  else
    shard_dir="${DATA_DIR}/shards/${round_name}"
    shard_report_dir="${REPORT_DIR}/shards/${round_name}"
    mkdir -p "${shard_dir}" "${shard_report_dir}"
    pids=()
    shard_jsonls=()
    shard_reports=()
    for shard_id in $(seq 0 $((MINING_NUM_SHARDS - 1))); do
      gpu="${GPUS[$shard_id]}"
      shard_jsonl="${shard_dir}/${round_name}_train_mined.shard${shard_id}-of-${MINING_NUM_SHARDS}.jsonl"
      shard_report="${shard_report_dir}/${round_name}_mine_report.shard${shard_id}-of-${MINING_NUM_SHARDS}.json"
      shard_jsonls+=("${shard_jsonl}")
      shard_reports+=("${shard_report}")
      echo "[stage3a-tiny] ${round_name}: start mining shard=${shard_id}/${MINING_NUM_SHARDS} gpu=${gpu}"
      CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_VLLM}" Stage3/mine_stage3_negatives.py \
        --input-jsonl "${DATA_DIR}/train_tiny.jsonl" \
        --output-jsonl "${shard_jsonl}" \
        --report-json "${shard_report}" \
        "${mining_args[@]}" \
        --rag-url "${RAG_URL}" \
        --top-k-embedding "${TOP_K_EMBEDDING}" \
        --max-doc-chars "${MAX_DOC_CHARS}" \
        --round-id "${round_policy}" \
        --target-negatives "${TARGET_NEGATIVES}" \
        --easy-anchor-keep-ratio "${EASY_ANCHOR_KEEP_RATIO}" \
        --tensor-parallel-size 1 \
        --max-model-len "${MAX_MODEL_LEN}" \
        --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
        --score-batch-size "${SCORE_BATCH_SIZE}" \
        --seed "$((SEED + round_idx + shard_id))" \
        --shard-id "${shard_id}" \
        --num-shards "${MINING_NUM_SHARDS}" \
        > "${LOG_DIR}/${round_name}_mine_shard${shard_id}-of-${MINING_NUM_SHARDS}.log" 2>&1 &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
      if ! wait "${pid}"; then
        failed=1
      fi
    done
    if [[ "${failed}" -ne 0 ]]; then
      echo "[stage3a-tiny] ${round_name}: mining shard failed; see ${LOG_DIR}/${round_name}_mine_shard*.log" >&2
      exit 1
    fi
    "${PYTHON_SWIFT}" Stage3/merge_stage3_mining_shards.py \
      --output-jsonl "${DATA_DIR}/${round_name}_train_mined.jsonl" \
      --output-report "${REPORT_DIR}/${round_name}_mine_report.json" \
      --shard-jsonls "${shard_jsonls[@]}" \
      --shard-reports "${shard_reports[@]}" \
      > "${LOG_DIR}/${round_name}_mine_merge.log" 2>&1
  fi
  print_mine_summary "${round_name}_mining" "${REPORT_DIR}/${round_name}_mine_report.json"

  echo "[stage3a-tiny] ${round_name}: building Swift cache"
  "${SWIFT_BIN}" export \
    --model "${STAGE2_BASE_MODEL}" \
    --task_type generative_reranker \
    --dataset "${DATA_DIR}/${round_name}_train_mined.jsonl" \
    --dataset_num_proc "${DATASET_NUM_PROC}" \
    --split_dataset_ratio "${CACHE_VAL_RATIO}" \
    --to_cached_dataset true \
    --output_dir "${CACHE_ROOT}/${round_name}" \
    > "${LOG_DIR}/${round_name}_cache.log" 2>&1

  train_args=(
    --model "${STAGE2_BASE_MODEL}"
    --task_type generative_reranker
    --loss_type pointwise_reranker
    --tuner_type lora
    --num_train_epochs "${TRAIN_EPOCHS}"
    --torch_dtype float16
    --cached_dataset "${CACHE_ROOT}/${round_name}/train"
    --cached_val_dataset "${CACHE_ROOT}/${round_name}/val"
    --learning_rate "${TRAIN_LR}"
    --lr_scheduler_type cosine_with_min_lr
    --lr_scheduler_kwargs "{\"min_lr\": ${TRAIN_MIN_LR}}"
    --warmup_ratio 0.03
    --gradient_checkpointing true
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --max_length "${MAX_MODEL_LEN}"
    --eval_strategy steps
    --eval_steps "${TRAIN_EVAL_STEPS}"
    --save_strategy steps
    --save_steps "${TRAIN_SAVE_STEPS}"
    --save_total_limit 3
    --load_best_model_at_end true
    --metric_for_best_model eval_ndcg
    --greater_is_better true
    --early_stop_interval 5
    --logging_steps "${TRAIN_LOGGING_STEPS}"
    --dataloader_drop_last true
    --lora_rank "${LORA_RANK}"
    --lora_alpha "${LORA_ALPHA}"
    --target_modules q_proj k_proj v_proj
    --output_dir "${OUTPUT_ROOT}/${round_name}"
  )
  if [[ "${TRAIN_MAX_STEPS}" -gt 0 ]]; then
    train_args+=(--max_steps "${TRAIN_MAX_STEPS}")
  fi
  if [[ -n "${current_lora}" ]]; then
    train_args+=(--adapters "${current_lora}")
  fi

  echo "[stage3a-tiny] ${round_name}: training"
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF}" \
  CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES}" \
  NPROC_PER_NODE="${NPROC_PER_NODE}" \
  "${SWIFT_BIN}" sft "${train_args[@]}" \
    > "${LOG_DIR}/${round_name}_train.log" 2>&1
  print_train_summary "${round_name}_training" "${OUTPUT_ROOT}/${round_name}"

  best_lora="$(
    "${PYTHON_SWIFT}" Stage3/find_best_swift_checkpoint.py \
      --output-dir "${OUTPUT_ROOT}/${round_name}" \
      --write-path "${REPORT_DIR}/${round_name}_best_checkpoint.txt"
  )"
  echo "[stage3a-tiny] ${round_name}: best_lora=${best_lora}"
  write_best_checkpoint_meta "${round_name}" "${OUTPUT_ROOT}/${round_name}" "${best_lora}" "${REPORT_DIR}/${round_name}_best_checkpoint.json"

  echo "[stage3a-tiny] ${round_name}: external eval"
  CUDA_VISIBLE_DEVICES="${EVAL_CUDA_VISIBLE_DEVICES}" "${PYTHON_VLLM}" Stage3/evaluate_stage3_dev.py \
    --dev-jsonl "${DATA_DIR}/eval_tiny.jsonl" \
    --output-json "${REPORT_DIR}/${round_name}_eval.json" \
    --reranker-model "${STAGE2_BASE_MODEL}" \
    --enable-lora \
    --lora-path "${best_lora}" \
    --rag-url "${RAG_URL}" \
    --top-k-embedding "${TOP_K_EMBEDDING}" \
    --top-k-rerank "${TOP_K_RERANK}" \
    --max-doc-chars "${MAX_DOC_CHARS}" \
    --tensor-parallel-size "${MINING_TENSOR_PARALLEL_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --generation-token-buffer "${GENERATION_TOKEN_BUFFER}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --score-batch-size "${SCORE_BATCH_SIZE}" \
    > "${LOG_DIR}/${round_name}_eval.log" 2>&1
  print_eval_summary "${round_name}_eval" "${REPORT_DIR}/${round_name}_eval.json"

  current_lora="${best_lora}"
done

"${PYTHON_SWIFT}" Full_Rerun_3A_3B/training/stage3/tiny_loop/summarize_tiny_loop.py \
  --run-dir "${RUN_DIR}" \
  --rounds "${ROUNDS}" \
  --output-json "${REPORT_DIR}/summary.json" \
  > "${LOG_DIR}/summary.log" 2>&1

echo "[stage3a-tiny] done"
echo "[stage3a-tiny] summary=${REPORT_DIR}/summary.json"
