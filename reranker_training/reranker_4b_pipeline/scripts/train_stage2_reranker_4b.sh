#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
BASE_MODEL="${BASE_MODEL:-${STAGE1_4B_RERANKER_PATH}}"
CACHE_DIR="${CACHE_DIR:-Full_Rerun_3A_3B/reranker_4b_pipeline/cache/stage2_4b_reranker_mined_stage1_4b}"
OUTPUT_DIR="${OUTPUT_DIR:-Full_Rerun_3A_3B/reranker_4b_pipeline/output/reranker_4b_stage2_reranker_mined}"

PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"

"${SWIFT_BIN}" sft \
  --model "${BASE_MODEL}" \
  --task_type generative_reranker \
  --loss_type pointwise_reranker \
  \
  --tuner_type lora \
  --num_train_epochs 5 \
  \
  --torch_dtype float16 \
  \
  --cached_dataset "${CACHE_DIR}/train" \
  --cached_val_dataset "${CACHE_DIR}/val" \
  \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine_with_min_lr \
  --lr_scheduler_kwargs '{"min_lr": 5e-7}' \
  --warmup_ratio 0.03 \
  --gradient_checkpointing true \
  \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  \
  --max_length 1536 \
  \
  --eval_strategy steps \
  --eval_steps 50 \
  \
  --save_strategy steps \
  --save_steps 50 \
  --save_total_limit 3 \
  \
  --load_best_model_at_end true \
  --metric_for_best_model eval_ndcg \
  --greater_is_better true \
  --early_stop_interval 5 \
  \
  --logging_steps 50 \
  --dataloader_drop_last true \
  \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules q_proj k_proj v_proj \
  \
  --output_dir "${OUTPUT_DIR}"

