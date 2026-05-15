#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
BASE_MODEL="${BASE_MODEL:-${QWEN3_RERANKER_4B_PATH}}"
TRAIN_DATA="${TRAIN_DATA:-Full_Rerun_3A_3B/data/mined/stage1/train_stage1_embedding_mined.jsonl}"
VAL_DATA="${VAL_DATA:-Full_Rerun_3A_3B/data/mined/stage1/eval_stage1_embedding_mined.jsonl}"
CACHE_DIR="${CACHE_DIR:-Full_Rerun_3A_3B/reranker_4b_pipeline/cache/stage1_embedding_mined_reranker_4b}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-64}"

"${SWIFT_BIN}" export \
  --model "${BASE_MODEL}" \
  --task_type generative_reranker \
  --dataset "${TRAIN_DATA}" \
  --val_dataset "${VAL_DATA}" \
  --dataset_num_proc "${DATASET_NUM_PROC}" \
  --split_dataset_ratio 0 \
  --to_cached_dataset true \
  --output_dir "${CACHE_DIR}" \
  --exist_ok true
