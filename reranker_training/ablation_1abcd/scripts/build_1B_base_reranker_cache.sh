#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

SWIFT_BIN="${SWIFT_BIN:-swift}"
BASE_MODEL="${BASE_MODEL:-${QWEN3_RERANKER_0P6B_PATH}}"
TRAIN_DATA="${TRAIN_DATA:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/data/mined/1B_base_reranker_negatives/train_1B_base_reranker_mined.jsonl}"
VAL_DATA="${VAL_DATA:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/data/mined/1B_base_reranker_negatives/eval_1B_base_reranker_mined.jsonl}"
CACHE_DIR="${CACHE_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/cache/1B_base_reranker_mined_0p6b_base}"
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
