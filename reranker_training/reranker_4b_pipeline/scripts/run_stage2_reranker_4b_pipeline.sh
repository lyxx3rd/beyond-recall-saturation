#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

SCRIPT_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/scripts"

echo "[4B_stage2_pipeline] step 1/4: merge 4B Stage1 LoRA"
bash "${SCRIPT_DIR}/merge_stage1_4b.sh"

echo "[4B_stage2_pipeline] step 2/4: mine Stage1-4B-reranker negatives"
bash "${SCRIPT_DIR}/run_mine_stage2_reranker_negatives_4b_sharded.sh" "$@"

echo "[4B_stage2_pipeline] step 3/4: build cached dataset"
bash "${SCRIPT_DIR}/build_stage2_reranker_cache_4b.sh"

echo "[4B_stage2_pipeline] step 4/4: train 4B Stage2 reranker"
bash "${SCRIPT_DIR}/train_stage2_reranker_4b.sh"

echo "[4B_stage2_pipeline] done"

