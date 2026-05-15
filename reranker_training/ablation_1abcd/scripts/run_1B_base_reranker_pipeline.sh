#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

SCRIPT_DIR="Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts"

echo "[1B_pipeline] step 1/3: mine base-reranker negatives"
bash "${SCRIPT_DIR}/run_mine_1B_base_reranker_negatives_sharded.sh" "$@"

echo "[1B_pipeline] step 2/3: build cached dataset"
bash "${SCRIPT_DIR}/build_1B_base_reranker_cache.sh"

echo "[1B_pipeline] step 3/3: train 0.6B reranker"
bash "${SCRIPT_DIR}/train_1B_base_reranker_negatives.sh"

echo "[1B_pipeline] done"
