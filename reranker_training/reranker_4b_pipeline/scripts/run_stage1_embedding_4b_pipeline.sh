#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

SCRIPT_DIR="Full_Rerun_3A_3B/reranker_4b_pipeline/scripts"

echo "[4b_stage1] step 1/2: build 4B Swift cache from Stage1 embedding-mined data"
bash "${SCRIPT_DIR}/build_stage1_embedding_cache_4b.sh"

echo "[4b_stage1] step 2/2: train 4B Stage1 reranker"
bash "${SCRIPT_DIR}/train_stage1_embedding_4b.sh"

echo "[4b_stage1] done"
