#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
SEED="${SEED:-42}"

"${PYTHON_BIN}" Full_Rerun_3A_3B/negative_mining/stage1_embedding/mine_stage1_embedding_negatives.py \
  --train-input Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl \
  --eval-input Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl \
  --train-output Full_Rerun_3A_3B/data/mined/stage1/train_stage1_embedding_mined.jsonl \
  --eval-output Full_Rerun_3A_3B/data/mined/stage1/eval_stage1_embedding_mined.jsonl \
  --report-json Full_Rerun_3A_3B/reports/stage1_embedding_mining_report.json \
  --rag-url "${RAG_URL}" \
  --top-k-embedding "${TOP_K_EMBEDDING}" \
  --seed "${SEED}"
