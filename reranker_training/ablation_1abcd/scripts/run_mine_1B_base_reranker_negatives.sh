#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export CUDA_VISIBLE_DEVICES

RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
RERANKER_MODEL="${RERANKER_MODEL:-${QWEN3_RERANKER_0P6B_PATH}}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TARGET_NEGATIVES="${TARGET_NEGATIVES:-12}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-256}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
SEED="${SEED:-42}"
EVAL_SEED="${EVAL_SEED:-43}"

echo "[1B_mining] python       : ${PYTHON_BIN}"
echo "[1B_mining] cuda         : ${CUDA_VISIBLE_DEVICES}"
echo "[1B_mining] rag_url      : ${RAG_URL}"
echo "[1B_mining] reranker     : ${RERANKER_MODEL}"
echo "[1B_mining] top_k_embed  : ${TOP_K_EMBEDDING}"
echo "[1B_mining] policy       : base reranker rank buckets 1-50/51-150/151+ ratio 5/3/2, no filtering"

"${PYTHON_BIN}" Full_Rerun_3A_3B/negative_mining/stage2_reranker/mine_stage2_reranker_negatives.py \
  --input-jsonl Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl \
  --output-jsonl Full_Rerun_3A_3B/ablation_1abcd_0p6b/data/mined/1B_base_reranker_negatives/train_1B_base_reranker_mined.jsonl \
  --report-json Full_Rerun_3A_3B/ablation_1abcd_0p6b/reports/1B_base_reranker_mining_train_report.json \
  --rag-url "${RAG_URL}" \
  --reranker-model "${RERANKER_MODEL}" \
  --top-k-embedding "${TOP_K_EMBEDDING}" \
  --target-negatives "${TARGET_NEGATIVES}" \
  --max-doc-chars "${MAX_DOC_CHARS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --score-batch-size "${SCORE_BATCH_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --seed "${SEED}" \
  "$@"

"${PYTHON_BIN}" Full_Rerun_3A_3B/negative_mining/stage2_reranker/mine_stage2_reranker_negatives.py \
  --input-jsonl Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl \
  --output-jsonl Full_Rerun_3A_3B/ablation_1abcd_0p6b/data/mined/1B_base_reranker_negatives/eval_1B_base_reranker_mined.jsonl \
  --report-json Full_Rerun_3A_3B/ablation_1abcd_0p6b/reports/1B_base_reranker_mining_eval_report.json \
  --rag-url "${RAG_URL}" \
  --reranker-model "${RERANKER_MODEL}" \
  --top-k-embedding "${TOP_K_EMBEDDING}" \
  --target-negatives "${TARGET_NEGATIVES}" \
  --max-doc-chars "${MAX_DOC_CHARS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --score-batch-size "${SCORE_BATCH_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --seed "${EVAL_SEED}" \
  "$@"
