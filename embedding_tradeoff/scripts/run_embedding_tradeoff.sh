#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

MAX_K="${MAX_K:-300}"
EVAL_K_VALUES="${EVAL_K_VALUES:-1,3,5,10,20,30,50,100,150,200,250,300}"
PLOT_K_VALUES="${PLOT_K_VALUES:-all}"
MODELS="${MODELS:-Qwen3-Embedding-0.6B,Qwen3-Embedding-4B}"
DATASETS="${DATASETS:-STARD,CSAID}"
SPLIT="${SPLIT:-test}"
CORPUS_BATCH_SIZE="${CORPUS_BATCH_SIZE:-0}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-0}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
MAX_CSAID_DOC_CHARS="${MAX_CSAID_DOC_CHARS:-4096}"

LOG_DIR="Full_Rerun_3A_3B/embedding_tradeoff/logs"
mkdir -p "${LOG_DIR}"

echo "[embedding_tradeoff] python=${PYTHON_BIN}"
echo "[embedding_tradeoff] cuda=${CUDA_VISIBLE_DEVICES}"
echo "[embedding_tradeoff] models=${MODELS}"
echo "[embedding_tradeoff] datasets=${DATASETS}"
echo "[embedding_tradeoff] split=${SPLIT}"
echo "[embedding_tradeoff] max_k=${MAX_K}"
echo "[embedding_tradeoff] csaid_doc_chars=${MAX_CSAID_DOC_CHARS}"
echo "[embedding_tradeoff] max_model_len=${MAX_MODEL_LEN}"
echo "[embedding_tradeoff] corpus_batch_size=${CORPUS_BATCH_SIZE} (<=0 means all-at-once)"
echo "[embedding_tradeoff] query_batch_size=${QUERY_BATCH_SIZE} (<=0 means all-at-once)"

"${PYTHON_BIN}" Full_Rerun_3A_3B/embedding_tradeoff/evaluate_embedding_tradeoff.py \
  --project-root . \
  --experiment-dir Full_Rerun_3A_3B \
  --config-json Full_Rerun_3A_3B/config.json \
  --root-config-yaml config.yaml \
  --models "${MODELS}" \
  --datasets "${DATASETS}" \
  --split "${SPLIT}" \
  --max-k "${MAX_K}" \
  --k-values "${EVAL_K_VALUES}" \
  --corpus-batch-size "${CORPUS_BATCH_SIZE}" \
  --query-batch-size "${QUERY_BATCH_SIZE}" \
  --max-csaid-doc-chars "${MAX_CSAID_DOC_CHARS}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"

"${PYTHON_BIN}" Full_Rerun_3A_3B/embedding_tradeoff/plot_embedding_tradeoff.py \
  --experiment-dir Full_Rerun_3A_3B \
  --split "${SPLIT}" \
  --datasets "${DATASETS}" \
  --k-values "${PLOT_K_VALUES}"

echo "[embedding_tradeoff] done"
