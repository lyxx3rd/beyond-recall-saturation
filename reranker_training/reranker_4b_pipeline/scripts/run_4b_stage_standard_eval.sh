#!/usr/bin/env bash
set -euo pipefail

cd "${REPO_ROOT:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export CUDA_VISIBLE_DEVICES

MODEL_SPECS="${MODEL_SPECS:-Qwen_Reranker_4B_Stage1_Embedding:${STAGE1_4B_RERANKER_PATH},Qwen_Reranker_4B_Stage2_Reranker_Mined:${STAGE2_4B_RERANKER_PATH}}"
OUTPUT_DIR="${OUTPUT_DIR:-Full_Rerun_3A_3B/reranker_4b_pipeline/reports/standard_eval}"
RAG_URL="${RAG_URL:?Set RAG_URL to your retrieval service URL}"
DATASETS="${DATASETS:-STARD,CSAID,EVAL}"
TOP_K_EMBEDDING="${TOP_K_EMBEDDING:-300}"
TOP_K_RERANK="${TOP_K_RERANK:-30}"
METRIC_KS="${METRIC_KS:-10,20,30}"
MAX_QUERY_CHARS="${MAX_QUERY_CHARS:-384}"
MAX_DOC_CHARS="${MAX_DOC_CHARS:-1280}"
SCORE_BATCH_SIZE="${SCORE_BATCH_SIZE:-128}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1536}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

IFS=',' read -r -a SPECS <<< "${MODEL_SPECS}"

mkdir -p "${OUTPUT_DIR}"

echo "[4B_stage_standard_eval] python       : ${PYTHON_BIN}"
echo "[4B_stage_standard_eval] cuda         : ${CUDA_VISIBLE_DEVICES}"
echo "[4B_stage_standard_eval] rag_url      : ${RAG_URL}"
echo "[4B_stage_standard_eval] datasets     : ${DATASETS}"
echo "[4B_stage_standard_eval] model_specs  : ${MODEL_SPECS}"
echo "[4B_stage_standard_eval] output_dir   : ${OUTPUT_DIR}"
echo "[4B_stage_standard_eval] skip_existing: ${SKIP_EXISTING}"

for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"
  path="${spec#*:}"
  if [[ -z "${name}" || -z "${path}" || "${name}" == "${path}" ]]; then
    echo "[4B_stage_standard_eval] invalid MODEL_SPECS item: ${spec}" >&2
    exit 1
  fi

  output_json="${OUTPUT_DIR}/${name}_standard_eval.json"
  if [[ "${SKIP_EXISTING}" == "1" && -s "${output_json}" ]]; then
    echo "[4B_stage_standard_eval] skipping ${name}: existing report ${output_json}"
    continue
  fi

  echo "[4B_stage_standard_eval] evaluating ${name}: ${path}"
  "${PYTHON_BIN}" Full_Rerun_3A_3B/evaluation/evaluate_reranker_standard.py \
    --run-name "${name}" \
    --reranker-model "${path}" \
    --output-dir "${OUTPUT_DIR}" \
    --rag-url "${RAG_URL}" \
    --datasets "${DATASETS}" \
    --top-k-embedding "${TOP_K_EMBEDDING}" \
    --top-k-rerank "${TOP_K_RERANK}" \
    --metric-ks "${METRIC_KS}" \
    --max-query-chars "${MAX_QUERY_CHARS}" \
    --max-doc-chars "${MAX_DOC_CHARS}" \
    --score-batch-size "${SCORE_BATCH_SIZE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    "$@"
done

