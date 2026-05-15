# 0.6B Mining Strategy Ablation: 1A/1B/1C/1D

This folder contains the 0.6B reranker ablation experiments under the
`Full_Rerun_3A_3B` protocol. It should stay as a thin experiment wrapper:
reuse the shared data splits, mining scripts, training scripts, and standard
evaluation code from the parent experiment whenever possible.

## Shared Protocol

- Base reranker family: Qwen3-Reranker-0.6B.
- Embedding candidate generator: Qwen3-Embedding-4B.
- Train split: `Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl`.
- Eval split: `Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl`.
- Standard test references:
  - `Full_Rerun_3A_3B/data/test_refs/STARD_test.json`
  - `Full_Rerun_3A_3B/data/test_refs/CSAID_test.json`
- Fixed retrieval protocol:
  - `top_k_embedding=300`
  - `top_k_rerank=10` for final top10 metrics
  - `max_query_chars=384`
  - `max_doc_chars=1280`
  - `max_model_len=1536`

## Experiment Arms

| ID | Name | Purpose |
| --- | --- | --- |
| 1A | Embedding negatives | Train 0.6B reranker using embedding-ranked mined negatives. |
| 1B | Base reranker negatives | Train 0.6B reranker using negatives mined by the base reranker. |
| 1C | Epoch dynamic negatives | Round/epoch-level offline hard-negative mining. |
| 1D | Online dynamic negatives | True online dynamic hard-negative mining during training. |

## Directory Layout

- `configs/`: per-arm settings and path manifests.
- `scripts/`: thin launch wrappers and result summarization scripts.
- `data/mined/`: arm-specific mined negative datasets.
- `cache/`: training caches built from mined data.
- `output/`: model checkpoints and adapter outputs.
- `reports/`: evaluation reports and summary tables.
- `logs/`: launch logs and background process ids.

## Reuse Policy

Do not fork large shared scripts into this folder unless an arm needs behavior
that cannot be expressed through arguments or environment variables. Prefer
calling the existing implementations in:

- `Full_Rerun_3A_3B/negative_mining/`
- `Full_Rerun_3A_3B/training/`
- `Full_Rerun_3A_3B/evaluation/`
