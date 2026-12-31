# Beyond Recall Saturation: Reproducibility Package

This repository contains the public reproducibility materials for the paper
*Beyond Recall Saturation*. The package is curated for reviewer and community
inspection: it includes code, public dataset links, aggregate result artifacts,
table-generation scripts, environment notes, and a clear boundary for restricted
industrial assets.

## What Is Public

- Training, hard-negative mining, model-merge, and evaluation scripts.
- Public benchmark links for STARD and CSAID.
- Aggregate standard-evaluation reports used to regenerate paper Tables II-IV.
- Aggregate online A/B preference statistics for selected columns of Table V.
- Embedding recall tradeoff reports and figures.
- Randomized A/B assignment protocol.
- Environment, runtime, and reproducibility checklist documentation.

## What Is Not Public

A/B evaluation code, statistical methods and the judge prompt are restricted.

The following assets are intentionally not released:

- raw internal training examples;
- raw internal EVAL benchmark queries, labels, and per-query retrieval outputs;
- raw real-user A/B queries, evidence lists, randomized A/B pairs, and
  per-query judge rationales;
- fine-tuned LoRA adapters and merged fine-tuned checkpoints;
- local retrieval service endpoints, model caches, training caches, and logs.

These assets are restricted because they may contain proprietary industrial
data, private user inputs, or commercial model assets. For these components, the
repository provides methodology, scripts, schemas, aggregate statistics, and
paper-facing results rather than raw artifacts.

## Recreate Paper Tables

From the repository root:

```bash
python evaluation/paper_tables.py
```

This regenerates the Tables II-IV and the public columns of Table V from released aggregate JSON
files. Full from-scratch replication of private-data results requires
restricted data, retrieval services, and fine-tuned checkpoints that are not
part of this public release.

## Setup for Public Reruns

The package is not intended to run end-to-end immediately after cloning. Public
users should download the required public base models themselves, prepare
equivalent data where restricted data is referenced, and set local paths through
environment variables or `config.example.json`.

Public base model references:

| Variable | Public model |
| --- | --- |
| `QWEN3_RERANKER_0P6B_PATH` | `https://huggingface.co/Qwen/Qwen3-Reranker-0.6B` |
| `QWEN3_RERANKER_4B_PATH` | `https://huggingface.co/Qwen/Qwen3-Reranker-4B` |
| `QWEN3_EMBEDDING_0P6B_PATH` | `https://huggingface.co/Qwen/Qwen3-Embedding-0.6B` |
| `QWEN3_EMBEDDING_4B_PATH` | `https://huggingface.co/Qwen/Qwen3-Embedding-4B` |

Example:

```bash
export QWEN3_RERANKER_0P6B_PATH=/path/to/Qwen3-Reranker-0.6B
export QWEN3_RERANKER_4B_PATH=/path/to/Qwen3-Reranker-4B
export QWEN3_EMBEDDING_0P6B_PATH=/path/to/Qwen3-Embedding-0.6B
export QWEN3_EMBEDDING_4B_PATH=/path/to/Qwen3-Embedding-4B
export RAG_URL=http://your-local-retrieval-service
```

Fine-tuned checkpoints from the paper are not included. Scripts that reference
`STAGE*_RERANKER_PATH` variables require either internally approved checkpoints
or externally trained replacements.

## Public Datasets

- STARD: https://github.com/oneal2000/STARD
- CSAID: https://github.com/lyxx3rd/CSAID

See `DATA.md` and `data/public_dataset_links.md` for dataset notes and release
boundaries.

## Repository Map

| Path | Contents |
| --- | --- |
| `DATA.md` | Dataset sources, split statistics, preprocessing notes, and release boundary. |
| `SUBMISSION_CHECKLIST.md` | Submission-facing reproducibility boundary and checklist summary. |
| `REPRODUCIBILITY.md` | Detailed checklist-style answers. |
| `METHODS_APPENDIX.md` | Algorithm, metric, A/B testing, and complexity notes. |
| `ENVIRONMENT.md` | Software versions, RTX 3090 hardware notes, and recovered runtimes. |
| `MODEL_ASSETS.md` | Public base-model links and checkpoint release boundary. |
| `PAPER_NAMING_MAP.md` | Mapping from historical experiment names to paper-facing names. |
| `RUN_COMMANDS.md` | Commands and output artifacts for each reported result. |
| `RESULTS_OVERVIEW.md` | Quick map from headline results to artifacts. |
| `evaluation/` | Standard evaluation code, aggregate reports, paper aliases, and table script. |
| `embedding_tradeoff/` | Embedding recall analysis scripts, reports, and figures. |
| `reranker_training/` | Training, negative mining, ablation, Stage3, and 4B pipeline scripts. |
| `online_ab_test/` | Aggregate A/B results and assignment protocol. |
| `data/` | Public dataset links, preprocessing scripts, and aggregate split statistics. |

## Reproducibility Boundary

This package supports two levels of reproducibility:

1. **Table/statistic regeneration:** paper-facing tables can be regenerated from
   released aggregate artifacts.
2. **Method inspection and partial rerun:** scripts and settings are available
   for users who provide equivalent data, retrieval services, and checkpoints.

It does not support full external retraining or re-evaluation of restricted
industrial-data results from scratch.

## Safety Check Before Publishing

Before pushing to GitHub, keep the package free of:

- API keys, credentials, or private service URLs;
- raw query text, evidence text, or per-query judge outputs;
- model checkpoints, LoRA adapters, training caches, and logs;
- local absolute paths.

The current package uses placeholders such as `RESTRICTED_*`,
`RESTRICTED_DATA_PATH`, and `LOCAL_RAG_SERVICE` where private assets would be
needed.
