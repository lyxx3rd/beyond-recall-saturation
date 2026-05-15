# Model Assets

This package does not vendor model weights. Public users should download public
base models from the upstream model pages and set local paths through
environment variables or `config.example.json`.

## Public Base Models

| Variable | Model | Upstream page |
| --- | --- | --- |
| `QWEN3_RERANKER_0P6B_PATH` | `Qwen/Qwen3-Reranker-0.6B` | `https://huggingface.co/Qwen/Qwen3-Reranker-0.6B` |
| `QWEN3_RERANKER_4B_PATH` | `Qwen/Qwen3-Reranker-4B` | `https://huggingface.co/Qwen/Qwen3-Reranker-4B` |
| `QWEN3_EMBEDDING_0P6B_PATH` | `Qwen/Qwen3-Embedding-0.6B` | `https://huggingface.co/Qwen/Qwen3-Embedding-0.6B` |
| `QWEN3_EMBEDDING_4B_PATH` | `Qwen/Qwen3-Embedding-4B` | `https://huggingface.co/Qwen/Qwen3-Embedding-4B` |

Users are responsible for complying with the upstream licenses and terms for
these models.

## Restricted Fine-Tuned Models

The paper's fine-tuned LoRA adapters and merged fine-tuned checkpoints are not
released. They are internal/commercial assets derived from restricted training
data. Scripts that reference the following variables require either internally
approved checkpoints or externally trained replacements:

- `STAGE1_RERANKER_PATH`
- `STAGE2_RERANKER_PATH`
- `STAGE3A_RERANKER_PATH`
- `STAGE3B_RERANKER_PATH`
- `STAGE1_4B_RERANKER_PATH`
- `STAGE2_4B_RERANKER_PATH`

The released aggregate reports are sufficient to regenerate the paper-facing
tables with:

```bash
python evaluation/paper_tables.py
```

Full from-scratch replication of private-data results requires equivalent data,
retrieval infrastructure, and locally available trained checkpoints.
