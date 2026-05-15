# 4B Reranker Pipeline

This folder contains the 4B scale-up of the selected two-stage reranker
pipeline:

1. Stage1: train Qwen3-Reranker-4B with embedding-mined negatives.
2. Stage2: mine negatives with the trained 4B Stage1 reranker, then continue
   training.

Stage1 reuses the existing embedding-mined JSONL data:

- `Full_Rerun_3A_3B/data/mined/stage1/train_stage1_embedding_mined.jsonl`
- `Full_Rerun_3A_3B/data/mined/stage1/eval_stage1_embedding_mined.jsonl`

The cached dataset is rebuilt for the 4B base model rather than reusing the
0.6B cache.
