# Stage3-B Full Loop

Stage3-B is a Stage3 branch that starts from the Stage2 reranker and runs true
online hard-negative mining with the HF/PEFT trainer prototype in
`Stage3/train_stage3_online_hf.py`.

This launcher defaults to the full 3B run. You can still override the same
environment variables for a tiny smoke test.

## Launch

```bash
bash Full_Rerun_3A_3B/training/stage3/3B/tiny_loop/run_stage3b_tiny_loop_background.sh
```

Default full settings:

```text
RUN_NAME=stage3b_full_5epoch
BASE_MODEL=${STAGE2_RERANKER_PATH}
TRAIN_JSONL=Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl
DEV_JSONL=Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl
MAX_TRAIN_SAMPLES=0
MAX_EVAL_SAMPLES=0
TRAIN_EPOCHS=5
CUDA_VISIBLE_DEVICES=0,1,2,3
NPROC_PER_NODE=4
GLOBAL_QUERY_UPDATE_SIZE=16
LR=2e-6
MIN_LR_RATIO=0.1
WEIGHT_DECAY=0.0
MAX_GRAD_NORM=1.0
LORA_RANK=16
LORA_ALPHA=32
LORA_DROPOUT=0.05
NUM_NEGATIVES_PER_QUERY=6
ROUND_ID=1
EVAL_STEPS=50
EARLY_STOPPING_PATIENCE=5
EARLY_STOPPING_METRIC=NDCG
EVAL_SHARDS=4
```

`GLOBAL_QUERY_UPDATE_SIZE` is the effective query batch per optimizer update.
With the default `query_batch_size=1` and 4 GPUs, `16` means each rank
accumulates 4 query steps before one synchronized optimizer update.

External eval is sharded by query across `EVAL_SHARDS` GPUs. Each shard writes
`external_eval_shard*.json`, and the merged report is written to
`external_eval.json`.

Training also supports internal DDP eval every `EVAL_STEPS` optimizer updates.
Rank 0 tracks `EARLY_STOPPING_METRIC`; if it does not improve for
`EARLY_STOPPING_PATIENCE` evals, it broadcasts an early-stop signal to all ranks.
The best internal-eval adapter is saved as `best-checkpoint-<step>`.

The top-level log is written to:

```text
Full_Rerun_3A_3B/logs/stage3b_full_5epoch.log
```

Run artifacts are written under:

```text
Full_Rerun_3A_3B/training/stage3/3B/tiny_loop/runs/stage3b_full_5epoch/
```
