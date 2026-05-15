# Stage3-A Round Loop

This is the Stage3-A offline round-level hard-negative mining loop. The default
configuration now runs the full train/eval splits for 5 rounds:

1. create train/eval splits,
2. evaluate the initial Stage2 reranker,
3. mine negatives,
4. build Swift cache,
5. train one short LoRA round,
6. select the round best checkpoint,
7. evaluate it externally,
8. repeat for all configured rounds.

For later rounds, the previous round best LoRA checkpoint is loaded as an
adapter:

```bash
--adapters "$previous_best"
```

This initializes the next round from the previous LoRA weights while keeping the
trainer step state fresh for the newly mined round data.

## Launch

Default full run:

```bash
bash Full_Rerun_3A_3B/training/stage3/tiny_loop/run_stage3a_3round_tiny_loop_background.sh
```

Default data sizing is `TRAIN_SIZE=0 EVAL_SIZE=0`, which means use the full
source train/eval split. Default `TRAIN_MAX_STEPS=0` means train by
`TRAIN_EPOCHS` instead of a fixed step cap.

When using the clean Stage2 LoRA checkpoint over the Stage1 base:

```bash
STAGE2_BASE_MODEL=${STAGE1_RERANKER_PATH} \
STAGE2_INIT_CKPT=/path/to/clean_stage2_best_checkpoint \
bash Full_Rerun_3A_3B/training/stage3/tiny_loop/run_stage3a_3round_tiny_loop_background.sh
```

Useful overrides:

```bash
TRAIN_SIZE=100 EVAL_SIZE=30 ROUNDS=3 TRAIN_MAX_STEPS=10 TOP_K_EMBEDDING=60 \
bash Full_Rerun_3A_3B/training/stage3/tiny_loop/run_stage3a_3round_tiny_loop_background.sh
```

Shard mining across one vLLM process per GPU:

```bash
GPU_LIST=0,1,2,3 \
bash Full_Rerun_3A_3B/training/stage3/tiny_loop/run_stage3a_3round_tiny_loop_background.sh
```

Training uses Swift DDP across `GPU_LIST`; mining uses one independent shard
process per GPU in the same list and merges their jsonl/report outputs before
cache building.

`MINING_POLICY_SCHEDULE` defaults to `0,1,2,2,2`; rounds beyond the schedule use
the last policy id.

The top-level log prints compact summaries after initial eval, each mining
round, training, and external eval. Detailed shard logs are written under the
run's `logs/` directory.

Each round writes:

```text
roundX_best_checkpoint.txt
roundX_best_checkpoint.json
```

The JSON records `best_model_checkpoint`, `best_metric`,
`best_global_step`, `global_step`, and the source `trainer_state_path`.

Reports are written under:

```text
Full_Rerun_3A_3B/training/stage3/tiny_loop/runs/stage3a_full_5round/reports/
```

The main diagnostic file is:

```text
summary.json
```
