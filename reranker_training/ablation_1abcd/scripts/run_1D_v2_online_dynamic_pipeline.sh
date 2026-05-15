#!/usr/bin/env bash
set -euo pipefail

export RUN_NAME="${RUN_NAME:-1D_v2_online_dynamic_schedule_0_1_2_2_2_0p6b}"
export RUN_DIR="${RUN_DIR:-Full_Rerun_3A_3B/ablation_1abcd_0p6b/runs/${RUN_NAME}}"

# v2: soften online drift by scheduling the negative-mining policy and
# stabilizing updates with a larger effective query batch.
export ROUND_ID="${ROUND_ID:-0}"
export ROUND_SCHEDULE="${ROUND_SCHEDULE:-0,1,2,2,2}"
export GLOBAL_QUERY_UPDATE_SIZE="${GLOBAL_QUERY_UPDATE_SIZE:-16}"
export LR="${LR:-2e-6}"
export TRAIN_EPOCHS="${TRAIN_EPOCHS:-5}"
export EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-3}"
export EVAL_STEPS="${EVAL_STEPS:-50}"

bash Full_Rerun_3A_3B/ablation_1abcd_0p6b/scripts/run_1D_online_dynamic_pipeline.sh
