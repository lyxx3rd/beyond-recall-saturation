# Environment and Compute Notes

This file records the software environment observed from the `swift` conda
environment and wall-clock runtimes recoverable from existing experiment logs.
The reported GPU class is NVIDIA RTX 3090.

## Software

Observed from:

```bash
conda run -n swift python -c "..."
```

| Component | Version |
| --- | --- |
| Python | 3.11.14 |
| CUDA used by PyTorch | 12.8 |
| PyTorch | 2.9.1 |
| transformers | 4.57.3 |
| vLLM | Not installed in `swift` env; vLLM runs used a separate serving env if applicable. |
| ms-swift | 4.1.2 |
| swift | 2.37.1 |
| peft | 0.18.0 |
| datasets | 3.6.0 |
| numpy | 1.26.4 |
| pandas | 2.3.3 |
| scipy | 1.16.3 |
| scikit-learn | 1.8.0 |
| matplotlib | 3.10.8 |
| jupyter | Not installed in `swift` env |

Probe notes:

- platform: `Linux-6.8.0-101-generic-x86_64-with-glibc2.35`;
- CUDA was not available from the shell during the probe
  (`torch.cuda.is_available() == False`; NVML initialization failed). Use the
  actual training/evaluation logs for runtime and GPU-count notes.

Release environment files:

- `requirements.txt` for pip-style dependency inspection;
- `environment.yml` for conda-style environment creation.

## Hardware

Known settings from experiment scripts/report:

- GPU model: NVIDIA RTX 3090;
- observed GPU inventory: NVIDIA GeForce RTX 3090, 24,576 MiB memory;
- NVIDIA driver: 595.45.04;
- system CUDA version reported by `nvidia-smi`: 13.2;
- standard evaluation uses GPU reranker scoring with `score_batch_size=128`;
- 0.6B standard evaluation and ablation use 4-GPU shard/merge workflows where
  available;
- 4B training uses `NPROC_PER_NODE=4` on 4 RTX 3090 GPUs;
- 4B training uses `per_device_train_batch_size=1`,
  `gradient_accumulation_steps=16`;
- common `gpu_memory_utilization=0.8`;
- standard reranker max model length is `1536`;
- embedding tradeoff uses max model length `8192`.

Observed from the release machine:

- CPU: 2 x Intel Xeon Gold 6226R, 64 logical CPUs total;
- RAM: 251 GiB total;
- GPU: NVIDIA GeForce RTX 3090, 24,576 MiB memory;
- NVIDIA driver: 595.45.04;
- system CUDA version reported by `nvidia-smi`: 13.2.

Per-run GPU memory and power telemetry are not included in this release.

## Recovered Runtime Notes

Runtimes below are approximate wall-clock times from Swift logs, JSON reports,
or tqdm final progress lines. They are not energy measurements.

| Experiment component | Source log/report | Hardware/process note | Runtime |
| --- | --- | --- | ---: |
| Stage1 embedding-negative mining, train split | `reports/stage1_embedding_mining_report.json` | retrieval service + mining script | 605.1 s / 10.1 min |
| Stage1 embedding-negative mining, eval split | `reports/stage1_embedding_mining_report.json` | retrieval service + mining script | 31.9 s / 0.5 min |
| Stage1 0.6B reranker training | `logs/stage1_embedding_train.log` | Swift DDP, 4 RTX 3090 GPUs | 5089.0 s / 1 h 24 m 49 s |
| Stage2 0.6B reranker training | `logs/stage2_reranker_train.log` | Swift DDP, 4 RTX 3090 GPUs | 5539.3 s / 1 h 32 m 19 s |
| 1B self-mined ablation pipeline training | `ablation_1abcd_0p6b/logs/1B_base_reranker_pipeline.log` | Swift DDP, 4 RTX 3090 GPUs | 5443.6 s / 1 h 30 m 44 s |
| 1D-v2 online-dynamic ablation full loop | `ablation_1abcd_0p6b/logs/1D_v2_online_dynamic_schedule_0_1_2_2_2_0p6b.log` | mining/eval shards + training loop | 29897.5 s / 8 h 18 m 17 s |
| 4B Stage1 training | `reranker_4b_pipeline/logs/stage1_embedding_4b.log` | Swift DDP, 4 RTX 3090 GPUs | 15830.2 s / 4 h 23 m 50 s |
| 4B Stage2 training | `reranker_4b_pipeline/logs/stage2_reranker_4b_pipeline.log` | Swift DDP, 4 RTX 3090 GPUs | 14046.5 s / 3 h 54 m 7 s |
| Embedding tradeoff, reported embedding/search steps | `embedding_tradeoff/reports/test_summary.json` | four model/dataset runs | 812.6 s / 13.5 min summed report timings |
| Online A/B retrieval and reranking | `online_ab_test/logs/online_ab_retrieval.log` | 410 queries, base and Stage2 reranking | approx. 7 m 50 s from progress log |
| Online A/B judge | `online_ab_test/logs/qwen_flash_judge_full.log` | 410 query pairs | approx. 22 m 25 s from progress log |
| 4B standard evaluation per model | `reranker_4b_pipeline/logs/4b_stage_standard_eval.log` | vLLM reranker scoring | approx. 31 m per 4B model from progress log |

Notes:

- Some pipeline logs also report cumulative component times such as
  `total_retrieve_seconds`, `total_mine_seconds`, and `total_train_seconds`.
  These may overlap across shards or rounds, so the table above uses the
  explicit `total_seconds`/`train_runtime` wall-clock fields when available.
- Standard evaluation scripts are often sharded across GPUs for 0.6B runs and
  single-model vLLM runs for 4B runs. Exact end-to-end wall-clock time for every
  historical standard-eval run was not consistently logged.

## Runtime/Energy Reporting

The checklist asks for average runtime or estimated energy cost. If exact energy
is unavailable, report wall-clock runtime plus GPU type/count. Recommended
language:

> We report approximate wall-clock runtime for each major experiment when it is
> recoverable from logs. We do not report measured energy consumption because
> power telemetry was not logged during the runs.
