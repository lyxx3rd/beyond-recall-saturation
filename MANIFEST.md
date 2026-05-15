# Package Manifest

This manifest summarizes what is included in the public reproducibility package.

## Top-Level Documentation

- `README.md`: GitHub-facing package overview and release policy.
- `DATA.md`: dataset release boundary, split statistics, and preprocessing.
- `PAPER_NAMING_MAP.md`: mapping between paper-facing and historical names.
- `RUN_COMMANDS.md`: result-to-command mapping.
- `RESULTS_OVERVIEW.md`: headline values and artifact pointers.
- `ENVIRONMENT.md`: software, hardware, and recovered runtime notes.
- `METHODS_APPENDIX.md`: algorithm, metrics, A/B testing, and complexity notes.
- `REPRODUCIBILITY.md`: checklist-style reproducibility answers.
- `SUBMISSION_CHECKLIST.md`: submission-facing checklist summary and public/restricted boundary.
- `RELEASE_TODO.md`: final review checklist before public upload.
- `PATH_SANITIZATION_NOTES.md`: notes for replacing local experiment paths.
- `MODEL_ASSETS.md`: public base-model links and checkpoint release boundary.
- `requirements.txt` / `environment.yml`: observed software dependencies.
- `LICENSE`: conservative release terms for the package materials.
- `config.example.json`: sanitized model/service path template.
- `evaluation/paper_tables.py`: paper-facing table generator for Tables II-V.
- `online_ab_test/judge_prompt.md`: prompt used by the online A/B judge.

## Included Materials

- `embedding_tradeoff/`: scripts, summary reports, CSVs, and figures for the
  embedding recall analysis. Large embedding caches are intentionally excluded.
- `reranker_training/stage1_stage2/`: Stage1/Stage2 training, negative mining,
  and merge scripts.
- `reranker_training/ablation_1abcd/`: ablation configs, scripts, README, and
  merged standard-evaluation reports. Per-query/mining reports and shard
  reports are intentionally excluded.
- `reranker_training/stage3_ab/`: historical Stage3A/Stage3B exploratory
  training scripts and README files. Paper-facing names are
  `Stage3 (epoch-dynamic)` and `Stage3 (online dynamic)`.
- `reranker_training/reranker_4b_pipeline/`: 4B pipeline scripts, README, and
  standard-evaluation reports. Per-query/mining reports are intentionally
  excluded.
- `evaluation/`: standard reranker evaluation code, standard-evaluation reports,
  paper-named report aliases, and paper table script.
- `online_ab_test/`: retrieval/judge/statistical-analysis scripts plus aggregate
  result JSONs and judge prompt. Raw real-user query and per-query judgment artifacts are
  intentionally excluded.
- `data/preprocessing/`: data split/build scripts.
- `data/split_statistics/`: split and aggregate mining summary reports without
  raw query text.

## Intentionally Excluded

- raw internal training data;
- raw internal EVAL benchmark data;
- raw exported real-user query CSV;
- cleaned real-user query JSONL;
- per-query online A/B retrieval, reranking, and judge JSONL outputs;
- per-query hard-negative mining reports;
- standard-evaluation shard reports;
- fine-tuned model checkpoints, merged checkpoints, LoRA adapter weights, and caches;
- logs, PID files, `__pycache__`, and `.pyc` files;
- large embedding caches and Arrow training caches.
