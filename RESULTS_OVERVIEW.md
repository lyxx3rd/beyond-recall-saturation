# Results Overview

This file records headline values already staged in the package. The paper
tables should remain the authoritative source; this page is a quick reviewer
map to the underlying artifacts.

## Embedding Tradeoff

Source:

- `embedding_tradeoff/reports/test_summary.json`
- `embedding_tradeoff/reports/test_summary.csv`

Headline Recall@300:

| Model | Dataset | Queries | Corpus size | Recall@300 |
| --- | --- | ---: | ---: | ---: |
| Qwen3-Embedding-0.6B | STARD | 309 | 55,348 | 0.9189 |
| Qwen3-Embedding-0.6B | CSAID | 118 | 79,055 | 0.8603 |
| Qwen3-Embedding-4B | STARD | 309 | 55,348 | 0.9534 |
| Qwen3-Embedding-4B | CSAID | 118 | 79,055 | 0.9507 |

## Standard Evaluation

Sources:

- `evaluation/reports/standard_eval/`
- `reranker_training/ablation_1abcd/reports/standard_eval/`
- `reranker_training/reranker_4b_pipeline/reports/standard_eval/`
- `evaluation/paper_tables.py`

`evaluation/paper_tables.py` generates:

1. 0.6B Base Reranker and independent negative-mining strategies
   (`Embedding-mined`, `Self-Mined`, `Epoch-dynamic`, `Online-dynamic`);
2. sequential 0.6B stage progression (`Stage1`, `Stage2`,
   `Stage3 (epoch-dynamic)`, `Stage3 (online dynamic)`);
3. native 4B standard-evaluation table;
4. 0.6B Stage2 vs 4B Base vs 4B Stage2 table;
5. online A/B LLM preference table.

See `PAPER_NAMING_MAP.md` for the mapping from historical experiment names to
paper-facing names.

## Online A/B Preference Evaluation

Source:

- `online_ab_test/aggregate_results/judge_qwen36_flash_full_summary.json`

Aggregate result:

| Statistic | Value |
| --- | ---: |
| Total queries | 410 |
| Stage2 wins | 239 |
| Base wins | 91 |
| Ties | 80 |
| Non-tie count | 330 |
| Stage2 win rate excluding ties | 0.7242 |
| Wilson 95% CI | [0.6737, 0.7697] |
| Two-sided exact sign-test p-value | 3.111e-15 |
