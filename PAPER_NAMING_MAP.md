# Paper Naming Map

The original experiment workspace used engineering names such as `1A`, `1B`,
`Stage3A`, and `Stage3B`. The paper uses reader-facing names such as
`Embedding-mined`, `Self-Mined`, `Epoch-dynamic`, and `Online-dynamic`.

This map is the authoritative shallow mapping for the public package. The
paper-facing tables report the final selected/tuned configurations for each
method family. Original script paths and historical engineering names are kept
where useful for provenance.

## Table II: 0.6B Negative-Mining Ablation

Paper name | Original experiment/report | Notes
--- | --- | ---
Base Reranker | `Qwen3-Reranker-0.6B_standard_eval.json` | Native 0.6B reranker baseline.
Embedding-mined | `1A_embedding_negatives_0p6b_standard_eval.json` | Independent strategy trained with embedding-mined negatives.
Self-Mined | `1B_base_reranker_negatives_0p6b_standard_eval.json` | Independent self-mined strategy; historical name says `base_reranker_negatives`.
Epoch-dynamic | `1C_epoch_dynamic_round1_external_best_0p6b_standard_eval.json` | Final selected/tuned configuration reported in paper Table II.
Online-dynamic | `1D_v2_online_dynamic_schedule_0_1_2_2_2_0p6b_standard_eval.json` | Final selected/tuned configuration reported in paper Table II.

Paper-facing copies are staged under:

```text
evaluation/reports/paper_named/table_ii_negative_mining_ablation/
```

## Table III: Sequential Stage Progression

Paper name | Original experiment/report | Notes
--- | --- | ---
Base Reranker | `Qwen3-Reranker-0.6B_standard_eval.json` | Native 0.6B reranker.
Stage1 | `Qwen_Reranker_Stage1_v1_standard_eval.json` | Sequential embedding-mined stage.
Stage2 | `Qwen_Reranker_Stage2_v1_standard_eval.json` | Sequential self-mined stage selected for scaling.
Stage3 (epoch-dynamic) | `Qwen_Reranker_Stage3A_v1_standard_eval.json` | Historical `Stage3A`.
Stage3 (online dynamic) | `Qwen_Reranker_Stage3B_v1_standard_eval.json` | Historical `Stage3B`.

Paper-facing copies are staged under:

```text
evaluation/reports/paper_named/table_iii_sequential_stage_progression/
```

## Table IV: 4B Scaling

Paper name | Original experiment/report | Notes
--- | --- | ---
0.6B Stage2 | `Qwen_Reranker_Stage2_v1_standard_eval.json` | Selected 0.6B two-stage pipeline.
4B Base | `Qwen3-Reranker-4B_standard_eval.json` | Native 4B reranker.
4B Stage2 | `Qwen_Reranker_4B_Stage2_Reranker_Mined_standard_eval.json` | 4B model trained with the selected two-stage recipe.

Paper-facing copies are staged under:

```text
evaluation/reports/paper_named/table_iv_4b_scaling/
```

## Table V: Online A/B Preference

Paper name | Original output | Notes
--- | --- | ---
4B Stage2 vs 4B Base | `judge_qwen36_flash_full_summary.json` | Aggregate-only public result. Raw user queries and per-query judgments remain restricted by default.

Paper-facing copy:

```text
evaluation/reports/paper_named/table_v_online_ab/4B_Stage2_vs_4B_Base_summary.json
```
