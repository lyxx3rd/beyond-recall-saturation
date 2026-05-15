# Online A/B Release Policy

The online A/B evaluation uses real user queries and top-5 retrieved evidence
lists. These may contain sensitive or proprietary information, so the default
public release should be aggregate-only.

## Public by Default

- `aggregate_results/judge_qwen36_flash_full_summary.json`
- `aggregate_results/summary.json`
- `scripts/summarize_online_ab_judgments.py`
- judge prompt and judging criteria from `scripts/judge_online_ab_qwen_flash.py`
- randomization rule and seed (`20260507`)
- description of `embedding top100 -> reranker top5`
- 20-sample human prompt-calibration and review process, described at a high
  level

The default public package releases aggregate results only. It does not release
raw user queries or per-query evidence lists.

## Human Calibration and Review

The A/B judge prompt was refined through a small 20-sample manual calibration
pass before the full 410-query run, matching the paper description. Human
involvement consisted of reviewing representative A/B examples, adjusting the
prompt wording and output schema, spot-checking judge behavior, and checking
that the judge followed the intended relevance, legal specificity, coverage, and
noise-reduction criteria. This process is methodological context rather than a
separate releasable dataset or code artifact.

The public package therefore releases the final prompt, final judge script,
randomization protocol, and aggregate statistics. It does not release the
calibration examples, raw queries, evidence text, or free-form per-query judge
reasons by default.

## Restricted by Default

- raw exported user-query CSV;
- cleaned query JSONL;
- embedding retrieval results;
- reranked top-5 evidence lists;
- randomized per-query A/B file;
- full per-query judge outputs and explanations.

If a per-query file is later required, release only a sanitized table with
redacted query identifiers and compact labels, for example:

```json
{
  "query_id": "REDACTED_QUERY_001",
  "stage2_side": "A",
  "base_side": "B",
  "winner": "A",
  "confidence": 4
}
```

Do not include query text, retrieved evidence text, or free-form judge reasons
unless a separate privacy review approves them.

## Current Aggregate Result

From `judge_qwen36_flash_full_summary.json`:

| Statistic | Value |
| --- | ---: |
| Total queries | 410 |
| Stage2 wins | 239 |
| Base wins | 91 |
| Ties | 80 |
| Non-tie count | 330 |
| Stage2 win rate excluding ties | 0.7242 |
| Tie rate | 0.1951 |
| Two-sided exact sign-test p-value | 3.111e-15 |
| Wilson 95% CI | [0.6737, 0.7697] |
| Stage2 assigned to A/B | 197 / 213 |
