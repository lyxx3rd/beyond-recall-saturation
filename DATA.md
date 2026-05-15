# Data Documentation

## Dataset Classes

This project uses the following data classes.

| Class | Release status | Notes |
| --- | --- | --- |
| STARD | Public | Public Chinese statute-retrieval benchmark: `https://github.com/oneal2000/STARD`. |
| CSAID | Public | Public Chinese legal retrieval benchmark: `https://github.com/lyxx3rd/CSAID`. |
| Internal training data | Restricted | Raw training examples and mined training/evaluation examples are not released. The package releases cleaning scripts, schema notes, and aggregate split/mining statistics only. |
| Internal EVAL benchmark | Restricted | Industrial held-out benchmark. Raw EVAL queries, labels, and per-query retrieval results are not released; release aggregate metrics only. |
| Real-user A/B queries | Restricted | Raw user queries, top-5 evidence lists, A/B pairs, and per-query judge rationales are not released by default. Release aggregate preference statistics and analysis code only. |

## Training Split Statistics

The positive-only training/evaluation split is recorded in:

- `data/split_statistics/positive_only_split_report.json`

Current split summary:

| Item | Value |
| --- | ---: |
| Total positive examples | 10,455 |
| Train ratio | 0.95 |
| Train examples | 9,932 |
| Eval examples | 523 |
| Split seed | 42 |
| Sources | `CSAID_CCC`, `CSAID_part4`, `STARD_lecoqa` |

The 523-example internal validation split is used only for training-time
checkpoint selection and early stopping. It is not treated as the primary final
test set in the paper.

Source distribution:

| Source | Total | Train | Eval |
| --- | ---: | ---: | ---: |
| CSAID_CCC | 1,256 | 1,195 | 61 |
| CSAID_part4 | 7,965 | 7,558 | 407 |
| STARD_lecoqa | 1,234 | 1,179 | 55 |

Paper-facing aggregation:

- Internal legal data = `CSAID_CCC + CSAID_part4` = 9,221 samples.
- STARD training data = 1,234 samples.
- Average positives per query reported in the paper = 1.90.

## Public Evaluation Splits

The standard evaluation uses:

- STARD test split: 309 queries.
- CSAID test split: 118 queries.
- EVAL split: project-defined held-out industrial evaluation split. This split
  is restricted; release aggregate metrics only. The paper should state this
  boundary explicitly when reporting EVAL in the main tables.

The test-reference files in the internal workspace are:

- `Full_Rerun_3A_3B/data/test_refs/STARD_test.json`
- `Full_Rerun_3A_3B/data/test_refs/CSAID_test.json`

Internal EVAL files and internal user-query files are not part of this release.
For STARD and CSAID, users should obtain the datasets from their canonical
public repositories and follow the upstream licenses.

## Preprocessing and Exclusion Rules

The package includes preprocessing scripts under `data/preprocessing/`.

Known preprocessing choices to document in the paper/package:

- data split is performed before downstream mining/training;
- train/eval split uses seed `42`;
- exact query overlaps between the training pool and held-out benchmark queries
  are removed before negative mining;
- the study does not claim document-level, case-level, or temporal isolation;
- query text is truncated to `max_query_chars=384` in standard evaluation;
- document text is truncated to `max_doc_chars=1280` for reranker evaluation;
- CSAID documents are truncated to `4096` characters in the embedding tradeoff
  corpus construction;
- duplicates are removed by stable document key during evaluation;
- online A/B user queries are deduplicated and filtered with `len(query) >= 4`.

## Online A/B Data Boundary

The online A/B test uses 410 cleaned real-user queries. Because these queries and
their retrieved evidence lists may contain private or sensitive information, this
public package releases:

- aggregate judgment summary;
- sign-test and Wilson-confidence-interval code;
- randomized A/B assignment protocol;
- judge prompt and scoring criteria;

This public package does not release:

- raw exported user-query CSV;
- full cleaned query JSONL;
- per-query top-5 evidence lists;
- per-query judge reasons.

If a future per-query A/B artifact is approved for release, use a reduced schema
such as
`query_id`, `winner`, `confidence`, `stage2_side`, and `base_side`. Replace the
query text with stable redacted identifiers such as `REDACTED_QUERY_001`, and
remove free-text judge rationales because they may restate private query
content.
