# Methods and Metrics Appendix

## Task Setting

Given a legal query `q` and a statute/document corpus `D`, the system retrieves a
ranked evidence list. The pipeline has two stages:

1. an embedding model retrieves a candidate set `C_K(q)` from `D`;
2. a generative reranker scores each `(q, d)` pair for `d in C_K(q)` and returns
   the final top-ranked documents.

Standard evaluation uses `K=300` embedding candidates and reranks to top 30.
The online A/B evaluation uses `K=100` and reranks to top 5.

## Stage1: Embedding-Negative Reranker Training

```text
for each training query q:
    retrieve embedding top-K candidates C_K(q)
    keep gold positive documents P(q)
    sample hard negatives from C_K(q) \ P(q)
    create reranker training pairs/triples from positives and negatives
train reranker with LoRA on the mined data
```

## Stage2: Reranker-Mined Hard Negative Training

```text
start from Stage1 reranker
for each training query q:
    retrieve embedding top-K candidates C_K(q)
    score candidates with the Stage1 reranker
    mine high-scoring non-positive candidates as hard negatives
    create updated reranker training data
continue LoRA training to obtain Stage2
```

## Stage3 Variants

The paper-facing names are:

- `Stage3 (epoch-dynamic)`: historical `Stage3A`, which performs
  offline/epoch-level hard-negative refresh.
- `Stage3 (online dynamic)`: historical `Stage3B`, which performs online
  step-level hard-negative refresh during training.

These are ablation/exploratory variants used to test whether additional dynamic
mining reliably improves the two-stage pipeline.

## Metrics

Let `R_q` be the ranked list for query `q` and `G_q` be the set of relevant
documents.

- `Recall@k`: fraction of gold relevant documents recovered in the top `k`.
- `MRR`: reciprocal rank of the first relevant document, averaged over queries.
- `NDCG`: discounted cumulative gain normalized by the ideal ranking, with
  binary relevance.
- `embedding_recall_miss`: number of queries for which no relevant document is
  found in the embedding candidate set.

The standard metric columns are:

```text
Dataset | Model | MRR | NDCG | R@10 | R@20 | R@30
```

## Online A/B Preference Test

For each cleaned real-user query, the system creates a randomized anonymous
pair:

- System A: either 4B Base or 4B Stage2;
- System B: the other system.

The judge sees the query and two top-5 evidence lists, then outputs `A`, `B`, or
`Tie`. The analysis maps the anonymous side back to the true model and reports:

- Stage2 wins;
- Base wins;
- ties;
- win rate excluding ties;
- two-sided exact sign-test p-value under `P(Stage2 win | non-tie)=0.5`;
- Wilson 95% confidence interval for the non-tie Stage2 win rate.

## Complexity

For `Q` queries, corpus size `N`, embedding candidate size `K`, and reranker
model scoring cost `C_r`, reranking cost is approximately:

```text
O(Q * K * C_r)
```

The standard evaluation uses `K=300`; the online A/B setting uses `K=100`.
Embedding retrieval cost depends on the index/search implementation and corpus
embedding cache. The embedding tradeoff reports corpus build, query embedding,
and search timing in `embedding_tradeoff/reports/test_summary.json`.
