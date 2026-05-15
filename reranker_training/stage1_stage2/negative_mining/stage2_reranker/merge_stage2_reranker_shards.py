#!/usr/bin/env python3
import argparse
import json
import os
import statistics
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence


NEGATIVE_POLICY = "stage2_reranker_rank_buckets_hard_1_50_medium_51_150_easy_151_300_ratio_5_3_2_no_easy_anchor_filter"


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def percentile(values: Sequence[int], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def bucket_last_pos(pos: int) -> str:
    if pos <= 10:
        return "01-10"
    if pos <= 30:
        return "11-30"
    if pos <= 100:
        return "31-100"
    if pos <= 300:
        return "101-300"
    return "301+"


def summarize(per_query: Sequence[Dict], shard_reports: Sequence[Dict]) -> Dict:
    last_positions = [s["last_pos"] for s in per_query if s.get("last_pos") is not None]
    neg_counts = [s["num_selected_negatives"] for s in per_query]
    bucket_selected = Counter()
    bucket_available = Counter()
    for row in per_query:
        bucket_selected.update(row.get("bucket_selected", {}))
        bucket_available.update(row.get("bucket_available", {}))

    shard_configs = [report.get("config", {}) for report in shard_reports]
    return {
        "config": {
            "merged_from_shards": len(shard_reports),
            "shard_configs": shard_configs,
        },
        "negative_policy": NEGATIVE_POLICY,
        "num_queries": len(per_query),
        "num_written_queries": len(per_query),
        "num_skipped_queries": 0,
        "num_embedding_recall_hit": sum(1 for s in per_query if not s["embedding_recall_miss"]),
        "num_embedding_recall_miss": sum(1 for s in per_query if s["embedding_recall_miss"]),
        "num_reranker_rank_miss": sum(1 for s in per_query if s["reranker_rank_miss"]),
        "num_easy_anchor": sum(1 for s in per_query if s.get("is_easy_anchor")),
        "last_pos": {
            "count": len(last_positions),
            "min": min(last_positions) if last_positions else None,
            "max": max(last_positions) if last_positions else None,
            "mean": statistics.mean(last_positions) if last_positions else None,
            "median": statistics.median(last_positions) if last_positions else None,
            "p25": percentile(last_positions, 0.25),
            "p75": percentile(last_positions, 0.75),
            "p90": percentile(last_positions, 0.90),
            "histogram": dict(Counter(bucket_last_pos(x) for x in last_positions)),
        },
        "negatives": {
            "total": sum(neg_counts),
            "min_per_query": min(neg_counts) if neg_counts else None,
            "max_per_query": max(neg_counts) if neg_counts else None,
            "mean_per_query": statistics.mean(neg_counts) if neg_counts else None,
            "bucket_selected": dict(bucket_selected),
            "bucket_available": dict(bucket_available),
        },
        "per_query": list(per_query),
    }


def original_index(row: Dict) -> int:
    return int(row.get("stage2_mining", {}).get("original_index", 0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Stage2 reranker mining shards.")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--shard-jsonls", nargs="+", required=True)
    parser.add_argument("--shard-reports", nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in args.shard_jsonls:
        rows.extend(read_jsonl(path))
    rows.sort(key=original_index)

    reports = [read_json(path) for path in args.shard_reports]
    per_query = []
    for report in reports:
        per_query.extend(report.get("per_query", []))
    per_query.sort(key=lambda row: int(row.get("original_index", row.get("index", 0))))

    write_jsonl(args.output_jsonl, rows)
    write_json(args.output_report, summarize(per_query, reports))
    print(f"merged {len(rows)} rows -> {args.output_jsonl}", flush=True)
    print(f"merged report -> {args.output_report}", flush=True)


if __name__ == "__main__":
    main()
