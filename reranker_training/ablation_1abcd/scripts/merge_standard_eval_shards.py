#!/usr/bin/env python3
import argparse
import json
import os
from typing import Dict, List


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def merge_dataset(rows: List[Dict]) -> Dict:
    total = sum(int(row.get("num_samples", 0)) for row in rows)
    total_miss = sum(int(row.get("embedding_recall_miss", 0)) for row in rows)
    metric_keys = sorted({key for row in rows for key in row.get("metrics", {}).keys()})
    metrics = {}
    for key in metric_keys:
        weighted = 0.0
        for row in rows:
            n = int(row.get("num_samples", 0))
            weighted += float(row.get("metrics", {}).get(key, 0.0)) * n
        metrics[key] = float(weighted / total) if total else 0.0
    return {
        "num_samples": total,
        "embedding_recall_miss": total_miss,
        "embedding_recall_miss_rate": float(total_miss / total) if total else 0.0,
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge data-parallel standard eval shard JSONs.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("shard_jsons", nargs="+")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shards = [read_json(path) for path in args.shard_jsons]
    if not shards:
        raise ValueError("no shard jsons supplied")
    first = shards[0]
    dataset_names = sorted({name for shard in shards for name in shard.get("datasets", {}).keys()})
    merged = {
        "run_name": first.get("run_name"),
        "reranker_model": first.get("reranker_model"),
        "enable_lora": first.get("enable_lora", False),
        "lora_path": first.get("lora_path", ""),
        "settings": dict(first.get("settings", {})),
        "datasets": {},
        "shards": args.shard_jsons,
    }
    merged["settings"]["shard_id"] = None
    merged["settings"]["num_shards"] = len(shards)
    for dataset_name in dataset_names:
        rows = [shard["datasets"][dataset_name] for shard in shards if dataset_name in shard.get("datasets", {})]
        merged["datasets"][dataset_name] = merge_dataset(rows)
    write_json(args.output_json, merged)
    print(f"[merge_standard_eval_shards] wrote {args.output_json}")


if __name__ == "__main__":
    main()
