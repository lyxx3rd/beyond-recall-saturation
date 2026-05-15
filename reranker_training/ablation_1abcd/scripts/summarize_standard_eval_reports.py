#!/usr/bin/env python3
import argparse
import csv
import json
import os
from typing import Dict, List


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def flatten(report_path: str) -> List[Dict]:
    report = read_json(report_path)
    rows = []
    for dataset_name, dataset in sorted(report.get("datasets", {}).items()):
        row = {
            "run_name": report.get("run_name", ""),
            "dataset": dataset_name,
            "num_samples": dataset.get("num_samples", 0),
            "embedding_recall_miss": dataset.get("embedding_recall_miss", 0),
            "embedding_recall_miss_rate": dataset.get("embedding_recall_miss_rate", 0.0),
            "report_path": report_path,
            "reranker_model": report.get("reranker_model", ""),
        }
        for key, value in sorted(dataset.get("metrics", {}).items()):
            row[key] = value
        rows.append(row)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize standard eval JSON reports into one JSON and CSV.")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("reports", nargs="+")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in args.reports:
        rows.extend(flatten(path))
    write_json(args.output_json, rows)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "run_name",
        "dataset",
        "num_samples",
        "MRR",
        "NDCG",
        "Recall@10",
        "Recall@20",
        "Recall@30",
        "embedding_recall_miss",
        "embedding_recall_miss_rate",
        "report_path",
        "reranker_model",
    ]
    fieldnames = [key for key in preferred if key in fieldnames] + [key for key in fieldnames if key not in preferred]
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[summarize_standard_eval_reports] wrote {args.output_json}")
    print(f"[summarize_standard_eval_reports] wrote {args.output_csv}")


if __name__ == "__main__":
    main()
