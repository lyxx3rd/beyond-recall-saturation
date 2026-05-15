import argparse
import json
import os
import random
import shutil
from pathlib import Path
from typing import Dict, List


DEFAULT_INPUT = "Full_Rerun_3A_3B/data/stage2_positive_only.jsonl"
DEFAULT_TRAIN_OUTPUT = "Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl"
DEFAULT_EVAL_OUTPUT = "Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl"
DEFAULT_REPORT = "Full_Rerun_3A_3B/reports/positive_only_split_report.json"
DEFAULT_TEST_REF_DIR = "Full_Rerun_3A_3B/data/test_refs"
DEFAULT_CSAID_TEST = "${RESTRICTED_CSAID_TEST_REF}"
DEFAULT_STARD_TEST = "${STARD_TEST_REF}"


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def source_name(row: Dict) -> str:
    return row.get("metadata", {}).get("source_name", "unknown")


def count_sources(rows: List[Dict]) -> Dict[str, int]:
    counts = {}
    for row in rows:
        src = source_name(row)
        counts[src] = counts.get(src, 0) + 1
    return dict(sorted(counts.items()))


def copy_test_refs(csaid_test_file: str, stard_test_file: str, output_dir: str) -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    csaid_out = os.path.join(output_dir, "CSAID_test.json")
    stard_out = os.path.join(output_dir, "STARD_test.json")
    shutil.copy2(csaid_test_file, csaid_out)
    shutil.copy2(stard_test_file, stard_out)
    return {
        "CSAID": csaid_out,
        "STARD": stard_out,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split positive-only data into train/eval and copy test refs.")
    parser.add_argument("--input-jsonl", default=DEFAULT_INPUT)
    parser.add_argument("--train-output", default=DEFAULT_TRAIN_OUTPUT)
    parser.add_argument("--eval-output", default=DEFAULT_EVAL_OUTPUT)
    parser.add_argument("--report-json", default=DEFAULT_REPORT)
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csaid-test-file", default=DEFAULT_CSAID_TEST)
    parser.add_argument("--stard-test-file", default=DEFAULT_STARD_TEST)
    parser.add_argument("--test-ref-dir", default=DEFAULT_TEST_REF_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must be between 0 and 1")

    rows = load_jsonl(args.input_jsonl)
    indices = list(range(len(rows)))
    rng = random.Random(args.seed)
    rng.shuffle(indices)

    train_size = int(round(len(rows) * args.train_ratio))
    train_indices = set(indices[:train_size])
    train_rows = [row for idx, row in enumerate(rows) if idx in train_indices]
    eval_rows = [row for idx, row in enumerate(rows) if idx not in train_indices]

    test_refs = copy_test_refs(args.csaid_test_file, args.stard_test_file, args.test_ref_dir)
    write_jsonl(args.train_output, train_rows)
    write_jsonl(args.eval_output, eval_rows)

    report = {
        "input_jsonl": args.input_jsonl,
        "train_output": args.train_output,
        "eval_output": args.eval_output,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "num_total": len(rows),
        "num_train": len(train_rows),
        "num_eval": len(eval_rows),
        "source_counts_total": count_sources(rows),
        "source_counts_train": count_sources(train_rows),
        "source_counts_eval": count_sources(eval_rows),
        "test_refs": test_refs,
    }
    write_json(args.report_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
