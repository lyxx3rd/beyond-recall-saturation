import argparse
import json
import os
import random
from typing import Dict, Iterable, List, Optional


def load_jsonl(path: str, limit: Optional[int] = None) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def write_jsonl(path: str, rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def trim_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return text
    return text[:max_chars]


def prepare_row(row: Dict, max_query_chars: int, max_positives: int) -> Dict:
    row = dict(row)
    messages = []
    for msg in row.get("messages", []):
        msg = dict(msg)
        if msg.get("role") == "user":
            msg["content"] = trim_text(msg.get("content", ""), max_query_chars)
        messages.append(msg)
    row["messages"] = messages

    positives = list(row.get("positive_messages", []))
    if max_positives > 0:
        positives = positives[:max_positives]
    row["positive_messages"] = positives
    row["negative_messages"] = []
    return row


def make_subset(rows: List[Dict], size: int, seed: int, shuffle: bool) -> List[Dict]:
    rows = list(rows)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(rows)
    if size > 0:
        rows = rows[:size]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create tiny Stage3-A loop train/eval splits.")
    parser.add_argument("--train-in", default="Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl")
    parser.add_argument("--eval-in", default="Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl")
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--eval-out", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--train-size", type=int, default=300)
    parser.add_argument("--eval-size", type=int, default=80)
    parser.add_argument("--max-query-chars", type=int, default=384)
    parser.add_argument("--max-positives", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shuffle = not args.no_shuffle
    train_rows = make_subset(load_jsonl(args.train_in), args.train_size, args.seed, shuffle)
    eval_rows = make_subset(load_jsonl(args.eval_in), args.eval_size, args.seed + 1, shuffle)
    train_rows = [prepare_row(row, args.max_query_chars, args.max_positives) for row in train_rows]
    eval_rows = [prepare_row(row, args.max_query_chars, args.max_positives) for row in eval_rows]

    write_jsonl(args.train_out, train_rows)
    write_jsonl(args.eval_out, eval_rows)
    report = {
        "train_in": args.train_in,
        "eval_in": args.eval_in,
        "train_out": args.train_out,
        "eval_out": args.eval_out,
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "max_query_chars": args.max_query_chars,
        "max_positives": args.max_positives,
        "seed": args.seed,
        "shuffle": shuffle,
    }
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
