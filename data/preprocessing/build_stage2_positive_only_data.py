import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Set

from tqdm import tqdm


DEFAULT_INPUT_FILES = [
    "${RESTRICTED_TRAINING_DATA_PART4}",
    "${RESTRICTED_TRAINING_DATA_CCC}",
    "${REPO_ROOT}/data/lecoqa_train_strict.jsonl",
]
DEFAULT_CSAID_TEST = "${RESTRICTED_CSAID_TEST_REF}"
DEFAULT_STARD_TEST = "${STARD_TEST_REF}"
DEFAULT_OUTPUT = "Full_Rerun_3A_3B/data/stage2_positive_only.jsonl"
DEFAULT_REPORT = "Full_Rerun_3A_3B/reports/stage2_positive_only_report.json"


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_test_queries(csaid_test_file: str, stard_test_file: str) -> Dict[str, Set[str]]:
    csaid_data = load_json(csaid_test_file)
    stard_data = load_json(stard_test_file)

    csaid_queries = set()
    if isinstance(csaid_data, dict):
        csaid_queries.update(str(key) for key in csaid_data.keys() if str(key))

    stard_queries = set()
    if isinstance(stard_data, list):
        for item in stard_data:
            if isinstance(item, dict):
                query = item.get("问题")
                if query:
                    stard_queries.add(str(query))

    return {
        "CSAID": csaid_queries,
        "STARD": stard_queries,
        "ALL": csaid_queries | stard_queries,
    }


def source_name(path: str) -> str:
    name = Path(path).name
    if "lecoqa" in path.lower():
        return "STARD_lecoqa"
    if "CCC" in name:
        return "CSAID_CCC"
    if "part4" in name:
        return "CSAID_part4"
    return Path(path).stem


def safe_messages(data: Dict) -> List[Dict]:
    messages = data.get("messages", [])
    if not isinstance(messages, list):
        return []
    return messages


def extract_query(data: Dict) -> str:
    messages = safe_messages(data)
    if len(messages) < 2:
        return ""
    item = messages[1]
    if not isinstance(item, dict):
        return ""
    return str(item.get("content", ""))


def normalize_positive_messages(data: Dict) -> List[List[Dict]]:
    positives = data.get("positive_messages", [])
    if not isinstance(positives, list):
        return []

    normalized = []
    for item in positives:
        if not isinstance(item, list) or not item:
            continue
        msg = item[0]
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        if not content:
            continue
        normalized.append([{"role": msg.get("role", "assistant"), "content": str(content)}])
    return normalized


def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build clean Stage2 positive-only data from the original Stage2 source files."
    )
    parser.add_argument("--input-files", nargs="+", default=DEFAULT_INPUT_FILES)
    parser.add_argument("--csaid-test-file", default=DEFAULT_CSAID_TEST)
    parser.add_argument("--stard-test-file", default=DEFAULT_STARD_TEST)
    parser.add_argument("--output-jsonl", default=DEFAULT_OUTPUT)
    parser.add_argument("--report-json", default=DEFAULT_REPORT)
    parser.add_argument("--dedupe-query", action="store_true", help="Keep only the first row for duplicate queries.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_queries = load_test_queries(args.csaid_test_file, args.stard_test_file)
    all_test_queries = test_queries["ALL"]

    os.makedirs(os.path.dirname(args.output_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(args.report_json), exist_ok=True)

    stats = {
        "input_files": args.input_files,
        "output_jsonl": args.output_jsonl,
        "csaid_test_file": args.csaid_test_file,
        "stard_test_file": args.stard_test_file,
        "num_csaid_test_queries": len(test_queries["CSAID"]),
        "num_stard_test_queries": len(test_queries["STARD"]),
        "num_all_test_queries": len(all_test_queries),
        "dedupe_query": bool(args.dedupe_query),
        "total_read": 0,
        "total_written": 0,
        "skipped_empty_query": 0,
        "skipped_test_leakage": 0,
        "skipped_empty_positive": 0,
        "skipped_duplicate_query": 0,
        "source_stats": {},
        "positive_count_histogram": Counter(),
        "duplicate_query_histogram": Counter(),
        "test_leakage_sample_status": "REDACTED_NOT_RELEASED",
    }

    seen_queries = set()
    query_counter = Counter()
    with open(args.output_jsonl, "w", encoding="utf-8") as f_out:
        for input_file in args.input_files:
            src = source_name(input_file)
            src_stats = Counter()
            if not os.path.exists(input_file):
                src_stats["missing_file"] += 1
                stats["source_stats"][src] = dict(src_stats)
                continue

            for data in tqdm(iter_jsonl(input_file), desc=f"build {src}"):
                stats["total_read"] += 1
                src_stats["read"] += 1
                query = extract_query(data)
                query_counter[query] += 1

                if not query:
                    stats["skipped_empty_query"] += 1
                    src_stats["skipped_empty_query"] += 1
                    continue
                if query in all_test_queries:
                    stats["skipped_test_leakage"] += 1
                    src_stats["skipped_test_leakage"] += 1
                    continue
                if args.dedupe_query and query in seen_queries:
                    stats["skipped_duplicate_query"] += 1
                    src_stats["skipped_duplicate_query"] += 1
                    continue

                positives = normalize_positive_messages(data)
                if not positives:
                    stats["skipped_empty_positive"] += 1
                    src_stats["skipped_empty_positive"] += 1
                    continue

                clean_row = {
                    "messages": safe_messages(data),
                    "positive_messages": positives,
                    "negative_messages": [],
                    "metadata": {
                        "source_file": input_file,
                        "source_name": src,
                        "negative_policy": "empty_for_clean_rerun",
                    },
                }
                f_out.write(json.dumps(clean_row, ensure_ascii=False) + "\n")
                seen_queries.add(query)
                stats["total_written"] += 1
                src_stats["written"] += 1
                stats["positive_count_histogram"][str(len(positives))] += 1

            stats["source_stats"][src] = dict(src_stats)

    stats["duplicate_query_histogram"] = dict(Counter(query_counter.values()))
    stats["num_unique_queries_read"] = len(query_counter)
    stats["num_duplicate_queries_read"] = sum(1 for _, count in query_counter.items() if count > 1)
    stats["positive_count_histogram"] = dict(stats["positive_count_histogram"])
    write_json(args.report_json, stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
