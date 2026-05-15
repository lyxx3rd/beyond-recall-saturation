import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import requests
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Given a legal status search query, retrieve relevant passages that answer the query."


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def extract_query(row: Dict) -> str:
    return row["messages"][1]["content"]


def flatten_messages(items: Sequence[Sequence[Dict]]) -> List[str]:
    docs = []
    for item in items:
        if item and isinstance(item[0], dict):
            content = item[0].get("content", "")
            if content:
                docs.append(content)
    return docs


def detect_dataset(row: Dict) -> str:
    source = row.get("metadata", {}).get("source_name", "")
    if source == "STARD_lecoqa":
        return "STARD"
    return "CSAID"


def doc_key(dataset: str, text: str) -> str:
    if dataset == "STARD":
        return text.split(":", 1)[0].strip() if ":" in text else text.strip()
    return text


def retrieve_embedding(
    session: requests.Session,
    rag_url: str,
    query: str,
    dataset: str,
    top_k: int,
    instruction: str,
) -> List[str]:
    payload = {
        "query": query,
        "top_k_embedding": top_k,
        "dataset_name": dataset,
        "instruct": instruction,
    }
    resp = session.post(f"{rag_url.rstrip('/')}/retrieve_embedding", json=payload, timeout=300)
    resp.raise_for_status()
    return resp.json().get("results", [])


def target_negative_count(num_pos: int) -> int:
    return min(max(2 * num_pos + 2, 6), 12)


def bucket_quota(n: int) -> Dict[str, int]:
    hard = max(1, int(round(n * 0.5)))
    medium = max(1, int(round(n * 0.3)))
    easy = max(0, n - hard - medium)
    return {"hard": hard, "medium": medium, "easy": easy}


def bucket_name(rank: int) -> str:
    if 1 <= rank <= 50:
        return "hard"
    if 51 <= rank <= 150:
        return "medium"
    return "easy"


def sample_from_buckets(
    ranked_candidates: Sequence[Tuple[int, str]],
    target_n: int,
    rng: random.Random,
) -> Tuple[List[str], Counter]:
    buckets = {"hard": [], "medium": [], "easy": []}
    for rank, doc in ranked_candidates:
        buckets[bucket_name(rank)].append(doc)

    selected = []
    selected_keys = set()
    selected_bucket_counts = Counter()
    quota = bucket_quota(target_n)

    for name in ("hard", "medium", "easy"):
        pool = list(buckets[name])
        rng.shuffle(pool)
        for doc in pool:
            if len([x for x in selected if x[1] == name]) >= quota[name]:
                break
            if doc in selected_keys:
                continue
            selected.append((doc, name))
            selected_keys.add(doc)
            selected_bucket_counts[name] += 1

    if len(selected) < target_n:
        remaining = [(rank, doc) for rank, doc in ranked_candidates if doc not in selected_keys]
        rng.shuffle(remaining)
        for rank, doc in remaining:
            if len(selected) >= target_n:
                break
            name = bucket_name(rank)
            selected.append((doc, name))
            selected_keys.add(doc)
            selected_bucket_counts[name] += 1

    return [doc for doc, _ in selected[:target_n]], selected_bucket_counts


def mine_rows(
    input_jsonl: str,
    output_jsonl: str,
    rag_url: str,
    top_k_embedding: int,
    instruction: str,
    seed: int,
    split_name: str,
) -> Dict:
    rows = load_jsonl(input_jsonl)
    rng = random.Random(seed)
    session = requests.Session()

    mined_rows = []
    stats = {
        "split": split_name,
        "input_jsonl": input_jsonl,
        "output_jsonl": output_jsonl,
        "rag_url": rag_url,
        "top_k_embedding": top_k_embedding,
        "instruction": instruction,
        "seed": seed,
        "num_rows": len(rows),
        "num_written": 0,
        "num_no_negatives": 0,
        "num_insufficient_negatives": 0,
        "embedding_recall_miss": 0,
        "total_positive": 0,
        "total_negative": 0,
        "bucket_counts": Counter(),
        "dataset_counts": Counter(),
        "dataset_bucket_counts": defaultdict(Counter),
        "dataset_recall_miss": Counter(),
        "elapsed_seconds": 0.0,
    }

    start_time = time.perf_counter()
    for row in tqdm(rows, desc=f"mine stage1 {split_name}"):
        query = extract_query(row)
        dataset = detect_dataset(row)
        pos_docs = flatten_messages(row.get("positive_messages", []))
        pos_keys = {doc_key(dataset, doc) for doc in pos_docs}
        target_n = target_negative_count(len(pos_docs))

        retrieved = retrieve_embedding(
            session=session,
            rag_url=rag_url,
            query=query,
            dataset=dataset,
            top_k=top_k_embedding,
            instruction=instruction,
        )
        ranked_filtered = []
        candidate_keys = set()
        seen_candidate_keys = set()
        for rank, doc in enumerate(retrieved, start=1):
            key = doc_key(dataset, doc)
            candidate_keys.add(key)
            if key in pos_keys or key in seen_candidate_keys:
                continue
            seen_candidate_keys.add(key)
            ranked_filtered.append((rank, doc))

        if not (pos_keys & candidate_keys):
            stats["embedding_recall_miss"] += 1
            stats["dataset_recall_miss"][dataset] += 1

        negatives, bucket_counts = sample_from_buckets(ranked_filtered, target_n, rng)
        if not negatives:
            stats["num_no_negatives"] += 1
        if len(negatives) < target_n:
            stats["num_insufficient_negatives"] += 1

        out_row = dict(row)
        out_row["negative_messages"] = [[{"role": "assistant", "content": doc}] for doc in negatives]
        metadata = dict(out_row.get("metadata", {}))
        metadata["stage1_embedding_mining"] = {
            "dataset": dataset,
            "top_k_embedding": top_k_embedding,
            "num_retrieved": len(retrieved),
            "num_filtered_candidates": len(ranked_filtered),
            "num_positive": len(pos_docs),
            "target_negative": target_n,
            "num_negative": len(negatives),
            "bucket_counts": dict(bucket_counts),
        }
        out_row["metadata"] = metadata
        mined_rows.append(out_row)

        stats["num_written"] += 1
        stats["total_positive"] += len(pos_docs)
        stats["total_negative"] += len(negatives)
        stats["bucket_counts"].update(bucket_counts)
        stats["dataset_counts"][dataset] += 1
        stats["dataset_bucket_counts"][dataset].update(bucket_counts)

    stats["elapsed_seconds"] = time.perf_counter() - start_time
    write_jsonl(output_jsonl, mined_rows)
    session.close()

    stats["avg_positive_per_row"] = stats["total_positive"] / max(1, stats["num_written"])
    stats["avg_negative_per_row"] = stats["total_negative"] / max(1, stats["num_written"])
    stats["bucket_counts"] = dict(stats["bucket_counts"])
    stats["dataset_counts"] = dict(stats["dataset_counts"])
    stats["dataset_bucket_counts"] = {key: dict(value) for key, value in stats["dataset_bucket_counts"].items()}
    stats["dataset_recall_miss"] = dict(stats["dataset_recall_miss"])
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage1 embedding-based negative mining.")
    parser.add_argument("--train-input", default="Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl")
    parser.add_argument("--eval-input", default="Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl")
    parser.add_argument("--train-output", default="Full_Rerun_3A_3B/data/mined/stage1/train_stage1_embedding_mined.jsonl")
    parser.add_argument("--eval-output", default="Full_Rerun_3A_3B/data/mined/stage1/eval_stage1_embedding_mined.jsonl")
    parser.add_argument("--report-json", default="Full_Rerun_3A_3B/reports/stage1_embedding_mining_report.json")
    parser.add_argument("--rag-url", default=os.environ.get("RAG_URL", "LOCAL_RAG_SERVICE"))
    parser.add_argument("--top-k-embedding", type=int, default=300)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_stats = mine_rows(
        input_jsonl=args.train_input,
        output_jsonl=args.train_output,
        rag_url=args.rag_url,
        top_k_embedding=args.top_k_embedding,
        instruction=args.instruction,
        seed=args.seed,
        split_name="train",
    )
    eval_stats = None
    if not args.skip_eval:
        eval_stats = mine_rows(
            input_jsonl=args.eval_input,
            output_jsonl=args.eval_output,
            rag_url=args.rag_url,
            top_k_embedding=args.top_k_embedding,
            instruction=args.instruction,
            seed=args.seed + 1,
            split_name="eval",
        )

    report = {
        "stage": "stage1_embedding",
        "negative_policy": "embedding_rank_buckets_hard_1_50_medium_51_150_easy_151_300_ratio_5_3_2",
        "train": train_stats,
        "eval": eval_stats,
    }
    write_json(args.report_json, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
