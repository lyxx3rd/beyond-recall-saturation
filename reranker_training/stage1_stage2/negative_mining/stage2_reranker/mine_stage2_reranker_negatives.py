import argparse
import json
import math
import os
import random
import statistics
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Given a legal status search query, retrieve relevant passages that answer the query."
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\"."
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


BUCKET_RATIOS = {"hard": 0.5, "medium": 0.3, "easy": 0.2}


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


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def message_content(messages: Sequence[Dict], role: str) -> str:
    for msg in messages:
        if msg.get("role") == role:
            return msg.get("content", "")
    return ""


def extract_query(row: Dict) -> str:
    return message_content(row.get("messages", []), "user")


def flatten_message_docs(message_groups: Sequence[Sequence[Dict]]) -> List[str]:
    docs = []
    for group in message_groups:
        content = message_content(group, "assistant")
        if content:
            docs.append(content)
    return docs


def doc_key(doc: str, dataset_name: str) -> str:
    if dataset_name == "STARD":
        return doc.split(":", 1)[0].strip()
    return doc.strip()


def truncate_doc(doc: str, max_chars: int) -> str:
    if max_chars <= 0:
        return doc
    return doc[:max_chars]


def detect_dataset_name(row: Dict, pos_docs: Sequence[str]) -> str:
    source_name = row.get("metadata", {}).get("source_name", "")
    if "STARD" in source_name or "lecoqa" in source_name.lower():
        return "STARD"
    if source_name:
        return "CSAID"
    if not pos_docs:
        return "CSAID"
    return "CSAID" if ">, 第" in pos_docs[0] else "STARD"


def retrieve_embedding(
    session: requests.Session,
    rag_url: str,
    query: str,
    dataset_name: str,
    top_k_embedding: int,
    instruction: str,
) -> Tuple[List[str], List[float]]:
    payload = {
        "query": query,
        "top_k_embedding": top_k_embedding,
        "dataset_name": dataset_name,
        "instruct": instruction,
    }
    resp = session.post(f"{rag_url.rstrip('/')}/retrieve_embedding", json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", []), data.get("scores", [])


def format_instruction(instruction: str, query: str, doc: str) -> List[Dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"},
    ]


class VllmYesNoReranker:
    def __init__(
        self,
        model_path: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        tensor_parallel_size: int,
        enable_lora: bool = False,
        lora_path: Optional[str] = None,
        lora_name: str = "stage2_lora",
        max_lora_rank: int = 32,
        generation_token_buffer: int = 1,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        from vllm.inputs.data import TokensPrompt

        self.TokensPrompt = TokensPrompt
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm_kwargs = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "enable_prefix_caching": True,
            "gpu_memory_utilization": gpu_memory_utilization,
        }
        if enable_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_lora_rank"] = max_lora_rank
        self.model = LLM(**llm_kwargs)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.suffix_tokens = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.max_input_len = max(1, max_model_len - len(self.suffix_tokens) - generation_token_buffer)
        self.true_token = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        self.false_token = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        self.sampling_params = SamplingParams(
            temperature=0,
            max_tokens=1,
            logprobs=20,
            allowed_token_ids=[self.true_token, self.false_token],
        )
        self.lora_request = None
        if enable_lora and lora_path:
            from vllm.lora.request import LoRARequest

            self.lora_request = LoRARequest(lora_name, 1, lora_path)

    def _prepare(self, pairs: Sequence[Tuple[str, str]], instruction: str):
        messages = [format_instruction(instruction, query, doc) for query, doc in pairs]
        toks = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        toks = [ids[: self.max_input_len] + self.suffix_tokens for ids in toks]
        return [self.TokensPrompt(prompt_token_ids=ids) for ids in toks]

    def score(self, query: str, docs: Sequence[str], instruction: str, batch_size: int) -> List[float]:
        scores = []
        for start in range(0, len(docs), batch_size):
            batch_docs = docs[start : start + batch_size]
            inputs = self._prepare([(query, doc) for doc in batch_docs], instruction)
            outputs = self.model.generate(
                inputs,
                self.sampling_params,
                use_tqdm=False,
                lora_request=self.lora_request,
            )
            for out in outputs:
                final_logprobs = out.outputs[0].logprobs[-1]
                yes_lp = final_logprobs.get(self.true_token)
                no_lp = final_logprobs.get(self.false_token)
                yes = math.exp(yes_lp.logprob) if yes_lp else 1e-5
                no = math.exp(no_lp.logprob) if no_lp else 1e-5
                scores.append(float(yes / (yes + no)))
        return scores


def ranks_for_positives(ranked_docs: Sequence[str], pos_docs: Sequence[str], dataset_name: str) -> List[int]:
    pos_keys = {doc_key(doc, dataset_name) for doc in pos_docs}
    ranks = []
    for idx, doc in enumerate(ranked_docs, start=1):
        if doc_key(doc, dataset_name) in pos_keys:
            ranks.append(idx)
    return ranks


def bucket_name(rank: int) -> str:
    if 1 <= rank <= 50:
        return "hard"
    if 51 <= rank <= 150:
        return "medium"
    return "easy"


def allocate_bucket_counts(total: int) -> Dict[str, int]:
    raw = {name: total * ratio for name, ratio in BUCKET_RATIOS.items()}
    counts = {name: int(math.floor(value)) for name, value in raw.items()}
    remaining = total - sum(counts.values())
    by_fraction = sorted(raw, key=lambda name: raw[name] - counts[name], reverse=True)
    for name in by_fraction[:remaining]:
        counts[name] += 1
    return counts


def sample_from_pool(items: List[Tuple[int, str, float]], n: int, rng: random.Random) -> List[Tuple[int, str, float]]:
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    pool = list(items)
    rng.shuffle(pool)
    return sorted(pool[:n], key=lambda item: item[0])


def bucket_sample_negatives(
    ranked_items: List[Tuple[int, str, float]],
    pos_docs: Sequence[str],
    dataset_name: str,
    target_negatives: int,
    embedding_recall_miss: bool,
    rng: random.Random,
) -> Tuple[List[Dict], Dict]:
    ranked_docs = [doc for _, doc, _ in ranked_items]
    pos_ranks = ranks_for_positives(ranked_docs, pos_docs, dataset_name)
    pos_keys = {doc_key(doc, dataset_name) for doc in pos_docs}
    buckets = {"hard": [], "medium": [], "easy": []}
    seen_negative_keys = set()

    for rank, doc, score in ranked_items:
        key = doc_key(doc, dataset_name)
        if key in pos_keys or key in seen_negative_keys:
            continue
        seen_negative_keys.add(key)
        buckets[bucket_name(rank)].append((rank, doc, score))

    selected = []
    selected_keys = set()
    target_counts = allocate_bucket_counts(target_negatives)
    for name in ("hard", "medium", "easy"):
        chosen = sample_from_pool(buckets[name], target_counts[name], rng)
        for rank, doc, score in chosen:
            selected.append({"rank": rank, "doc": doc, "score": score, "bucket": name})
            selected_keys.add(doc_key(doc, dataset_name))

    if len(selected) < target_negatives:
        backfill = []
        for name in ("hard", "medium", "easy"):
            backfill.extend(item for item in buckets[name] if doc_key(item[1], dataset_name) not in selected_keys)
        backfill.sort(key=lambda item: item[0])
        for rank, doc, score in backfill:
            if len(selected) >= target_negatives:
                break
            name = bucket_name(rank)
            selected.append({"rank": rank, "doc": doc, "score": score, "bucket": f"{name}_backfill"})
            selected_keys.add(doc_key(doc, dataset_name))

    selected.sort(key=lambda x: x["rank"])
    return selected, {
        "pos_ranks": pos_ranks,
        "last_pos": max(pos_ranks) if pos_ranks else None,
        "embedding_recall_miss": embedding_recall_miss,
        "reranker_rank_miss": not bool(pos_ranks),
        "bucket_available": {name: len(items) for name, items in buckets.items()},
        "bucket_target": target_counts,
        "bucket_selected": Counter(row["bucket"] for row in selected),
    }


def to_negative_messages(selected: Sequence[Dict]) -> List[List[Dict]]:
    return [[{"role": "assistant", "content": item["doc"]}] for item in selected]


def percentile(values: Sequence[int], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def summarize(per_query_stats: Sequence[Dict], args: argparse.Namespace) -> Dict:
    last_positions = [s["last_pos"] for s in per_query_stats if s["last_pos"] is not None]
    neg_counts = [s["num_selected_negatives"] for s in per_query_stats]
    bucket_selected = Counter()
    bucket_available = Counter()
    for s in per_query_stats:
        bucket_selected.update(s["bucket_selected"])
        bucket_available.update(s["bucket_available"])

    return {
        "config": vars(args),
        "negative_policy": "stage2_reranker_rank_buckets_hard_1_50_medium_51_150_easy_151_300_ratio_5_3_2_no_easy_anchor_filter",
        "num_queries": len(per_query_stats),
        "num_written_queries": len(per_query_stats),
        "num_skipped_queries": 0,
        "num_embedding_recall_hit": sum(1 for s in per_query_stats if not s["embedding_recall_miss"]),
        "num_embedding_recall_miss": sum(1 for s in per_query_stats if s["embedding_recall_miss"]),
        "num_reranker_rank_miss": sum(1 for s in per_query_stats if s["reranker_rank_miss"]),
        "num_easy_anchor": sum(1 for s in per_query_stats if s.get("is_easy_anchor")),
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
        "per_query": per_query_stats,
    }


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage2 reranker-aware negative mining from the Stage1 reranker.")
    parser.add_argument("--input-jsonl", default="Full_Rerun_3A_3B/data/splits/train_positive_95.jsonl")
    parser.add_argument("--output-jsonl", default="Full_Rerun_3A_3B/data/mined/stage2/train_stage2_reranker_mined.jsonl")
    parser.add_argument("--report-json", default="Full_Rerun_3A_3B/reports/stage2_reranker_mining_train_report.json")
    parser.add_argument("--rag-url", default=os.environ.get("RAG_URL", "LOCAL_RAG_SERVICE"))
    parser.add_argument("--reranker-model", default="${STAGE1_RERANKER_PATH}")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--lora-name", default="stage2_lora")
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--top-k-embedding", type=int, default=300)
    parser.add_argument("--max-doc-chars", type=int, default=1280)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--target-negatives", type=int, default=12)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--generation-token-buffer", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0:
        raise ValueError("--num-shards must be positive")
    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError("--shard-id must be in [0, num_shards)")

    rng = random.Random(args.seed)
    limit = args.limit if args.limit and args.limit > 0 else None
    rows = load_jsonl(args.input_jsonl, limit=limit)
    indexed_rows = [
        (idx, row)
        for idx, row in enumerate(rows, start=1)
        if (idx - 1) % args.num_shards == args.shard_id
    ]

    tensor_parallel_size = args.tensor_parallel_size
    if tensor_parallel_size <= 0:
        try:
            import torch

            tensor_parallel_size = max(1, torch.cuda.device_count())
        except Exception:
            tensor_parallel_size = 1

    reranker = VllmYesNoReranker(
        model_path=args.reranker_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=tensor_parallel_size,
        enable_lora=args.enable_lora,
        lora_path=args.lora_path or None,
        lora_name=args.lora_name,
        max_lora_rank=args.max_lora_rank,
        generation_token_buffer=args.generation_token_buffer,
    )

    mined_rows = []
    per_query_stats = []
    session = requests.Session()
    for idx, row in tqdm(indexed_rows, desc=f"Mining Stage2 shard {args.shard_id}/{args.num_shards}", unit="query"):
        query = extract_query(row)
        pos_docs = flatten_message_docs(row.get("positive_messages", []))
        dataset_name = detect_dataset_name(row, pos_docs)
        candidates, embedding_scores = retrieve_embedding(
            session=session,
            rag_url=args.rag_url,
            query=query,
            dataset_name=dataset_name,
            top_k_embedding=args.top_k_embedding,
            instruction=args.instruction,
        )
        candidates = [truncate_doc(doc, args.max_doc_chars) for doc in candidates]
        pos_docs = [truncate_doc(doc, args.max_doc_chars) for doc in pos_docs]
        pos_keys = {doc_key(doc, dataset_name) for doc in pos_docs}
        candidate_keys = {doc_key(doc, dataset_name) for doc in candidates}
        embedding_recall_miss = not bool(pos_keys & candidate_keys)
        rerank_scores = reranker.score(query, candidates, args.instruction, args.score_batch_size)
        ranked = sorted(
            [
                (rank, doc, score)
                for rank, (doc, score) in enumerate(
                    sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True),
                    start=1,
                )
            ],
            key=lambda x: x[0],
        )

        selected, stats = bucket_sample_negatives(
            ranked_items=ranked,
            pos_docs=pos_docs,
            dataset_name=dataset_name,
            target_negatives=args.target_negatives,
            embedding_recall_miss=embedding_recall_miss,
            rng=rng,
        )

        is_easy_anchor = (
            not stats["reranker_rank_miss"]
            and stats["last_pos"] == 1
            and len(pos_docs) == 1
        )

        mined = dict(row)
        mined["negative_messages"] = to_negative_messages(selected)
        mined["stage2_mining"] = {
            "original_index": idx,
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "dataset_name": dataset_name,
            "top_k_embedding": args.top_k_embedding,
            "last_pos": stats["last_pos"],
            "pos_ranks": stats["pos_ranks"],
            "embedding_recall_miss": stats["embedding_recall_miss"],
            "reranker_rank_miss": stats["reranker_rank_miss"],
            "is_easy_anchor": is_easy_anchor,
            "selected_negatives": [
                {k: item[k] for k in ("rank", "score", "bucket")}
                for item in selected
            ],
            "embedding_top_score": embedding_scores[0] if embedding_scores else None,
        }
        mined_rows.append(mined)

        stat_row = {
            "index": idx,
            "original_index": idx,
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
            "query": query,
            "dataset_name": dataset_name,
            "num_candidates": len(candidates),
            "num_positive": len(pos_docs),
            "pos_ranks": stats["pos_ranks"],
            "last_pos": stats["last_pos"],
            "embedding_recall_miss": stats["embedding_recall_miss"],
            "reranker_rank_miss": stats["reranker_rank_miss"],
            "is_easy_anchor": is_easy_anchor,
            "num_selected_negatives": len(selected),
            "bucket_available": dict(stats["bucket_available"]),
            "bucket_target": dict(stats["bucket_target"]),
            "bucket_selected": dict(stats["bucket_selected"]),
            "sample_type": "reranker_rank_bucket",
        }
        per_query_stats.append(stat_row)

    write_jsonl(args.output_jsonl, mined_rows)
    write_json(args.report_json, summarize(per_query_stats, args))
    print(f"wrote mined data: {args.output_jsonl}", flush=True)
    print(f"wrote report: {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
