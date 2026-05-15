#!/usr/bin/env python3
import argparse
import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import requests
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Given a legal status search query, retrieve relevant passages that answer the query."
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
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


def shard_examples(examples: Sequence[Dict], shard_id: int, num_shards: int) -> List[Dict]:
    if num_shards <= 1:
        return list(examples)
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"invalid shard_id={shard_id} for num_shards={num_shards}")
    return [example for idx, example in enumerate(examples) if idx % num_shards == shard_id]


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


def truncate_doc(doc: str, max_chars: int) -> str:
    if max_chars <= 0:
        return doc
    return doc[:max_chars]


def truncate_query(query: str, max_chars: int) -> str:
    if max_chars <= 0:
        return query
    return query[:max_chars]


def stard_key(text: str) -> str:
    return text.split(":", 1)[0].strip()


def csaid_key(text: str) -> str:
    return text.strip()


def doc_key(text: str, dataset_name: str) -> str:
    if dataset_name == "STARD":
        return stard_key(text)
    return csaid_key(text)


def detect_eval_dataset(row: Dict, pos_docs: Sequence[str]) -> str:
    source_name = row.get("metadata", {}).get("source_name", "")
    if "STARD" in source_name or "lecoqa" in source_name.lower():
        return "STARD"
    if pos_docs and ">, 第" not in pos_docs[0]:
        return "STARD"
    return "CSAID"


def load_stard_examples(path: str, max_query_chars: int, max_doc_chars: int, limit: Optional[int]) -> List[Dict]:
    data = read_json(path)
    if limit is not None:
        data = data[:limit]
    examples = []
    for idx, item in enumerate(data, start=1):
        query = truncate_query(item.get("问题", ""), max_query_chars)
        positives = [str(x).strip() for x in item.get("match_name", []) if str(x).strip()]
        if not query or not positives:
            continue
        examples.append(
            {
                "id": f"STARD-{idx}",
                "dataset_name": "STARD",
                "query": query,
                "positive_docs": [truncate_doc(x, max_doc_chars) for x in positives],
            }
        )
    return examples


def load_csaid_examples(path: str, max_query_chars: int, max_doc_chars: int, limit: Optional[int]) -> List[Dict]:
    data = read_json(path)
    items = list(data.items())
    if limit is not None:
        items = items[:limit]
    examples = []
    for idx, (query, item) in enumerate(items, start=1):
        query = truncate_query(query, max_query_chars)
        positives = item.get("Final_label", [])
        if isinstance(positives, str):
            positives = [positives]
        positives = [truncate_doc(str(x).strip(), max_doc_chars) for x in positives if str(x).strip()]
        if not query or not positives:
            continue
        examples.append(
            {
                "id": f"CSAID-{idx}",
                "dataset_name": "CSAID",
                "query": query,
                "positive_docs": positives,
            }
        )
    return examples


def load_eval_examples(path: str, max_query_chars: int, max_doc_chars: int, limit: Optional[int]) -> List[Dict]:
    rows = read_jsonl(path, limit=limit)
    examples = []
    for idx, row in enumerate(rows, start=1):
        query = truncate_query(extract_query(row), max_query_chars)
        pos_docs = [truncate_doc(doc, max_doc_chars) for doc in flatten_message_docs(row.get("positive_messages", []))]
        dataset_name = detect_eval_dataset(row, pos_docs)
        if not query or not pos_docs:
            continue
        examples.append(
            {
                "id": f"EVAL-{idx}",
                "dataset_name": dataset_name,
                "query": query,
                "positive_docs": pos_docs,
            }
        )
    return examples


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
        lora_name: str = "eval_lora",
        max_lora_rank: int = 32,
        generation_token_buffer: int = 8,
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


def metrics_at_ks(ranked_docs: Sequence[str], pos_docs: Sequence[str], dataset_name: str, ks: Sequence[int]) -> Dict[str, float]:
    label_keys = {doc_key(doc, dataset_name) for doc in pos_docs}
    if not label_keys:
        out = {"MRR": 0.0, "NDCG": 0.0}
        out.update({f"Recall@{k}": 0.0 for k in ks})
        return out

    max_k = max(ks)
    seen = set()
    relevance = []
    for doc in ranked_docs[:max_k]:
        key = doc_key(doc, dataset_name)
        if key in label_keys and key not in seen:
            relevance.append(1)
            seen.add(key)
        else:
            relevance.append(0)

    mrr = 0.0
    for rank, rel in enumerate(relevance, start=1):
        if rel:
            mrr = 1.0 / rank
            break

    dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevance, start=1))
    ideal_hits = min(len(label_keys), max_k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    out = {
        "MRR": float(mrr),
        "NDCG": float(dcg / idcg if idcg else 0.0),
    }
    for k in ks:
        out[f"Recall@{k}"] = float(sum(relevance[:k]) / len(label_keys))
    return out


def average(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {key: float(sum(row[key] for row in rows) / len(rows)) for key in keys}


def evaluate_dataset(
    dataset_label: str,
    examples: Sequence[Dict],
    reranker: VllmYesNoReranker,
    args: argparse.Namespace,
) -> Dict:
    session = requests.Session()
    metric_rows = []
    predictions = []
    embedding_recall_miss = 0

    for example in tqdm(examples, desc=f"{dataset_label}", unit="query"):
        candidates, embedding_scores = retrieve_embedding(
            session=session,
            rag_url=args.rag_url,
            query=example["query"],
            dataset_name=example["dataset_name"],
            top_k_embedding=args.top_k_embedding,
            instruction=args.instruction,
        )
        candidates = [truncate_doc(doc, args.max_doc_chars) for doc in candidates]

        label_keys = {doc_key(doc, example["dataset_name"]) for doc in example["positive_docs"]}
        candidate_keys = {doc_key(doc, example["dataset_name"]) for doc in candidates}
        if not (label_keys & candidate_keys):
            embedding_recall_miss += 1

        scores = reranker.score(example["query"], candidates, args.instruction, args.score_batch_size)
        ranked_pairs = sorted(zip(candidates, scores, embedding_scores), key=lambda x: x[1], reverse=True)
        ranked_docs = [doc for doc, _, _ in ranked_pairs[: args.top_k_rerank]]
        metrics = metrics_at_ks(ranked_docs, example["positive_docs"], example["dataset_name"], args.metric_ks)
        metric_rows.append(metrics)

        if args.save_predictions:
            predictions.append(
                {
                    "id": example["id"],
                    "dataset_name": example["dataset_name"],
                    "query": example["query"],
                    "metrics": metrics,
                    "ranked": [
                        {
                            "rank": rank,
                            "reranker_score": float(score),
                            "embedding_score": None if emb_score is None else float(emb_score),
                            "doc": doc,
                        }
                        for rank, (doc, score, emb_score) in enumerate(ranked_pairs[: args.top_k_rerank], start=1)
                    ],
                }
            )

    result = {
        "num_samples": len(examples),
        "embedding_recall_miss": embedding_recall_miss,
        "embedding_recall_miss_rate": float(embedding_recall_miss / len(examples)) if examples else 0.0,
        "metrics": average(metric_rows),
    }
    if args.save_predictions:
        shard_suffix = ""
        if args.num_shards > 1:
            shard_suffix = f"_shard{args.shard_id}-of-{args.num_shards}"
        pred_path = os.path.join(args.output_dir, f"{args.run_name}_{dataset_label}{shard_suffix}_predictions.jsonl")
        write_jsonl(pred_path, predictions)
        result["predictions_jsonl"] = pred_path
    return result


def parse_ks(raw: str) -> List[int]:
    ks = sorted({int(x.strip()) for x in raw.split(",") if x.strip()})
    if not ks:
        raise ValueError("--metric-ks cannot be empty")
    return ks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standard reranker evaluation: 4399 embedding top300 -> local vLLM reranker top30.")
    parser.add_argument("--reranker-model", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", default="Full_Rerun_3A_3B/reports/standard_eval")
    parser.add_argument("--rag-url", default=os.environ.get("RAG_URL", "LOCAL_RAG_SERVICE"))
    parser.add_argument("--stard-test", default="Full_Rerun_3A_3B/data/test_refs/STARD_test.json")
    parser.add_argument("--csaid-test", default="Full_Rerun_3A_3B/data/test_refs/CSAID_test.json")
    parser.add_argument("--eval-jsonl", default="Full_Rerun_3A_3B/data/splits/eval_positive_05.jsonl")
    parser.add_argument("--datasets", default="STARD,CSAID,EVAL")
    parser.add_argument("--top-k-embedding", type=int, default=300)
    parser.add_argument("--top-k-rerank", type=int, default=30)
    parser.add_argument("--metric-ks", type=parse_ks, default=parse_ks("10,20,30"))
    parser.add_argument("--max-query-chars", type=int, default=384)
    parser.add_argument("--max-doc-chars", type=int, default=1280)
    parser.add_argument("--max-stard-samples", type=int, default=0)
    parser.add_argument("--max-csaid-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--generation-token-buffer", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--enable-lora", action="store_true")
    parser.add_argument("--lora-path", default="")
    parser.add_argument("--lora-name", default="eval_lora")
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    selected = {x.strip().upper() for x in args.datasets.split(",") if x.strip()}

    examples_by_dataset = {}
    if "STARD" in selected:
        examples_by_dataset["STARD"] = shard_examples(load_stard_examples(
            args.stard_test,
            args.max_query_chars,
            args.max_doc_chars,
            args.max_stard_samples if args.max_stard_samples > 0 else None,
        ), args.shard_id, args.num_shards)
    if "CSAID" in selected:
        examples_by_dataset["CSAID"] = shard_examples(load_csaid_examples(
            args.csaid_test,
            args.max_query_chars,
            args.max_doc_chars,
            args.max_csaid_samples if args.max_csaid_samples > 0 else None,
        ), args.shard_id, args.num_shards)
    if "EVAL" in selected:
        examples_by_dataset["EVAL"] = shard_examples(load_eval_examples(
            args.eval_jsonl,
            args.max_query_chars,
            args.max_doc_chars,
            args.max_eval_samples if args.max_eval_samples > 0 else None,
        ), args.shard_id, args.num_shards)

    reranker = VllmYesNoReranker(
        model_path=args.reranker_model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_lora=args.enable_lora,
        lora_path=args.lora_path or None,
        lora_name=args.lora_name,
        max_lora_rank=args.max_lora_rank,
        generation_token_buffer=args.generation_token_buffer,
    )

    results = {}
    for dataset_label, examples in examples_by_dataset.items():
        results[dataset_label] = evaluate_dataset(dataset_label, examples, reranker, args)

    summary = {
        "run_name": args.run_name,
        "reranker_model": args.reranker_model,
        "enable_lora": args.enable_lora,
        "lora_path": args.lora_path,
        "settings": {
            "rag_url": args.rag_url,
            "top_k_embedding": args.top_k_embedding,
            "top_k_rerank": args.top_k_rerank,
            "metric_ks": args.metric_ks,
            "max_query_chars": args.max_query_chars,
            "max_doc_chars": args.max_doc_chars,
            "score_batch_size": args.score_batch_size,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "instruction": args.instruction,
            "shard_id": args.shard_id,
            "num_shards": args.num_shards,
        },
        "datasets": results,
    }
    output_path = args.output_json or os.path.join(args.output_dir, f"{args.run_name}_standard_eval.json")
    write_json(output_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote standard eval: {output_path}")


if __name__ == "__main__":
    main()
