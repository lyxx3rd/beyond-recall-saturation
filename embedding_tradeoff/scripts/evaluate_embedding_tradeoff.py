import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Given a legal query, retrieve relevant passages."
DEFAULT_K_VALUES = "1,3,5,10,20,30,50,100,150,200,250,300"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_config_yaml(path: Path) -> Dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to read config.yaml") from exc
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_k_values(raw: str, max_k: int) -> List[int]:
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value < 1 or value > max_k:
            raise ValueError(f"k value must be in [1, {max_k}], got {value}")
        values.append(value)
    return sorted(set(values))


def stard_doc_key(text: str) -> str:
    return text.split(":", 1)[0] if ":" in text else text


def csaid_doc_key(text: str) -> str:
    return text


def doc_key(dataset: str, text: str) -> str:
    if dataset == "STARD":
        return stard_doc_key(text)
    if dataset == "CSAID":
        return csaid_doc_key(text)
    raise ValueError(f"unknown dataset: {dataset}")


def load_stard_corpus(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            name = obj["name"]
            content = obj["content"]
            text = f"{name}:{content}"
            rows.append(
                {
                    "doc_id": int(obj.get("id", len(rows))),
                    "doc_key": name,
                    "text": text,
                }
            )
    return rows


def load_csaid_corpus(path: Path, max_length: int) -> List[Dict]:
    data = load_json(path)
    rows = []
    for idx, text in enumerate(data):
        if len(text) > max_length:
            text = text[:max_length]
        rows.append(
            {
                "doc_id": idx,
                "doc_key": text,
                "text": text,
            }
        )
    return rows


def load_stard_queries(path: Path, split: str) -> List[Dict]:
    data = load_json(path)
    rows = []
    for idx, item in enumerate(data):
        labels = list(item.get("match_name", []))
        query_id = item.get("query_id", idx)
        rows.append(
            {
                "dataset": "STARD",
                "split": split,
                "query_id": f"STARD_{split}_{query_id}",
                "raw_query_id": query_id,
                "query": item.get("问题", ""),
                "label_keys": labels,
            }
        )
    return rows


def load_csaid_queries(path: Path, split: str) -> List[Dict]:
    data = load_json(path)
    rows = []
    for idx, (query, item) in enumerate(data.items()):
        labels = list(item.get("Final_label", []))
        rows.append(
            {
                "dataset": "CSAID",
                "split": split,
                "query_id": f"CSAID_{split}_{idx:06d}",
                "raw_query_id": query,
                "query": item.get("query", query),
                "label_keys": labels,
            }
        )
    return rows


def model_slug(model_name: str) -> str:
    return (
        model_name.lower()
        .replace("qwen3-", "qwen3_")
        .replace("embedding-", "embedding_")
        .replace(".", "_")
        .replace("/", "_")
        .replace("-", "_")
    )


def instruction_query(instruction: str, query: str) -> str:
    return f"Instruct: {instruction}\nQuery: {query}"


def embed_texts(llm, texts: Sequence[str], batch_size: int, desc: str) -> np.ndarray:
    if batch_size <= 0:
        print(f"[embed] {desc}: all-at-once n={len(texts)}", flush=True)
        outputs = llm.embed(list(texts))
        return np.asarray([o.outputs.embedding for o in outputs], dtype=np.float32)

    vectors = []
    for start in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = list(texts[start : start + batch_size])
        outputs = llm.embed(batch)
        vectors.extend(o.outputs.embedding for o in outputs)
    return np.asarray(vectors, dtype=np.float32)


def load_or_build_corpus_embeddings(
    llm,
    corpus_rows: List[Dict],
    cache_dir: Path,
    dataset: str,
    batch_size: int,
    force_rebuild: bool,
) -> Tuple[np.ndarray, float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path = cache_dir / f"{dataset}_embeddings.npy"
    corpus_path = cache_dir / f"{dataset}_corpus.jsonl"
    if emb_path.exists() and corpus_path.exists() and not force_rebuild:
        start = time.perf_counter()
        embeddings = np.load(emb_path).astype(np.float32, copy=False)
        if embeddings.shape[0] == len(corpus_rows):
            return embeddings, time.perf_counter() - start
        print(
            f"[cache] {dataset} row count mismatch, rebuild: "
            f"cache={embeddings.shape[0]} corpus={len(corpus_rows)}",
            flush=True,
        )

    start = time.perf_counter()
    embeddings = embed_texts(
        llm=llm,
        texts=[row["text"] for row in corpus_rows],
        batch_size=batch_size,
        desc=f"embed {dataset} corpus",
    )
    np.save(emb_path, embeddings)
    write_jsonl(corpus_path, corpus_rows)
    return embeddings, time.perf_counter() - start


def topk_for_queries(
    query_embeddings: np.ndarray,
    corpus_embeddings: np.ndarray,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    start = time.perf_counter()
    sims = np.matmul(query_embeddings, corpus_embeddings.T)
    top_indices = np.argpartition(-sims, kth=top_k - 1, axis=1)[:, :top_k]
    top_scores = np.take_along_axis(sims, top_indices, axis=1)
    order = np.argsort(-top_scores, axis=1)
    top_indices = np.take_along_axis(top_indices, order, axis=1)
    top_scores = np.take_along_axis(top_scores, order, axis=1)
    return top_indices, top_scores, time.perf_counter() - start


def recall_curve(
    dataset: str,
    query_rows: List[Dict],
    corpus_rows: List[Dict],
    top_indices: np.ndarray,
    max_k: int,
) -> Tuple[Dict[str, float], List[Dict]]:
    per_query = []
    sums = np.zeros(max_k, dtype=np.float64)
    valid_count = 0
    miss_at_max = 0

    for q_idx, query_row in enumerate(query_rows):
        label_set = set(query_row["label_keys"])
        if not label_set:
            continue
        matched = set()
        recalls = []
        candidates = []
        for rank, doc_idx in enumerate(top_indices[q_idx].tolist(), start=1):
            corpus_row = corpus_rows[doc_idx]
            key = doc_key(dataset, corpus_row["text"])
            if key in label_set:
                matched.add(key)
            recalls.append(len(matched) / len(label_set))
            candidates.append(
                {
                    "rank": rank,
                    "doc_id": corpus_row["doc_id"],
                    "doc_key": corpus_row["doc_key"],
                    "text": corpus_row["text"],
                }
            )
        sums += np.asarray(recalls, dtype=np.float64)
        valid_count += 1
        if not matched:
            miss_at_max += 1
        per_query.append(
            {
                **query_row,
                "num_labels": len(label_set),
                "recall_at_max_k": recalls[-1] if recalls else 0.0,
                "candidates": candidates,
            }
        )

    if valid_count == 0:
        return {}, per_query

    curve = {str(k): float(sums[k - 1] / valid_count) for k in range(1, max_k + 1)}
    curve["num_queries"] = int(valid_count)
    curve["miss_at_max_k"] = int(miss_at_max)
    return curve, per_query


def attach_scores_to_candidates(per_query: List[Dict], top_scores: np.ndarray) -> None:
    for row, scores in zip(per_query, top_scores.tolist()):
        for candidate, score in zip(row["candidates"], scores):
            candidate["score"] = float(score)


def write_summary_csv(path: Path, summary_rows: List[Dict], k_values: List[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_name",
        "model_slug",
        "dataset",
        "split",
        "num_queries",
        "miss_at_max_k",
        "corpus_size",
        "corpus_build_seconds",
        "query_embed_seconds",
        "search_seconds",
    ] + [f"Recall@{k}" for k in k_values]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline embedding top-K recall trade-off for STARD/CSAID.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--experiment-dir", default="Full_Rerun_3A_3B")
    parser.add_argument("--config-json", default="Full_Rerun_3A_3B/config.json")
    parser.add_argument("--root-config-yaml", default="config.yaml")
    parser.add_argument("--models", default="Qwen3-Embedding-0.6B,Qwen3-Embedding-4B")
    parser.add_argument("--datasets", default="STARD,CSAID")
    parser.add_argument("--split", default="test")
    parser.add_argument("--max-k", type=int, default=300)
    parser.add_argument("--k-values", default=DEFAULT_K_VALUES)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--corpus-batch-size", type=int, default=0, help="<=0 means pass all corpus texts to vLLM at once.")
    parser.add_argument("--query-batch-size", type=int, default=0, help="<=0 means pass all query texts to vLLM at once.")
    parser.add_argument("--max-csaid-doc-chars", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    exp_dir = project_root / args.experiment_dir
    config_json = load_json(project_root / args.config_json)
    root_config = read_config_yaml(project_root / args.root_config_yaml)
    model_paths = config_json["Model_path"]
    model_names = [item.strip() for item in args.models.split(",") if item.strip()]
    datasets = [item.strip().upper() for item in args.datasets.split(",") if item.strip()]
    k_values = parse_k_values(args.k_values, args.max_k)

    test_sets = root_config["test_sets"]
    corpora = {
        "STARD": load_stard_corpus(Path(test_sets["stard"]["corpus"])),
        "CSAID": load_csaid_corpus(Path(test_sets["csaid"]["corpus"]), args.max_csaid_doc_chars),
    }
    queries = {
        "STARD": load_stard_queries(Path(test_sets["stard"]["test_file"]), args.split),
        "CSAID": load_csaid_queries(Path(test_sets["csaid"]["test_file"]), args.split),
    }

    summary_rows = []
    for model_name in model_names:
        if model_name not in model_paths:
            raise KeyError(f"{model_name} not found in {args.config_json}")
        slug = model_slug(model_name)
        model_path = model_paths[model_name]
        print(f"[model] {model_name} -> {model_path}", flush=True)

        from vllm import LLM

        llm = LLM(
            model_path,
            tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        model_report = {
            "model_name": model_name,
            "model_slug": slug,
            "model_path": model_path,
            "instruction": args.instruction,
            "max_csaid_doc_chars": args.max_csaid_doc_chars,
            "max_model_len": args.max_model_len,
            "corpus_batch_size": args.corpus_batch_size,
            "query_batch_size": args.query_batch_size,
            "max_k": args.max_k,
            "k_values": k_values,
            "datasets": {},
        }

        for dataset in datasets:
            if dataset not in corpora:
                raise KeyError(f"unsupported dataset: {dataset}")
            corpus_rows = corpora[dataset]
            query_rows = queries[dataset]
            print(f"[dataset] {dataset}: corpus={len(corpus_rows)} queries={len(query_rows)}", flush=True)

            cache_dir = exp_dir / "embedding_tradeoff" / "cache" / slug
            corpus_embeddings, corpus_seconds = load_or_build_corpus_embeddings(
                llm=llm,
                corpus_rows=corpus_rows,
                cache_dir=cache_dir,
                dataset=dataset,
                batch_size=args.corpus_batch_size,
                force_rebuild=args.force_rebuild,
            )

            query_texts = [instruction_query(args.instruction, row["query"]) for row in query_rows]
            start = time.perf_counter()
            query_embeddings = embed_texts(
                llm=llm,
                texts=query_texts,
                batch_size=args.query_batch_size,
                desc=f"embed {dataset} queries",
            )
            query_seconds = time.perf_counter() - start

            top_indices, top_scores, search_seconds = topk_for_queries(
                query_embeddings=query_embeddings,
                corpus_embeddings=corpus_embeddings,
                top_k=args.max_k,
            )
            curve, per_query = recall_curve(
                dataset=dataset,
                query_rows=query_rows,
                corpus_rows=corpus_rows,
                top_indices=top_indices,
                max_k=args.max_k,
            )
            attach_scores_to_candidates(per_query, top_scores)

            candidates_path = (
                exp_dir
                / "embedding_tradeoff"
                / "candidates"
                / slug
                / args.split
                / f"{dataset}_top{args.max_k}.jsonl"
            )
            write_jsonl(candidates_path, per_query)

            dataset_report = {
                "model_name": model_name,
                "model_slug": slug,
                "model_path": model_path,
                "dataset": dataset,
                "split": args.split,
                "num_queries": int(curve.get("num_queries", 0)),
                "miss_at_max_k": int(curve.get("miss_at_max_k", 0)),
                "corpus_size": len(corpus_rows),
                "max_k": args.max_k,
                "max_csaid_doc_chars": args.max_csaid_doc_chars,
                "max_model_len": args.max_model_len,
                "corpus_batch_size": args.corpus_batch_size,
                "query_batch_size": args.query_batch_size,
                "k_values": k_values,
                "recall_curve": {str(k): curve[str(k)] for k in range(1, args.max_k + 1)},
                "timing": {
                    "corpus_build_seconds": corpus_seconds,
                    "query_embed_seconds": query_seconds,
                    "search_seconds": search_seconds,
                },
                "paths": {
                    "candidates_jsonl": str(candidates_path),
                    "cache_dir": str(cache_dir),
                },
            }
            report_path = exp_dir / "embedding_tradeoff" / "reports" / slug / f"{dataset}_{args.split}_recall.json"
            write_json(report_path, dataset_report)
            model_report["datasets"][dataset] = dataset_report

            summary_row = {
                "model_name": model_name,
                "model_slug": slug,
                "dataset": dataset,
                "split": args.split,
                "num_queries": dataset_report["num_queries"],
                "miss_at_max_k": dataset_report["miss_at_max_k"],
                "corpus_size": len(corpus_rows),
                "corpus_build_seconds": corpus_seconds,
                "query_embed_seconds": query_seconds,
                "search_seconds": search_seconds,
            }
            for k in k_values:
                summary_row[f"Recall@{k}"] = dataset_report["recall_curve"][str(k)]
            summary_rows.append(summary_row)

        write_json(exp_dir / "embedding_tradeoff" / "reports" / slug / f"{args.split}_model_report.json", model_report)
        del llm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    write_summary_csv(
        exp_dir / "embedding_tradeoff" / "reports" / f"{args.split}_summary.csv",
        summary_rows,
        k_values,
    )
    write_json(
        exp_dir / "embedding_tradeoff" / "reports" / f"{args.split}_summary.json",
        {
            "split": args.split,
            "max_k": args.max_k,
            "k_values": k_values,
            "instruction": args.instruction,
            "max_csaid_doc_chars": args.max_csaid_doc_chars,
            "max_model_len": args.max_model_len,
            "corpus_batch_size": args.corpus_batch_size,
            "query_batch_size": args.query_batch_size,
            "rows": summary_rows,
        },
    )
    print(f"[done] reports written to {exp_dir / 'embedding_tradeoff' / 'reports'}", flush=True)


if __name__ == "__main__":
    main()
