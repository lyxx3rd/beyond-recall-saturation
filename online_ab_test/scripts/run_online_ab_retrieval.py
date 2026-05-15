#!/usr/bin/env python3
import argparse
import csv
import gc
import importlib.util
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import requests
from tqdm import tqdm


DEFAULT_INSTRUCTION = "Given a legal status search query, retrieve relevant passages that answer the query."


def load_eval_module(repo_root: Path):
    module_path = repo_root / "Full_Rerun_3A_3B" / "evaluation" / "evaluate_reranker_standard.py"
    spec = importlib.util.spec_from_file_location("standard_eval_impl", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluation module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clean_queries(csv_path: Path, query_col: str, min_query_len: int) -> List[Dict]:
    seen = set()
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if query_col not in (reader.fieldnames or []):
            raise ValueError(f"missing column {query_col!r}; columns={reader.fieldnames}")
        for raw_idx, row in enumerate(reader, start=1):
            query = (row.get(query_col) or "").strip()
            if len(query) < min_query_len:
                continue
            if query in seen:
                continue
            seen.add(query)
            rows.append(
                {
                    "id": f"online-{len(rows) + 1:04d}",
                    "source_row": raw_idx,
                    "query": query,
                    "created_at": (row.get("创建时间") or "").strip(),
                    "session_group": (row.get("会话组") or "").strip(),
                }
            )
    return rows


def retrieve_embedding(session, rag_url: str, query: str, dataset_name: str, top_k: int, instruction: str):
    payload = {
        "query": query,
        "top_k_embedding": top_k,
        "dataset_name": dataset_name,
        "instruct": instruction,
    }
    resp = session.post(f"{rag_url.rstrip('/')}/retrieve_embedding", json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    return data.get("results", []), data.get("scores", [])


def build_embedding_records(args, queries: Sequence[Dict], path: Path) -> List[Dict]:
    if path.exists() and path.stat().st_size > 0 and not args.force:
        print(f"[online_ab] reuse embeddings: {path}", flush=True)
        return read_jsonl(path)

    session = requests.Session()
    records = []
    for row in tqdm(queries, desc="embedding", unit="query"):
        docs, scores = retrieve_embedding(
            session=session,
            rag_url=args.rag_url,
            query=row["query"],
            dataset_name=args.dataset_name,
            top_k=args.top_k_embedding,
            instruction=args.instruction,
        )
        docs = [str(doc)[: args.max_doc_chars] for doc in docs]
        records.append(
            {
                **row,
                "dataset_name": args.dataset_name,
                "embedding_top_k": args.top_k_embedding,
                "embedding_results": [
                    {
                        "rank": rank,
                        "embedding_score": None if score is None else float(score),
                        "doc": doc,
                    }
                    for rank, (doc, score) in enumerate(zip(docs, scores), start=1)
                ],
            }
        )
    write_jsonl(path, records)
    print(f"[online_ab] wrote embeddings: {path}", flush=True)
    return records


def rerank_records(eval_impl, args, model_key: str, model_path: str, embedding_records: Sequence[Dict], output_path: Path):
    if output_path.exists() and output_path.stat().st_size > 0 and not args.force:
        print(f"[online_ab] reuse rerank output for {model_key}: {output_path}", flush=True)
        return read_jsonl(output_path)

    print(f"[online_ab] load reranker {model_key}: {model_path}", flush=True)
    reranker = eval_impl.VllmYesNoReranker(
        model_path=model_path,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        generation_token_buffer=args.generation_token_buffer,
    )

    rows = []
    for item in tqdm(embedding_records, desc=f"rerank:{model_key}", unit="query"):
        docs = [x["doc"] for x in item["embedding_results"]]
        emb_scores = [x.get("embedding_score") for x in item["embedding_results"]]
        scores = reranker.score(item["query"], docs, args.instruction, args.score_batch_size)
        ranked = sorted(zip(docs, scores, emb_scores), key=lambda x: x[1], reverse=True)
        rows.append(
            {
                "id": item["id"],
                "source_row": item["source_row"],
                "query": item["query"],
                "dataset_name": item["dataset_name"],
                "model_key": model_key,
                "model_path": model_path,
                "top_k_embedding": args.top_k_embedding,
                "top_k_rerank": args.top_k_rerank,
                "ranked": [
                    {
                        "rank": rank,
                        "reranker_score": float(score),
                        "embedding_score": None if emb_score is None else float(emb_score),
                        "doc": doc,
                    }
                    for rank, (doc, score, emb_score) in enumerate(ranked[: args.top_k_rerank], start=1)
                ],
            }
        )
    write_jsonl(output_path, rows)
    print(f"[online_ab] wrote rerank output for {model_key}: {output_path}", flush=True)

    del reranker
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return rows


def make_ab_records(args, base_rows: Sequence[Dict], stage2_rows: Sequence[Dict], output_path: Path) -> List[Dict]:
    base_by_id = {row["id"]: row for row in base_rows}
    stage2_by_id = {row["id"]: row for row in stage2_rows}
    ids = [row["id"] for row in stage2_rows if row["id"] in base_by_id]
    rng = random.Random(args.seed)
    ab_rows = []
    for qid in ids:
        base = base_by_id[qid]
        stage2 = stage2_by_id[qid]
        stage2_on_a = rng.random() < 0.5
        side_a = stage2 if stage2_on_a else base
        side_b = base if stage2_on_a else stage2
        ab_rows.append(
            {
                "id": qid,
                "query": stage2["query"],
                "comparison": "4b_stage2_vs_4b_base",
                "shuffle_seed": args.seed,
                "stage2_side": "A" if stage2_on_a else "B",
                "base_side": "B" if stage2_on_a else "A",
                "A_model_key": side_a["model_key"],
                "A_model_path": side_a["model_path"],
                "B_model_key": side_b["model_key"],
                "B_model_path": side_b["model_path"],
                "A_ranked": side_a["ranked"],
                "B_ranked": side_b["ranked"],
                "answer_schema": {
                    "valid_labels": ["A", "B", "Tie"],
                    "A_means": side_a["model_key"],
                    "B_means": side_b["model_key"],
                },
            }
        )
    write_jsonl(output_path, ab_rows)
    print(f"[online_ab] wrote shuffled AB records: {output_path}", flush=True)
    return ab_rows


def parse_args():
    parser = argparse.ArgumentParser(description="Build online-style AB retrieval records for real user queries.")
    parser.add_argument("--query-csv", default=os.environ.get("RESTRICTED_USER_QUERY_CSV", ""))
    parser.add_argument("--query-col", default=os.environ.get("RESTRICTED_QUERY_COLUMN", "RESTRICTED_QUERY_COLUMN"))
    parser.add_argument("--output-dir", default="Full_Rerun_3A_3B/online_ab_test/output")
    parser.add_argument("--rag-url", default=os.environ.get("RAG_URL", "LOCAL_RAG_SERVICE"))
    parser.add_argument("--dataset-name", default="CSAID")
    parser.add_argument("--base-4b-model", default="${QWEN3_RERANKER_4B_PATH}")
    parser.add_argument("--stage2-4b-model", default="${STAGE2_4B_RERANKER_PATH}")
    parser.add_argument("--top-k-embedding", type=int, default=100)
    parser.add_argument("--top-k-rerank", type=int, default=5)
    parser.add_argument("--min-query-len", type=int, default=4)
    parser.add_argument("--max-doc-chars", type=int, default=1280)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--generation-token-buffer", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--seed", type=int, default=20260507)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = Path.cwd()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_impl = load_eval_module(repo_root)
    queries = clean_queries(Path(args.query_csv), args.query_col, args.min_query_len)
    clean_path = output_dir / "clean_queries_len_ge_4_unique.jsonl"
    write_jsonl(clean_path, queries)
    print(f"[online_ab] clean queries: {len(queries)} -> {clean_path}", flush=True)

    embedding_path = output_dir / f"embedding_top{args.top_k_embedding}_{args.dataset_name}.jsonl"
    embedding_records = build_embedding_records(args, queries, embedding_path)

    base_path = output_dir / f"rerank_4b_base_top{args.top_k_embedding}_to_top{args.top_k_rerank}.jsonl"
    stage2_path = output_dir / f"rerank_4b_stage2_top{args.top_k_embedding}_to_top{args.top_k_rerank}.jsonl"

    base_rows = rerank_records(eval_impl, args, "4B Base", args.base_4b_model, embedding_records, base_path)
    stage2_rows = rerank_records(eval_impl, args, "4B Stage2", args.stage2_4b_model, embedding_records, stage2_path)

    ab_path = output_dir / f"ab_4b_stage2_vs_4b_base_top{args.top_k_embedding}_to_top{args.top_k_rerank}_seed{args.seed}.jsonl"
    ab_rows = make_ab_records(args, base_rows, stage2_rows, ab_path)

    summary = {
        "num_raw_rows": sum(1 for _ in Path(args.query_csv).open("r", encoding="utf-8-sig")) - 1,
        "num_clean_queries": len(queries),
        "num_embedding_records": len(embedding_records),
        "num_ab_records": len(ab_rows),
        "settings": vars(args),
        "outputs": {
            "clean_queries": str(clean_path),
            "embedding_records": str(embedding_path),
            "base_4b_rerank": str(base_path),
            "stage2_4b_rerank": str(stage2_path),
            "ab_records": str(ab_path),
        },
    }
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[online_ab] done: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
