#!/usr/bin/env python3
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from tqdm import tqdm


SYSTEM_PROMPT = """你是一名严谨的法律检索结果评估员。
你会看到一个用户法律检索 query，以及两个匿名系统 A/B 返回的证据列表。
请判断哪一组证据更适合支持回答该 query。

评判标准：
1. 相关性：证据是否直接回应 query 的法律问题。
2. 法律具体性：是否包含具体法律规则、条文、裁判规则或可操作解释。
3. 覆盖度：top-5 证据整体是否覆盖 query 的关键意图。
4. 干扰少：是否避免泛泛而谈、无关、重复或误导性内容。

只能根据给定证据判断，不要引入外部知识。
如果 A/B 都差不多，或者各有优劣难以判断，请选择 Tie。
请严格输出 JSON。"""


USER_TEMPLATE = """Query:
{query}

System A evidence list:
{a_docs}

System B evidence list:
{b_docs}

请输出 JSON，格式如下：
{{
  "winner": "A" 或 "B" 或 "Tie",
  "confidence": 1 到 5 的整数,
  "reason": "一句话说明原因",
  "key_difference": "指出胜出方主要好在哪里；如果 Tie，说明为什么难以区分"
}}"""


def read_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_chat_module(path: Path):
    spec = importlib.util.spec_from_file_location("chat_qwen_local", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import chat module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def format_docs(ranked: List[Dict], max_doc_chars: int) -> str:
    parts = []
    for item in ranked:
        doc = str(item.get("doc", "")).strip()
        if max_doc_chars > 0:
            doc = doc[:max_doc_chars]
        parts.append(f"[{item.get('rank')}] {doc}")
    return "\n\n".join(parts)


def parse_choice(raw_content: str) -> Dict:
    try:
        obj = json.loads(raw_content)
    except json.JSONDecodeError:
        start = raw_content.find("{")
        end = raw_content.rfind("}")
        if start >= 0 and end > start:
            obj = json.loads(raw_content[start : end + 1])
        else:
            raise
    winner = str(obj.get("winner", "")).strip()
    if winner.lower() in {"tie", "平局", "无法判断", "相当"}:
        winner = "Tie"
    elif winner.upper() in {"A", "B"}:
        winner = winner.upper()
    else:
        winner = "Invalid"
    obj["winner"] = winner
    return obj


def mapped_winner(ab_row: Dict, winner: str) -> str:
    if winner == "Tie":
        return "tie"
    if winner not in {"A", "B"}:
        return "invalid"
    model_key = ab_row.get(f"{winner}_model_key", "")
    if model_key == "4B Stage2":
        return "stage2"
    if model_key == "4B Base":
        return "base"
    return "unknown"


def existing_ids(path: Path) -> set:
    if not path.exists():
        return set()
    ids = set()
    for row in read_jsonl(path):
        ids.add(row.get("id"))
    return ids


def default_output_path(args) -> Path:
    suffix = f"limit{args.limit}" if args.limit > 0 else "full"
    return Path(args.output_dir) / f"judge_qwen36_flash_{suffix}.jsonl"


def parse_args():
    parser = argparse.ArgumentParser(description="Judge shuffled online AB records with Qwen3.6 flash.")
    parser.add_argument("--ab-jsonl", default=os.environ.get("RESTRICTED_AB_PAIR_FILE", ""))
    parser.add_argument("--output-dir", default="Full_Rerun_3A_3B/online_ab_test/output")
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--chat-module", default="Full_Rerun_3A_3B/chat_qwen.py")
    parser.add_argument("--limit", type=int, default=0, help="0 means all; use 20 for quick smoke test.")
    parser.add_argument("--max-doc-chars", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ab_path = Path(args.ab_jsonl)
    out_path = Path(args.output_jsonl) if args.output_jsonl else default_output_path(args)
    chat_mod = load_chat_module(Path(args.chat_module))

    rows = read_jsonl(ab_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    done = existing_ids(out_path) if args.resume else set()
    new_outputs = []

    for row in tqdm(rows, desc="qwen36-flash-judge", unit="pair"):
        if row.get("id") in done:
            continue
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_TEMPLATE.format(
                    query=row["query"],
                    a_docs=format_docs(row["A_ranked"], args.max_doc_chars),
                    b_docs=format_docs(row["B_ranked"], args.max_doc_chars),
                ),
            },
        ]
        last_error: Optional[str] = None
        parsed = None
        raw_content = ""
        for attempt in range(1, args.max_retries + 1):
            try:
                completion = chat_mod.chat_qwen_json(messages, temperature=args.temperature)
                raw_content = completion.choices[0].message.content
                parsed = parse_choice(raw_content)
                break
            except Exception as exc:
                last_error = repr(exc)
                time.sleep(min(2**attempt, 10))

        if parsed is None:
            parsed = {
                "winner": "Invalid",
                "confidence": 0,
                "reason": last_error or "unknown error",
                "key_difference": "",
            }

        winner = parsed.get("winner", "Invalid")
        out = {
            "id": row.get("id"),
            "comparison": row.get("comparison"),
            "judge_model": getattr(chat_mod, "MODEL_NAME", "qwen3.6-flash"),
            "winner_side": winner,
            "winner_model": mapped_winner(row, winner),
            "confidence": parsed.get("confidence"),
            "reason": parsed.get("reason", ""),
            "key_difference": parsed.get("key_difference", ""),
            "stage2_side": row.get("stage2_side"),
            "base_side": row.get("base_side"),
            "A_model_key": row.get("A_model_key"),
            "B_model_key": row.get("B_model_key"),
            "raw_response": raw_content,
        }
        new_outputs.append(out)
        write_jsonl(out_path, read_jsonl(out_path) + [out] if out_path.exists() and args.resume else new_outputs)
        if args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

    if not args.resume:
        write_jsonl(out_path, new_outputs)
    print(f"[qwen36-flash-judge] wrote: {out_path}")


if __name__ == "__main__":
    main()
