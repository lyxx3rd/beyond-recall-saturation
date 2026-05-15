import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def latest_trainer_state(output_dir: Path) -> Optional[Dict[str, Any]]:
    states = list(output_dir.rglob("trainer_state.json"))
    if not states:
        return None
    state_path = max(states, key=lambda p: p.stat().st_mtime)
    state = load_json(state_path)
    if state is not None:
        state["_path"] = str(state_path)
    return state


def metric_block(eval_report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not eval_report:
        return {}
    return {
        "num_samples": eval_report.get("num_samples"),
        "embedding_recall_miss": eval_report.get("embedding_recall_miss"),
        "metrics": eval_report.get("metrics", {}),
        "lora_path": eval_report.get("lora_path", ""),
        "enable_lora": eval_report.get("enable_lora", False),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize a Stage3-A tiny loop run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    report_dir = run_dir / "reports"
    output_root = run_dir / "output"
    summary = {
        "run_dir": str(run_dir),
        "config": load_json(run_dir / "run_config.json") or {},
        "tiny_split": load_json(report_dir / "tiny_split_report.json") or {},
        "initial_eval": metric_block(load_json(report_dir / "initial_eval.json")),
        "rounds": [],
    }

    previous_ndcg = summary["initial_eval"].get("metrics", {}).get("NDCG")
    for round_idx in range(args.rounds):
        round_name = f"round{round_idx}"
        mine_report = load_json(report_dir / f"{round_name}_mine_report.json")
        eval_report = load_json(report_dir / f"{round_name}_eval.json")
        state = latest_trainer_state(output_root / round_name)
        best_checkpoint = read_text(report_dir / f"{round_name}_best_checkpoint.txt")
        best_checkpoint_meta = load_json(report_dir / f"{round_name}_best_checkpoint.json") or {}
        metrics = metric_block(eval_report)
        current_ndcg = metrics.get("metrics", {}).get("NDCG")
        delta_ndcg = None
        if previous_ndcg is not None and current_ndcg is not None:
            delta_ndcg = current_ndcg - previous_ndcg
        if current_ndcg is not None:
            previous_ndcg = current_ndcg

        summary["rounds"].append(
            {
                "round": round_idx,
                "best_checkpoint": best_checkpoint,
                "best_model_checkpoint": best_checkpoint_meta.get("best_model_checkpoint")
                or (state or {}).get("best_model_checkpoint")
                or best_checkpoint,
                "best_metric": best_checkpoint_meta.get("best_metric") or (state or {}).get("best_metric"),
                "best_global_step": best_checkpoint_meta.get("best_global_step")
                or (state or {}).get("best_global_step"),
                "mining": {
                    "num_kept_queries": (mine_report or {}).get("num_kept_queries"),
                    "num_skipped_queries": (mine_report or {}).get("num_skipped_queries"),
                    "num_recall_hit": (mine_report or {}).get("num_recall_hit"),
                    "num_recall_miss": (mine_report or {}).get("num_recall_miss"),
                    "last_pos": (mine_report or {}).get("last_pos", {}),
                    "negatives": (mine_report or {}).get("negatives", {}),
                    "config": (mine_report or {}).get("config", {}),
                },
                "training": {
                    "best_global_step": (state or {}).get("best_global_step"),
                    "best_metric": (state or {}).get("best_metric"),
                    "best_model_checkpoint": (state or {}).get("best_model_checkpoint"),
                    "global_step": (state or {}).get("global_step"),
                    "trainer_state_path": (state or {}).get("_path"),
                },
                "external_eval": metrics,
                "delta_ndcg_vs_previous_eval": delta_ndcg,
            }
        )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
