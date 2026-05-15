import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def parse_round_ids(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select best Stage3 LoRA round from fixed dev eval reports.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--round-ids", default="0,1,2,3,4")
    parser.add_argument("--metric", default="NDCG")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    report_dir = run_dir / "reports"
    eval_dir = Path(args.eval_dir)
    metric_name = args.metric

    initial_eval = load_json(report_dir / "initial_eval.json")
    rows = []
    for round_id in parse_round_ids(args.round_ids):
        round_name = f"round{round_id}"
        eval_report = load_json(eval_dir / f"{round_name}_eval.json")
        best_meta = load_json(report_dir / f"{round_name}_best_checkpoint.json")
        best_checkpoint = read_text(report_dir / f"{round_name}_best_checkpoint.txt")
        metrics = eval_report.get("metrics", {})
        rows.append(
            {
                "round": round_id,
                "best_checkpoint": best_checkpoint,
                "best_model_checkpoint": best_meta.get("best_model_checkpoint") or best_checkpoint,
                "train_best_metric": best_meta.get("best_metric"),
                "train_best_global_step": best_meta.get("best_global_step"),
                "num_samples": eval_report.get("num_samples"),
                "embedding_recall_miss": eval_report.get("embedding_recall_miss"),
                "metrics": metrics,
                "selection_metric": metrics.get(metric_name),
                "eval_report": str(eval_dir / f"{round_name}_eval.json"),
            }
        )

    comparable = [row for row in rows if row.get("selection_metric") is not None]
    best = max(comparable, key=lambda row: row["selection_metric"]) if comparable else {}
    initial_metric = (initial_eval.get("metrics") or {}).get(metric_name)
    best_metric = best.get("selection_metric")

    summary = {
        "run_dir": str(run_dir),
        "eval_dir": str(eval_dir),
        "metric": metric_name,
        "initial_eval": {
            "num_samples": initial_eval.get("num_samples"),
            "embedding_recall_miss": initial_eval.get("embedding_recall_miss"),
            "metrics": initial_eval.get("metrics", {}),
        },
        "rounds": rows,
        "best_round": best,
        "best_delta_vs_initial": best_metric - initial_metric
        if best_metric is not None and initial_metric is not None
        else None,
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"metric={metric_name}")
    if initial_metric is not None:
        print(f"initial_{metric_name}={initial_metric:.6f}")
    if best:
        print(
            f"best_round=round{best['round']} {metric_name}={best_metric:.6f} "
            f"checkpoint={best['best_model_checkpoint']}"
        )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
