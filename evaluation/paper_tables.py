#!/usr/bin/env python3
"""Print paper-facing result tables from the released aggregate JSON files."""

from __future__ import annotations

import json
from pathlib import Path


DATASETS = ("EVAL", "STARD", "CSAID")
METRICS = ("MRR", "NDCG", "Recall@10", "Recall@20", "Recall@30")

TABLES = {
    "Table II: 0.6B Negative-Mining Ablation": (
        Path("evaluation/reports/paper_named/table_ii_negative_mining_ablation"),
        (
            "Base_Reranker",
            "Embedding-mined",
            "Self-Mined",
            "Epoch-dynamic",
            "Online-dynamic",
        ),
    ),
    "Table III: Sequential Stage Progression": (
        Path("evaluation/reports/paper_named/table_iii_sequential_stage_progression"),
        (
            "Base_Reranker",
            "Stage1",
            "Stage2",
            "Stage3_epoch-dynamic",
            "Stage3_online-dynamic",
        ),
    ),
    "Table IV: 4B Scaling": (
        Path("evaluation/reports/paper_named/table_iv_4b_scaling"),
        (
            "0.6B_Stage2",
            "4B_Base",
            "4B_Stage2",
        ),
    ),
}

DISPLAY_NAME = {
    "Base_Reranker": "Base Reranker",
    "Stage3_epoch-dynamic": "Stage3 (epoch-dynamic)",
    "Stage3_online-dynamic": "Stage3 (online dynamic)",
    "0.6B_Stage2": "0.6B Stage2",
    "4B_Base": "4B Base",
    "4B_Stage2": "4B Stage2",
}


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value: float) -> str:
    return f"{value:.4f}"


def print_metric_table(root: Path, title: str, rel_dir: Path, rows: tuple[str, ...]) -> None:
    print(f"\n## {title}")
    header = ["Model"]
    for dataset in DATASETS:
        for metric in METRICS:
            header.append(f"{dataset} {metric}")
    print(" | ".join(header))
    print(" | ".join(["---"] * len(header)))

    for row in rows:
        data = load_json(root / rel_dir / f"{row}.json")
        cells = [DISPLAY_NAME.get(row, row)]
        for dataset in DATASETS:
            metrics = data["datasets"][dataset]["metrics"]
            cells.extend(fmt(metrics[metric]) for metric in METRICS)
        print(" | ".join(cells))


def print_ab_table(root: Path) -> None:
    path = root / "evaluation/reports/paper_named/table_v_online_ab/4B_Stage2_vs_4B_Base_summary.json"
    data = load_json(path)
    ci_low, ci_high = data["sign_test"]["stage2_win_rate_95ci_wilson"]

    print("\n## Table V: Online A/B Preference")
    print("Comparison | N | Stage2 wins | Base wins | Ties | Win rate excl. ties | p-value | Wilson 95% CI")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---: | ---")
    print(
        "4B Stage2 vs 4B Base"
        f" | {data['total']}"
        f" | {data['stage2_win']}"
        f" | {data['base_win']}"
        f" | {data['tie']}"
        f" | {data['stage2_win_rate_excluding_ties']:.4f}"
        f" | {data['sign_test']['two_sided_exact_p']:.3e}"
        f" | [{ci_low:.4f}, {ci_high:.4f}]"
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    for title, (rel_dir, rows) in TABLES.items():
        print_metric_table(root, title, rel_dir, rows)
    print_ab_table(root)


if __name__ == "__main__":
    main()
