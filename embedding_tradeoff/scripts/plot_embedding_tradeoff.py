import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


MODEL_STYLES = {
    "qwen3_embedding_0_6b": {
        "label": "Qwen3-Embedding-0.6B",
        "color": "#2f6fbb",
        "marker": "o",
        "linestyle": "-",
    },
    "qwen3_embedding_4b": {
        "label": "Qwen3-Embedding-4B",
        "color": "#c44e52",
        "marker": "s",
        "linestyle": "-",
    },
}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_plot_csv(path: Path, dataset: str, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "model_slug", "model_name", "k", "recall"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"dataset": dataset, **row})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot embedding Recall@K curves.")
    parser.add_argument("--experiment-dir", default="Full_Rerun_3A_3B")
    parser.add_argument("--split", default="test")
    parser.add_argument("--datasets", default="STARD,CSAID")
    parser.add_argument("--models", default="qwen3_embedding_0_6b,qwen3_embedding_4b")
    parser.add_argument("--k-values", default="all", help='Comma-separated K values, or "all" for 0..max_k.')
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import matplotlib.pyplot as plt

    exp_dir = Path(args.experiment_dir)
    reports_dir = exp_dir / "embedding_tradeoff" / "reports"
    figures_dir = exp_dir / "embedding_tradeoff" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    datasets = [item.strip().upper() for item in args.datasets.split(",") if item.strip()]
    model_slugs = [item.strip() for item in args.models.split(",") if item.strip()]

    for dataset in datasets:
        plt.figure(figsize=(7.2, 4.4))
        csv_rows = []
        k_values = None
        for slug in model_slugs:
            report_path = reports_dir / slug / f"{dataset}_{args.split}_recall.json"
            report = load_json(report_path)
            curve = report["recall_curve"]
            if k_values is None:
                max_k = max(int(k) for k in curve.keys())
                if args.k_values.strip().lower() == "all":
                    k_values = list(range(0, max_k + 1))
                else:
                    k_values = [int(item.strip()) for item in args.k_values.split(",") if item.strip()]
            recalls = [0.0 if k == 0 else curve[str(k)] for k in k_values]
            style = MODEL_STYLES.get(slug, {})
            label = style.get("label", report.get("model_name", slug))
            plt.plot(
                k_values,
                recalls,
                label=label,
                color=style.get("color"),
                marker=None if args.k_values.strip().lower() == "all" else style.get("marker", "o"),
                linestyle=style.get("linestyle", "-"),
                linewidth=2.0,
                markersize=0 if args.k_values.strip().lower() == "all" else 4.5,
            )
            for k, recall in zip(k_values, recalls):
                csv_rows.append(
                    {
                        "model_slug": slug,
                        "model_name": report.get("model_name", slug),
                        "k": k,
                        "recall": recall,
                    }
                )

        plt.title(f"{dataset} Embedding Recall@K")
        plt.xlabel("Top K")
        plt.ylabel("Recall@K")
        plt.xlim(min(k_values), max(k_values))
        plt.ylim(0.0, 1.02)
        plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
        plt.legend(frameon=False)
        plt.tight_layout()
        png_path = figures_dir / f"{dataset}_{args.split}_embedding_recall.png"
        pdf_path = figures_dir / f"{dataset}_{args.split}_embedding_recall.pdf"
        plt.savefig(png_path, dpi=args.dpi)
        plt.savefig(pdf_path)
        plt.close()
        write_plot_csv(figures_dir / f"{dataset}_{args.split}_embedding_recall_points.csv", dataset, csv_rows)
        print(f"[plot] {png_path}")


if __name__ == "__main__":
    main()
