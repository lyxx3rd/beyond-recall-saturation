#!/usr/bin/env python3
import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


def read_jsonl(path: Path) -> List[Dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def binom_pmf(n: int, k: int) -> float:
    return math.comb(n, k) * (0.5 ** n)


def exact_two_sided_binom_p(n: int, k: int) -> float:
    if n <= 0:
        return 1.0
    observed = binom_pmf(n, k)
    return min(1.0, sum(binom_pmf(n, i) for i in range(n + 1) if binom_pmf(n, i) <= observed + 1e-15))


def wilson_interval(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return [None, None]
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize(rows: List[Dict]) -> Dict:
    counts = Counter(row.get("winner_model", "invalid") for row in rows)
    stage2_win = counts.get("stage2", 0)
    base_win = counts.get("base", 0)
    tie = counts.get("tie", 0)
    invalid = counts.get("invalid", 0) + counts.get("unknown", 0)
    non_tie = stage2_win + base_win
    total = len(rows)
    p_value = exact_two_sided_binom_p(non_tie, stage2_win)
    ci_low, ci_high = wilson_interval(stage2_win, non_tie)
    return {
        "total": total,
        "stage2_win": stage2_win,
        "base_win": base_win,
        "tie": tie,
        "invalid_or_unknown": invalid,
        "stage2_win_rate_all": stage2_win / total if total else None,
        "stage2_win_rate_excluding_ties": stage2_win / non_tie if non_tie else None,
        "tie_rate": tie / total if total else None,
        "non_tie_n": non_tie,
        "sign_test": {
            "null": "P(stage2 win | non-tie) = 0.5",
            "two_sided_exact_p": p_value,
            "stage2_win_rate_95ci_wilson": [ci_low, ci_high],
        },
        "side_bias_check": dict(Counter(row.get("winner_side", "Invalid") for row in rows)),
        "stage2_assignment_check": dict(Counter(row.get("stage2_side", "unknown") for row in rows)),
    }


def print_summary(summary: Dict) -> None:
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print()
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\small")
    print(r"\begin{tabular}{lrrrrr}")
    print(r"\toprule")
    print(r"Comparison & Stage2 Win & Tie & Stage2 Lose & Win Rate & $p$ \\")
    print(r"\midrule")
    win_rate = summary["stage2_win_rate_excluding_ties"]
    p_value = summary["sign_test"]["two_sided_exact_p"]
    print(
        "4B Stage2 vs 4B Base"
        f" & {summary['stage2_win']}"
        f" & {summary['tie']}"
        f" & {summary['base_win']}"
        f" & {win_rate:.3f}"
        f" & {p_value:.4g}"
        r" \\"
    )
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\caption{LLM-based pairwise preference evaluation on real user queries. Win rate excludes ties.}")
    print(r"\label{tab:online-ab-llm-preference}")
    print(r"\end{table}")


def parse_args():
    parser = argparse.ArgumentParser(description="Restore model winners and run sign-test statistics for online AB judgments.")
    parser.add_argument("--judgment-jsonl", default=os.environ.get("RESTRICTED_AB_JUDGMENT_FILE", ""))
    parser.add_argument("--output-json", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = read_jsonl(Path(args.judgment_jsonl))
    summary = summarize(rows)
    if args.output_json:
        write_json(Path(args.output_json), summary)
    print_summary(summary)


if __name__ == "__main__":
    main()
