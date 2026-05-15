#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
from typing import Dict, List


def read_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def resolve_max_round_best_metric(selector: Dict) -> Dict:
    summary = read_json(selector["summary_json"])
    rounds = summary.get("rounds", [])
    if not rounds:
        raise ValueError(f"no rounds in {selector['summary_json']}")
    best = max(rounds, key=lambda row: float(row.get("best_metric", float("-inf"))))
    adapter_path = best.get("best_checkpoint") or best.get("best_model_checkpoint")
    if not adapter_path:
        raise ValueError(f"best round has no checkpoint in {selector['summary_json']}")
    return {
        "adapter_path": adapter_path,
        "selector_info": {
            "type": selector["type"],
            "round": best.get("round"),
            "best_metric": best.get("best_metric"),
            "best_global_step": best.get("best_global_step"),
            "summary_json": selector["summary_json"],
        },
    }


def parse_json_line(line: str):
    start = line.find("{")
    if start < 0:
        return None
    try:
        return json.loads(line[start:])
    except json.JSONDecodeError:
        return None


def resolve_max_early_stopping_best_metric(selector: Dict) -> Dict:
    best = None
    with open(selector["log_path"], "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            obj = parse_json_line(line)
            if not obj or "early_stopping" not in obj:
                continue
            item = obj["early_stopping"]
            if "best_checkpoint" not in item:
                continue
            if best is None or float(item.get("best_metric", float("-inf"))) > float(best.get("best_metric", float("-inf"))):
                best = item
    if best is None:
        raise ValueError(f"no early_stopping best checkpoint found in {selector['log_path']}")
    return {
        "adapter_path": best["best_checkpoint"],
        "selector_info": {
            "type": selector["type"],
            "best_metric": best.get("best_metric"),
            "best_update_step": best.get("best_update_step"),
            "log_path": selector["log_path"],
        },
    }


def resolve_adapter(model: Dict) -> Dict:
    if model.get("adapter_path"):
        return {"adapter_path": model["adapter_path"], "selector_info": {"type": "literal"}}
    selector = model.get("adapter_selector") or {}
    selector_type = selector.get("type")
    if selector_type == "max_round_best_metric":
        return resolve_max_round_best_metric(selector)
    if selector_type == "max_early_stopping_best_metric":
        return resolve_max_early_stopping_best_metric(selector)
    raise ValueError(f"unsupported adapter selector for {model.get('name')}: {selector_type}")


def resolve_manifest(manifest: Dict) -> Dict:
    base_model = manifest["base_model"]
    resolved: List[Dict] = []
    for model in manifest["models"]:
        item = dict(model)
        if model["kind"] == "direct":
            item["eval_model_path"] = model["model_path"]
        elif model["kind"] == "lora":
            adapter = resolve_adapter(model)
            item.update(adapter)
            item["base_model"] = model.get("base_model", base_model)
            item["eval_model_path"] = model["merged_model_path"]
        else:
            raise ValueError(f"unsupported model kind for {model.get('name')}: {model.get('kind')}")
        resolved.append(item)
    return {"base_model": base_model, "models": resolved}


def run_merge(model: Dict, swift_bin: str, cuda_visible_devices: str, dry_run: bool, skip_existing: bool) -> None:
    output_dir = model["merged_model_path"]
    if skip_existing and os.path.isfile(os.path.join(output_dir, "config.json")):
        print(f"[prepare_eval_models] skip existing merged model: {output_dir}", flush=True)
        return
    cmd = [
        swift_bin,
        "export",
        "--model",
        model["base_model"],
        "--adapters",
        model["adapter_path"],
        "--output_dir",
        output_dir,
        "--merge_lora",
        "true",
    ]
    print("[prepare_eval_models] merge " + model["name"], flush=True)
    print("[prepare_eval_models] " + " ".join(cmd), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    subprocess.run(cmd, check=True, env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolve and optionally merge 1A/1B/1C/1D models for standard evaluation.")
    parser.add_argument("--manifest", default="Full_Rerun_3A_3B/ablation_1abcd_0p6b/configs/eval_model_manifest.json")
    parser.add_argument("--resolved-output", default="Full_Rerun_3A_3B/ablation_1abcd_0p6b/configs/eval_model_manifest.resolved.json")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--swift-bin", default="swift")
    parser.add_argument("--cuda-visible-devices", default="0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    resolved = resolve_manifest(read_json(args.manifest))
    write_json(args.resolved_output, resolved)
    print(f"[prepare_eval_models] wrote resolved manifest: {args.resolved_output}", flush=True)
    for model in resolved["models"]:
        print(f"[prepare_eval_models] {model['name']}: {model['eval_model_path']}", flush=True)
        if model.get("adapter_path"):
            print(f"[prepare_eval_models]   adapter: {model['adapter_path']}", flush=True)
            print(f"[prepare_eval_models]   selector: {model.get('selector_info', {})}", flush=True)
    if args.merge:
        for model in resolved["models"]:
            if model["kind"] == "lora":
                run_merge(model, args.swift_bin, args.cuda_visible_devices, args.dry_run, args.skip_existing)


if __name__ == "__main__":
    main()
