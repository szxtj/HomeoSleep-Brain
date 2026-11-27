#!/usr/bin/env python3
"""
Uniform Zero-Context Re-Evaluation across all 4 saved checkpoints (with <think> suppressed)
so Baseline A (Frozen Base) and all LoRA variants are evaluated under 100% identical decoding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.dual_lora import DualLoRAManager
from src.eval import evaluate_suite
from src.probe_model import load_base_model_fp16


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--dataset", default="data/world_dataset.json")
    parser.add_argument("--probe-report", default="results/probe_report.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path(args.results_dir)
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    model, tokenizer, _ = load_base_model_fp16(args.model_id, device=device)
    lora = DualLoRAManager(
        model=model,
        probe_report_path=args.probe_report if Path(args.probe_report).exists() else None,
    )
    lora.set_trainable("none")

    summary_path = results_dir / "all_experiments_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for exp_name in ("baseline_a", "baseline_b", "baseline_c", "ours_full"):
        exp_dir = results_dir / exp_name
        res_path = exp_dir / "final_results.json"
        if not res_path.exists():
            continue
        if exp_name == "baseline_a":
            lora.set_mode("base")
        else:
            ckpt = exp_dir / "slow_lora.pt"
            if not ckpt.exists():
                continue
            lora.load_checkpoint(ckpt, load_fast=False)
            lora.set_mode("slow_only")

        ev = evaluate_suite(model, tokenizer, dataset, device=device, batch_size=args.batch_size)
        row = json.loads(res_path.read_text(encoding="utf-8"))
        row["final_eval"] = ev["summary"]
        res_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        (exp_dir / "final_eval_details.json").write_text(
            json.dumps(ev["details"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary[exp_name] = row
        print(f"[Uniform Re-Eval] {exp_name:10s} -> {json.dumps(ev['summary'])}")

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated uniform summary -> {summary_path}")


if __name__ == "__main__":
    main()
