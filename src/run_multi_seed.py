#!/usr/bin/env python3
"""
HomeoSleep-Brain v1.0 Release — Multi-Seed Statistical Verification Runner.

Runs independent random seeds (e.g. `137` and `2026`, complementing completed `seed=42`)
in isolated subprocesses to guarantee clean GPU VRAM release between models:
  1. Core Exp 2: Qwen3.5 Native Layer Ablation (`Qwen/Qwen3.5-0.8B` fp16, `ablation_all`)
  2. Core Exp 1: v0.3 Bad-Init Meta-Homeostatic RSI Stress Test (`Qwen/Qwen3.5-2B` 4-bit, `v3_compare`)

Every sub-experiment checkpoints to `<output_root>/seed_<S>/<exp_name>/` and is
automatically skipped on `--resume` if `final_results.json` already exists.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def run_stage(cmd: list[str], label: str) -> None:
    print(f"\n{'=' * 78}\n[Multi-Seed Runner] START {label}\nCMD: {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    proc = subprocess.run(cmd, env=env)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage failed ({label}) with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"[Multi-Seed Runner] DONE  {label} in {elapsed / 60:.2f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HomeoSleep-Brain Multi-Seed Runner (v1.0 Release)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[137, 2026])
    parser.add_argument("--output-root", default="results/release_v1")
    parser.add_argument("--dataset", default="data/world_dataset_v2.json")
    parser.add_argument("--probe-2b", default="results/v2/probe_report.json")
    parser.add_argument("--probe-08b", default="results/probe_report.json")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--only", choices=["all", "ablation", "v3"], default="all")
    args = parser.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, Path, list[str]]] = []
    for seed in args.seeds:
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        if args.only in ("all", "ablation"):
            for exp_name in ("ablation_deltanet", "ablation_mlp"):
                done_file = seed_dir / exp_name / "final_results.json"
                cmd = [
                    sys.executable, "src/homeo_sleep.py",
                    "--experiment", exp_name,
                    "--model_id", "Qwen/Qwen3.5-0.8B",
                    "--no-4bit",
                    "--dataset", args.dataset,
                    "--probe-report", args.probe_08b,
                    "--output-dir", str(seed_dir),
                    "--max-sleep-cycles", "5",
                    "--skip-mid-eval",
                    "--seed", str(seed),
                ]
                if args.resume:
                    cmd.append("--resume")
                tasks.append((f"seed={seed} | {exp_name} (0.8B fp16)", done_file, cmd))

        if args.only in ("all", "v3"):
            for exp_name in ("control_static_bad", "ours_v3_meta_bad"):
                done_file = seed_dir / exp_name / "final_results.json"
                cmd = [
                    sys.executable, "src/homeo_sleep.py",
                    "--experiment", exp_name,
                    "--model_id", "Qwen/Qwen3.5-2B",
                    "--load-in-4bit",
                    "--dataset", args.dataset,
                    "--probe-report", args.probe_2b,
                    "--output-dir", str(seed_dir),
                    "--max-sleep-cycles", "6",
                    "--skip-mid-eval",
                    "--seed", str(seed),
                ]
                if args.resume:
                    cmd.append("--resume")
                tasks.append((f"seed={seed} | {exp_name} (2B 4-bit)", done_file, cmd))

    total = len(tasks)
    t_all = time.time()
    for idx, (label, done_file, cmd) in enumerate(tasks, start=1):
        if args.resume and done_file.exists():
            print(f"[{idx}/{total}] SKIP already finished: {label} ({done_file})", flush=True)
            continue
        run_stage(cmd, f"[{idx}/{total}] {label}")

    print(f"\n[Multi-Seed Runner] ALL {total} STAGES COMPLETED in {(time.time() - t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
