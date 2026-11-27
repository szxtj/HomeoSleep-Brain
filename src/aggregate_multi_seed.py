#!/usr/bin/env python3
"""
HomeoSleep-Brain v1.0 Release — Multi-Seed Statistical Aggregator & Error-Bar Plotter.

Aggregates 3 independent random seeds (default: `42, 137, 2026`, automatically mapping
seed=42 to existing `results/v3/` and `results/v2/` unless overridden under `results/release_v1/seed_42/`):
  1. Core Experiment 1 (v0.3 Bad-Init Meta-Homeostatic RSI, Qwen/Qwen3.5-2B 4-bit NF4):
     - Control Static Bad vs Ours v0.3 Meta-HomeoSleep
     - Metrics: Direct Recall, Cross-Domain, Retention MCQ, incomplete_cot_chain %, final phi_T
  2. Core Experiment 2 (Qwen3.5 Native Layer Ablation, Qwen/Qwen3.5-0.8B fp16):
     - DeltaNet-only (`linear_attn`) vs MLP-only (`mlp`)
     - Metrics: Direct Recall, Retention MCQ, Cross-Domain, Wake Surprise Drop %

Writes:
  - `results/release_v1/multi_seed_summary.json`
  - `assets/multi_seed_errorbars.png`
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _mean_std(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "values": []}
    mean = sum(vals) / n
    # Sample std (ddof=1) when n >= 2, else 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean, 2),
        "std": round(math.sqrt(var), 2),
        "values": [round(v, 4) for v in vals],
    }


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _resolve_exp_dir(results_root: Path, release_dir: Path, seed: int, exp_name: str) -> Path:
    candidate = release_dir / f"seed_{seed}" / exp_name
    if (candidate / "final_results.json").exists():
        return candidate
    if seed == 42:
        if exp_name in ("control_static_bad", "ours_v3_meta_bad"):
            return results_root / "v3" / exp_name
        if exp_name in ("ablation_deltanet", "ablation_mlp"):
            return results_root / "v2" / exp_name
    return candidate


def _extract_v3_run(exp_dir: Path, seed: int) -> dict[str, Any] | None:
    res = _load_json(exp_dir / "final_results.json")
    if not res:
        return None
    ev = res["final_eval"]
    dreams = _load_jsonl(exp_dir / "dreams.jsonl")
    n_dreams = len(dreams)
    n_inc = sum(1 for d in dreams if not d.get("accepted") and "incomplete_cot" in str(d.get("conflict_reason", "")))
    n_acc = sum(1 for d in dreams if d.get("accepted"))
    phi_t = res.get("meta_homeostasis", {}).get("final_phi", {})
    return {
        "seed": seed,
        "direct_recall_pct": float(ev["direct_recall"]["accuracy_pct"]),
        "cross_domain_pct": float(ev["cross_domain"]["accuracy_pct"]),
        "retention_mcq_pct": float(ev["retention"]["accuracy_pct"]),
        "sleep_cycles": int(res.get("sleep_cycles", 0)),
        "dream_candidates": n_dreams,
        "dream_accepted": n_acc,
        "incomplete_cot_count": n_inc,
        "incomplete_cot_pct": round(100.0 * n_inc / max(n_dreams, 1), 2),
        "final_phi": phi_t,
        "peak_vram_gb": float(res.get("peak_vram_gb", 0.0)),
    }


def _extract_ablation_run(exp_dir: Path, seed: int) -> dict[str, Any] | None:
    res = _load_json(exp_dir / "final_results.json")
    if not res:
        return None
    ev = res["final_eval"]
    wa = res.get("wake_absorption", {})
    return {
        "seed": seed,
        "direct_recall_pct": float(ev["direct_recall"]["accuracy_pct"]),
        "cross_domain_pct": float(ev["cross_domain"]["accuracy_pct"]),
        "retention_mcq_pct": float(ev["retention"]["accuracy_pct"]),
        "wake_rel_drop_pct": float(wa.get("mean_relative_drop_pct", 0.0)),
        "sleep_cycles": int(res.get("sleep_cycles", 0)),
    }


def aggregate(root_dir: Path, seeds: list[int]) -> dict[str, Any]:
    results_root = root_dir / "results"
    release_dir = results_root / "release_v1"
    assets_dir = root_dir / "assets"
    release_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Core Exp 1: v0.3 Bad-Init Meta-Homeostatic RSI
    v3_groups: dict[str, Any] = {}
    for exp_name in ("control_static_bad", "ours_v3_meta_bad"):
        runs = []
        for s in seeds:
            rec = _extract_v3_run(_resolve_exp_dir(results_root, release_dir, s, exp_name), s)
            if rec:
                runs.append(rec)
        v3_groups[exp_name] = {
            "seeds_completed": [r["seed"] for r in runs],
            "per_seed": runs,
            "stats": {
                "direct_recall_pct": _mean_std([r["direct_recall_pct"] for r in runs]),
                "cross_domain_pct": _mean_std([r["cross_domain_pct"] for r in runs]),
                "retention_mcq_pct": _mean_std([r["retention_mcq_pct"] for r in runs]),
                "incomplete_cot_pct": _mean_std([r["incomplete_cot_pct"] for r in runs]),
                "sleep_cycles": _mean_std([float(r["sleep_cycles"]) for r in runs]),
                "final_phi": {
                    k: _mean_std([float(r["final_phi"][k]) for r in runs if k in r["final_phi"]])
                    for k in ("theta_fatigue", "lambda_kl", "nrem_epochs", "t_dream")
                },
            },
        }

    # Core Exp 2: Qwen3.5 Native Layer Ablation
    abl_groups: dict[str, Any] = {}
    for exp_name in ("ablation_deltanet", "ablation_mlp"):
        runs = []
        for s in seeds:
            rec = _extract_ablation_run(_resolve_exp_dir(results_root, release_dir, s, exp_name), s)
            if rec:
                runs.append(rec)
        abl_groups[exp_name] = {
            "seeds_completed": [r["seed"] for r in runs],
            "per_seed": runs,
            "stats": {
                "direct_recall_pct": _mean_std([r["direct_recall_pct"] for r in runs]),
                "cross_domain_pct": _mean_std([r["cross_domain_pct"] for r in runs]),
                "retention_mcq_pct": _mean_std([r["retention_mcq_pct"] for r in runs]),
                "wake_rel_drop_pct": _mean_std([r["wake_rel_drop_pct"] for r in runs]),
            },
        }

    summary = {
        "requested_seeds": seeds,
        "core_exp1_v3_meta_rsi_2b": v3_groups,
        "core_exp2_layer_ablation_08b": abl_groups,
    }
    out_json = release_dir / "multi_seed_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot publication-grade side-by-side error-bar summary
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Panel A: Core Exp 1 (v0.3 Bad-Init Meta-RSI, 2B 4-bit)
    c_st = v3_groups["control_static_bad"]["stats"]
    m_st = v3_groups["ours_v3_meta_bad"]["stats"]
    n1 = min(c_st["direct_recall_pct"]["n"], m_st["direct_recall_pct"]["n"])
    if n1 > 0:
        cats1 = ["Direct Recall\n(70 Q)", "Cross-Domain\n(35 Q)", "Retention MCQ\n(50 Q)"]
        keys1 = ["direct_recall_pct", "cross_domain_pct", "retention_mcq_pct"]
        x1 = [0, 1, 2]
        w = 0.34
        c_means = [c_st[k]["mean"] for k in keys1]
        c_stds = [c_st[k]["std"] for k in keys1]
        m_means = [m_st[k]["mean"] for k in keys1]
        m_stds = [m_st[k]["std"] for k in keys1]

        axes[0].bar([i - w / 2 for i in x1], c_means, yerr=c_stds, capsize=5, width=w,
                    color="#ef4444", alpha=0.88, error_kw={"elinewidth": 1.6, "ecolor": "#7f1d1d"},
                    label=f"Control Static Bad (n={n1})")
        axes[0].bar([i + w / 2 for i in x1], m_means, yerr=m_stds, capsize=5, width=w,
                    color="#7c3aed", alpha=0.95, error_kw={"elinewidth": 1.6, "ecolor": "#3b0764"},
                    label=f"Ours v0.3 Meta-HomeoSleep (n={n1})")
        for i in range(3):
            axes[0].text(i - w / 2, c_means[i] + c_stds[i] + 1.8, f"{c_means[i]:.1f}±{c_stds[i]:.1f}",
                         ha="center", fontsize=8.1, fontweight="bold", color="#b91c1c")
            axes[0].text(i + w / 2, m_means[i] + m_stds[i] + 1.8, f"{m_means[i]:.1f}±{m_stds[i]:.1f}",
                         ha="center", fontsize=8.1, fontweight="bold", color="#5b21b6")
        axes[0].set_xticks(x1)
        axes[0].set_xticklabels(cats1, fontsize=9.2)
        axes[0].set_ylim(0, 108)
        axes[0].set_ylabel("Zero-Context Accuracy (%)")
        axes[0].set_title(f"Exp 1: Bad-Init Meta-Homeostatic RSI (2B 4-bit, {n1}-Seed Mean ± SD)")
        axes[0].grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8.2, loc="upper left")

    # Panel B: Core Exp 2 (Qwen3.5 Layer Ablation, 0.8B fp16)
    dn_st = abl_groups["ablation_deltanet"]["stats"]
    ml_st = abl_groups["ablation_mlp"]["stats"]
    n2 = min(dn_st["direct_recall_pct"]["n"], ml_st["direct_recall_pct"]["n"])
    if n2 > 0:
        cats2 = ["Direct Recall\n(70 Q)", "Retention MCQ\n(50 Q)"]
        keys2 = ["direct_recall_pct", "retention_mcq_pct"]
        x2 = [0, 1]
        w2 = 0.32
        dn_means = [dn_st[k]["mean"] for k in keys2]
        dn_stds = [dn_st[k]["std"] for k in keys2]
        ml_means = [ml_st[k]["mean"] for k in keys2]
        ml_stds = [ml_st[k]["std"] for k in keys2]

        axes[1].bar([i - w2 / 2 for i in x2], dn_means, yerr=dn_stds, capsize=5, width=w2,
                    color="#06b6d4", alpha=0.92, error_kw={"elinewidth": 1.6, "ecolor": "#164e63"},
                    label=f"DeltaNet-only Fast-LoRA (90L, 4.43M, n={n2})")
        axes[1].bar([i + w2 / 2 for i in x2], ml_means, yerr=ml_stds, capsize=5, width=w2,
                    color="#f97316", alpha=0.88, error_kw={"elinewidth": 1.6, "ecolor": "#7c2d12"},
                    label=f"MLP-only Fast-LoRA (72L, 5.31M, n={n2})")
        for i in range(2):
            axes[1].text(i - w2 / 2, dn_means[i] + dn_stds[i] + 1.8, f"{dn_means[i]:.1f}±{dn_stds[i]:.1f}",
                         ha="center", fontsize=8.4, fontweight="bold", color="#0e7490")
            axes[1].text(i + w2 / 2, ml_means[i] + ml_stds[i] + 1.8, f"{ml_means[i]:.1f}±{ml_stds[i]:.1f}",
                         ha="center", fontsize=8.4, fontweight="bold", color="#c2410c")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(cats2, fontsize=9.2)
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("Zero-Context Accuracy (%)")
        axes[1].set_title(f"Exp 2: Qwen3.5 Layer Ablation — DeltaNet vs MLP (0.8B fp16, {n2}-Seed)")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "HomeoSleep-Brain v1.0 Release: Multi-Seed Statistical Verification (mean ± std across independent seeds)",
        fontsize=11.8, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = assets_dir / "multi_seed_errorbars.png"
    plt.savefig(out_png)
    plt.close()
    print(f"Saved multi-seed summary -> {out_json}")
    print(f"Saved error-bar chart   -> {out_png}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate HomeoSleep-Brain multi-seed results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    args = parser.parse_args()
    aggregate(Path(__file__).resolve().parent.parent, args.seeds)


if __name__ == "__main__":
    main()
