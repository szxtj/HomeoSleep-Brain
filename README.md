# HomeoSleep-Brain

Parametric continual learning for `Qwen/Qwen3.5` without RAG: homeostatic sleep scheduling, 2-step CoT cross-domain consolidation, Gated DeltaNet fast-weight partitioning, and interoceptive hyperparameter adaptation.

[English](./README.md) | [简体中文](./README_CN.md)

<p align="center">
  <img src="assets/multi_seed_errorbars.png" alt="3-seed experimental summary" width="96%" />
</p>

## Overview

Most LLM memory setups either rely on external retrieval (RAG / long context) or fine-tune continuously and suffer catastrophic forgetting. This repository implements a dual-weight continual learning loop that runs on a single free Google Colab T4 GPU (~3.2 GB peak VRAM for `Qwen/Qwen3.5-2B` in 4-bit NF4 + `fp16`):

- **Fast/Slow LoRA partitioning:** Short-term episodic updates are written to `Fast-LoRA` mounted exclusively on Qwen3.5's 90 `linear_attn` (Gated DeltaNet) layers, while long-term consolidation targets `Slow-LoRA` across the language backbone (`all_backbone`, 186 layers).
- **Homeostatic sleep trigger:** Sleep is triggered by internal cognitive fatigue (fast-weight norm saturation, running surprise EMA, and gradient conflict) rather than a fixed step interval.
- **NREM + 2-step CoT REM consolidation:** NREM distills `slow+fast` (teacher, `no_grad`) into `slow_only` (student) using a single loaded base model with anchor KL regularization, then resets `Fast-LoRA` to zero. REM pairs already-consolidated facts by unsupervised lexical overlap, generates a 4-line causal chain, and filters candidates with a bridge continuity check and two independent backward-faithfulness checks.
- **Meta-homeostatic adaptation (v0.3):** After each sleep cycle, a PD-damped controller updates four sleep/plasticity parameters—fatigue threshold $\theta_{\text{fatigue}}$, anchor KL weight $\lambda_{\text{KL}}$, NREM epochs $N_{\text{nrem}}$, and REM sampling temperature $T_{\text{dream}}$—using only internal post-sleep signals, without accessing the test set.

---

## Results

All benchmarks enforce zero-context evaluation (no retrieval, no conversation history). General capability retention is scored via 4-choice MCQ forward log-likelihood on 50 general-knowledge questions verified to have zero overlap with the 40 NREM anchor samples, avoiding generative formatting bias.

### 1. Meta-Homeostatic Adaptation from Poor Initial Parameters (3 Seeds: `42, 137, 2026`)

Both variants use the same `Qwen/Qwen3.5-2B` (4-bit NF4) architecture (`Fast-LoRA = deltanet_only`, `Slow-LoRA = all_backbone`) and start from the same deliberately poor initial parameters $\phi_0 = (\theta_{\text{fatigue}}=0.85,\; \lambda_{\text{KL}}=0.05,\; N_{\text{nrem}}=4,\; T_{\text{dream}}=1.05)$ on a 130-step bursty stream (`max_sleep_cycles = 6`).

| Method (`Qwen/Qwen3.5-2B` 4-bit, `n=3`) | Direct Recall (70 Q) | Cross-Domain (35 Q) | Retention MCQ (50 Q) | Incomplete CoT | Final $\phi_T = (\theta,\; \lambda_{\text{KL}},\; N_{\text{nrem}},\; T_{\text{dream}})$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Static control (fixed $\phi_0$) | 60.00 ± 8.92% | 27.62 ± 4.36% | 81.33 ± 3.06% | 8.80 ± 4.88% | (0.85, 0.05, 4.0, 1.05) |
| Meta-HomeoSleep (v0.3) | **69.52 ± 3.60%** | **38.10 ± 3.30%** | **81.33 ± 6.11%** | **4.63 ± 4.24%** | (0.74±0.03, 0.08±0.06, 7.33±1.15, 0.51±0.14) |
| Difference | +9.52 pp | +10.48 pp | 0.00 pp | -4.17 pp | — |

<p align="center">
  <img src="assets/meta_phi_evolution.png" alt="Physiological parameter trajectories across sleep cycles" width="90%" />
</p>

Across all three seeds, Meta-HomeoSleep outperforms the static control on both Direct Recall and Cross-Domain reasoning while keeping Retention MCQ at parity (81.33%). On `seed=42` and `seed=2026`, Cross-Domain accuracy reaches 40.00% (14/35).

### 2. Qwen3.5 Layer Ablation: Gated DeltaNet vs. MLP Fast-LoRA (3 Seeds: `42, 137, 2026`)

To test where fast episodic weights fit best in Qwen3.5's hybrid architecture, we mount `Fast-LoRA` exclusively on either `linear_attn` (Gated DeltaNet) or `mlp` layers while holding `Slow-LoRA` (`all_backbone`) and the 5-sleep budget fixed (`Qwen/Qwen3.5-0.8B`, `fp16`):

| Fast-LoRA Target (`Qwen/Qwen3.5-0.8B` fp16, `n=3`) | Fast Layers / Params | Wake Surprise Drop | Direct Recall (70 Q) | Retention MCQ (50 Q) |
| :--- | :---: | :---: | :---: | :---: |
| `deltanet_only` (`linear_attn`) | 90 / 4.43M | 96.05 ± 0.17% | **68.57 ± 4.29%** | **63.33 ± 12.22%** |
| `mlp_only` (`mlp`) | 72 / 5.31M | 99.14 ± 0.14% | 64.28 ± 7.96% | 62.00 ± 5.29% |

<p align="center">
  <img src="assets/deltanet_vs_mlp_ablation.png" alt="DeltaNet vs MLP Fast-LoRA ablation" width="90%" />
</p>

Using 16.5% fewer fast-weight parameters than `mlp_only`, `deltanet_only` achieves higher 3-seed mean Direct Recall (+4.29 pp) and Retention (+1.33 pp), keeps `FastNorm` lower (~0.65 vs. ~0.98), and roughly halves Direct Recall standard deviation across seeds (4.29% vs. 7.96%; `mlp_only` dropped to 55.71% on `seed=42`).

### 3. Equal-Budget Bursty Stream Allocation (`Qwen/Qwen3.5-2B` 4-bit, `max_sleep_cycles = 5`)

The 130-step stream alternates between two novel bursts (`Steps 1–30` and `91–130`) separated by 60 repeated familiar steps (`Steps 31–90`). Under an equal budget of 5 sleeps (`seed=42`), fixed-interval scheduling spends 2 of 5 cycles (348.75s) during the calm lull on mostly empty buffers, whereas fatigue-driven scheduling stays awake through all 60 calm steps:

| Variant (`max_sleep_cycles = 5`, `seed=42`) | Direct Recall (70 Q) | Cross-Domain (35 Q) | Retention MCQ (50 Q) | Lull Sleeps Wasted |
| :--- | :---: | :---: | :---: | :---: |
| Baseline A (Frozen `Qwen3.5-2B`) | 0.00% | 0.00% | 82.0% | — |
| Baseline B (Naive online LoRA) | 25.71% | 8.57% | 30.0% | — |
| Baseline C (Fixed-schedule Wake+NREM) | 80.00% | 25.71% | 70.0% | 2 / 5 |
| Ours Full (HomeoSleep + 2-step CoT REM) | **82.86%** | **34.29%** | **70.0%** | **0 / 5** |

<p align="center">
  <img src="assets/bursty_stream_sleep_allocation.png" alt="Bursty stream sleep allocation" width="92%" />
</p>

---

## Method

```text
Incoming Stream (130 steps: Burst 1 -> Calm Lull -> Burst 2)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  1. WAKE (Fast-LoRA on 90 Gated DeltaNet layers)                        │
│     • Measure surprise S_t = CE(x_t); update Fast-LoRA if S_t > thresh  │
│     • Fatigue F_t = α·norm_sat(FastLoRA) + β·EMA(S_t) + γ·grad_conflict │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ F_t >= θ_fatigue
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  2. NREM CONSOLIDATION (Slow-LoRA across 186 backbone layers)           │
│     • Single-model teacher (slow+fast, no_grad) -> student (slow_only)  │
│     • KL + CE loss on episodic replay + anchor KL regularization        │
│     • Reset Fast-LoRA weights to 0                                      │
└───────────────────────────────┬─────────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  3. REM DREAMING (2-Step CoT + Dual Filter)                             │
│     • Unsupervised lexical-overlap pairing over consolidated facts      │
│     • 4-line CoT: Step 1 (A->Bridge) -> Step 2 (Bridge->B) -> Q -> A    │
│     • Filter 1: Bridge Continuity (|shared|>=2, S1∩S2∩shared≠∅) + OOV   │
│     • Filter 2: Dual backward faithfulness check (>= 4.0 / 5)           │
│     • Train Slow-LoRA on persistent verified dream pool                 │
└───────────────────────────────┬─────────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  4. WAKE-UP META-UPDATE (Zero Test-Set Access)                          │
│     • Telemetry: under_consolidation, anchor_drift, dream_accept_rate,  │
│       incomplete_cot_rate                                               │
│     • PD-damped update of φ = (θ_fatigue, λ_KL, N_nrem, T_dream)        │
└─────────────────────────────────────────────────────────────────────────┘
```

<p align="center">
  <img src="assets/v3_dream_filter_comparison.png" alt="Dream filter comparison from v0.2 to v0.3" width="84%" />
</p>

---

## Quick Start

### 1. Local Offline Monitor (CPU only)

Precomputed JSON metrics, trajectories, and dream logs for v0.1–v0.3 are included in `results/`. You can inspect all runs locally without a GPU or model weights:

```bash
git clone https://github.com/szxtj/HomeoSleep-Brain.git
cd HomeoSleep-Brain
pip install fastapi uvicorn pydantic
uvicorn dashboard.app:app --host 127.0.0.1 --port 8090
```

Open `http://127.0.0.1:8090` in your browser.

### 2. Run Verification Tests

Runs 6 unit and release-gate tests (anchor/retention zero-overlap check, bursty stream geometry, 1,225-pair bridge continuity audit, 6-cycle meta-homeostasis dry-run, offline dashboard health, and repository path/secret check):

```bash
pip install pytest httpx
PYTHONPATH=. pytest -v
```

### 3. Reproduce on Google Colab (Free T4 GPU)

Open [`notebooks/HomeoSleep_Colab_T4.ipynb`](notebooks/HomeoSleep_Colab_T4.ipynb) in Colab with `Runtime -> Change runtime type -> T4 GPU`. Training uses 4-bit NF4 + `torch.float16` + `GradScaler(init_scale=32.0)` (no `bf16`), peaks around 3.2 GB VRAM, and supports `--resume` checkpointing.

To recompute 3-seed statistics and regenerate `assets/multi_seed_errorbars.png`:

```bash
PYTHONPATH=. python3 src/aggregate_multi_seed.py --seeds 42 137 2026
```

---

## Repository Structure

```text
HomeoSleep-Brain/
├── assets/                          # Summary figures and 3-seed error-bar plots
├── dashboard/app.py                 # Offline-capable FastAPI monitor (v0.1–v0.3)
├── data/
│   ├── generate_world.py            # Synthetic two-domain world & stream generator
│   └── world_dataset_v2.json        # 70 facts, 130-step stream, 50 MCQ retention, 40 anchors
├── notebooks/
│   └── HomeoSleep_Colab_T4.ipynb    # Colab T4 reproduction notebook
├── results/                         # Precomputed JSON metrics, dreams, trajectories, reports
│   ├── v2/                          # Equal-budget 4-way & layer ablation results
│   ├── v3/                          # Meta-homeostatic RSI results (seed 42)
│   └── release_v1/                  # 3-seed runs (42, 137, 2026) & multi_seed_summary.json
├── src/
│   ├── bridge_filter.py             # Bridge continuity & anti-chimera CoT filter
│   ├── dual_lora.py                 # Dual Fast/Slow LoRA wrapper (DeltaNet / MLP / Backbone)
│   ├── eval.py                      # Zero-context QA & 4-choice MCQ log-likelihood evaluator
│   ├── homeo_sleep.py               # Wake / NREM / 2-step CoT REM runner
│   ├── meta_homeostasis.py          # Interoceptive PD-damped meta-controller
│   ├── probe_model.py               # Qwen3.5 module prober & 4-bit loader
│   ├── run_multi_seed.py            # Subprocess-isolated multi-seed runner
│   └── aggregate_multi_seed.py      # Multi-seed mean ± std aggregator and plotter
└── tests/
    ├── test_v3_local.py             # Dream replay, 1,225-pair audit, meta-controller dry-run
    └── test_release_gates.py        # Anchor overlap, stream structure, offline UI, privacy checks
```

---

## Limitations & Planned Work (v0.4)

- **Text-assisted REM reactivation:** Final evaluation is strictly zero-context, but the REM phase still draws from stored consolidated fact texts and switches to `mode="base"` to generate and verify CoT bridges without verifier drift. Moving toward text-free parametric reactivation directly from `Slow-LoRA` is left for v0.4.
- **Residual lexical bridge collisions:** Requiring `len(shared_bridge) >= 2` and $S_1 \cap S_2 \cap \text{shared} \neq \varnothing$ removes the v0.2 `ambient` false positive (`A05×B01`) and rejects 1,189/1,190 (99.92%) non-bridged pairs, leaving one lexical collision (`A31×B18`, which share `{'pulse', 'spirals'}` under different modifiers). Phrase- or unit-level bridge matching is needed to close this edge case.
- **Synthetic benchmark scope:** Experiments use a synthetic dual-domain world (`Vaelor-9` × `Thalassor`) to eliminate pretraining contamination. Evaluating on real temporally evolving corpora and adding active uncertainty-driven querying are next steps.

---

## Related Work

This project builds on complementary learning systems (CLS), linear-recurrent sequence models, and offline sleep-style consolidation for LLMs, including concurrent work such as *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* (Behrouz et al., [arXiv:2606.03979](https://arxiv.org/abs/2606.03979)) and *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* (Lee et al., [arXiv:2605.26099](https://arxiv.org/abs/2605.26099)).

Our implementation differs in four specific aspects: (1) interoception-driven adaptation of all four sleep/plasticity parameters without external task rewards or test-set access; (2) 3-seed layer-level ablation comparing Gated DeltaNet vs. MLP fast weights in `Qwen3.5`; (3) zero-overlap MCQ log-likelihood retention paired with a 130-step bursty stream and bridge-continuity-filtered 2-step CoT dreaming; and (4) single-GPU reproducibility on a free 15 GB Colab T4 (~3.2 GB peak VRAM).

---

## Citation

```bibtex
@misc{homeosleepbrain2026,
  title  = {HomeoSleep-Brain: Parametric Continual Learning via Homeostatic Autonomous Sleep, 2-Step CoT Dreaming, and Meta-Homeostatic Adaptation},
  author = {Justin (szxtj)},
  year   = {2026},
  url    = {https://github.com/szxtj/HomeoSleep-Brain}
}
```

## License

Code and synthetic datasets in this repository are released under the [MIT License](LICENSE). Base model weights (`Qwen/Qwen3.5-*`) are not redistributed here and remain subject to their original upstream license.
