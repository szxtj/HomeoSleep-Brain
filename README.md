# 🧠 HomeoSleep-Brain

**Zero-RAG Parametric Continual Learning via Homeostatic Autonomous Sleep, 2-Step CoT Cross-Domain Dreaming, and Meta-Homeostatic Self-Calibration (RSI)**

<p align="center">
  <strong>English</strong> | <a href="./README_CN.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/multi_seed_errorbars.png" alt="HomeoSleep-Brain 3-Seed Statistical Verification" width="96%" />
</p>

> **One-Sentence Pitch:** HomeoSleep-Brain enables a quantized LLM (`Qwen/Qwen3.5-2B`, 4-bit NF4, **~3.2 GB peak VRAM on free Google Colab T4**) to absorb streaming facts **purely into weights (zero RAG, zero context injection)**, autonomously decide *when* to sleep under bursty workloads, synthesize multi-hop cross-domain causal bridges during REM dreaming, and **rewrite its own physiological sleep & plasticity hyperparameters** purely from internal interoceptive signals—with zero test-set leakage.

---

## ✨ Key Empirical Findings (3-Seed `mean ± std`)

All evaluations strictly enforce **Zero-Context QA** (no retrieval, no system hints, no history concatenation) and **4-Choice MCQ Forward Log-Likelihood Retention** (`50` general-knowledge questions with **verified `0` overlap** against the `40` NREM anchor samples, eliminating generative formatting bonuses).

### 1. Meta-Homeostatic RSI: Autonomous Self-Rescue from Maladjusted Initial Physiology (3 Seeds: `42, 137, 2026`)

Both groups share the **Bio-Partitioned Qwen3.5-2B (4-bit NF4)** architecture (`Fast-LoRA = deltanet_only` 90 layers / `5.91M` params; `Slow-LoRA = all_backbone` 186 layers / `16.82M` params) and start from the **exact same sabotaged physiological parameters** $\phi_{\text{bad}} = (\theta_{\text{fatigue}}=0.85,\; \lambda_{\text{KL}}=0.05,\; N_{\text{nrem}}=4,\; T_{\text{dream}}=1.05)$ under a 130-step bursty stream (`max_sleep_cycles = 6`).

| Group (`Qwen/Qwen3.5-2B` 4-bit NF4, `n=3` seeds) | Direct Recall (70 Q) | Cross-Domain Held-Out (35 Q) | Retention MCQ Logit (50 Q) | Incomplete CoT Rate | Final Self-Evolved $\phi_T = (\theta,\; \lambda_{\text{KL}},\; N_{\text{nrem}},\; T_{\text{dream}})$ |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Control Static Bad** (locked $\phi_{\text{bad}}$) | `60.00 ± 8.92%` | `27.62 ± 4.36%` | `81.33 ± 3.06%` | `8.80 ± 4.88%` | `(0.85, 0.05, 4.0, 1.05)` *(fixed)* |
| **Ours v0.3 Meta-HomeoSleep** *(0 test-set access)* | **`69.52 ± 3.60%`** | **`38.10 ± 3.30%`** | **`81.33 ± 6.11%`** | **`4.63 ± 4.24%`** | **`(0.74±0.03, 0.08±0.06, 7.33±1.15, 0.51±0.14)`** |
| **Meta-Homeostasis RSI Gain** | **`+9.52 pp`** *(won 3/3 seeds, 2.5× lower SD)* | **`+10.48 pp`** *(+37.9% rel., won 3/3 seeds)* | **`0.00 pp`** *(zero forgetting penalty)* | **`-4.17 pp`** *(11.5× lower than v0.2)* | Autonomously adapts all 4 parameters |

<p align="center">
  <img src="assets/meta_phi_evolution.png" alt="Autonomous Physiological Parameter Evolution" width="90%" />
</p>

- **Zero Test-Set Leakage:** After every sleep cycle, the controller measures only three internal signals—`under_consolidation` (residual CE on the just-consolidated buffer), `anchor_drift` (KL shift on unlabeled general anchors), and `dream_accept_rate` / `incomplete_cot_rate`—and uses PD-damped updates to converge cleanly without oscillation.
- **Peak Single-Seed Performance:** On both `seed=42` and `seed=2026`, `Ours v0.3 Meta-HomeoSleep` reached **`40.00%` Cross-Domain accuracy** (`14/35`, surpassing even the hand-tuned 5-sleep v0.2 run at `34.29%`) while keeping Retention MCQ at `80–88%`.

---

### 2. Qwen3.5 Native Layer Ablation: Gated DeltaNet as a "Digital Hippocampus" (3 Seeds: `42, 137, 2026`)

Qwen3.5 interleaves **Gated DeltaNet (`linear_attn`)** recurrent state layers with standard **MLP** layers. We mounted `Fast-LoRA` exclusively on one layer family while keeping `Slow-LoRA` (`all_backbone`) and the 5-sleep budget identical (`Qwen/Qwen3.5-0.8B`, `fp16`):

| Fast-LoRA Target (`Qwen/Qwen3.5-0.8B` fp16, `n=3`) | Fast Layers / Params | Wake Surprise Drop | Direct Recall (70 Q) | Retention MCQ (50 Q) | Stability Profile |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DeltaNet-only (`linear_attn`)** | **90 layers / `4.43M`** *(-16.5%)* | `96.05 ± 0.17%` | **`68.57 ± 4.29%`** | **`63.33 ± 12.22%`** | Compact `FastNorm (~0.65)`, **~2× lower Direct SD** |
| **MLP-only (`mlp`)** | 72 layers / `5.31M` | `99.14 ± 0.14%` | `64.28 ± 7.96%` | `62.00 ± 5.29%` | Inflated `FastNorm (~0.98)`, single-seed collapse (`55.7%` on seed 42) |

<p align="center">
  <img src="assets/deltanet_vs_mlp_ablation.png" alt="Qwen3.5 DeltaNet vs MLP Layer Ablation" width="90%" />
</p>

> **Insight:** With **16.5% fewer Fast-LoRA parameters**, mounting rapid episodic absorption on Qwen3.5's linear-state **Gated DeltaNet** layers outperforms MLP on both mean Direct Recall (`+4.29 pp`) and mean Retention (`+1.33 pp`) while cutting Direct Recall cross-seed standard deviation nearly in half (`±4.29%` vs `±7.96%`).

---

### 3. Equal-Budget Bursty Stream Allocation (`Qwen/Qwen3.5-2B` 4-bit, `max_sleep_cycles = 5`)

In a realistic **130-step non-uniform stream** (`Burst 1: Steps 1–30` novel shock → `Calm Familiar Lull: Steps 31–90` repeated familiar facts → `Burst 2: Steps 91–130` second novel shock), fixed-schedule sleeping wastes **40% (`2/5`, `348.75s`)** of its budget sleeping on empty/familiar buffers, whereas HomeoSleep stays awake for all 60 calm steps (**`0/5` wasted**) and concentrates every cycle on high-surprise bursts:

| Variant (`max_sleep_cycles = 5`, `seed=42`) | Direct Recall (70 Q) | Cross-Domain (35 Q) | Retention MCQ Logit (50 Q) | Calm-Lull Sleeps Wasted |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline A** (Frozen `Qwen3.5-2B`) | `0.00%` | `0.00%` | `82.0%` *(ceiling)* | — |
| **Baseline B** (Naive Online LoRA) | `25.71%` | `8.57%` | `30.0%` *(-52.0 pp forgetting!)* | — |
| **Baseline C** (Fixed-Schedule Wake+NREM) | `80.00%` | `25.71%` | `70.0%` | **`2 / 5` wasted** |
| **Ours Full** (HomeoSleep + 2-Step CoT REM) | **`82.86%`** | **`34.29%`** *(+8.58 pp)* | **`70.0%`** *(+40 pp vs B)* | **`0 / 5` wasted** |

<p align="center">
  <img src="assets/bursty_stream_sleep_allocation.png" alt="Bursty Stream Equal-Budget Sleep Allocation" width="92%" />
</p>

---

## 🧬 Architecture & Biological Metaphor

HomeoSleep-Brain maps complementary learning systems (CLS) directly onto Qwen3.5's hybrid weights:

```text
Incoming Bursty Stream (130 Steps)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  WAKE PHASE — Digital Hippocampus (Fast-LoRA on 90 Gated DeltaNet L.)  │
│  • Compute Surprise S_t = CE(x_t). If S_t > threshold -> fast update.  │
│  • Track Homeostatic Fatigue:                                           │
│      F_t = α · norm_sat(FastLoRA) + β · EMA(S_t) + γ · grad_conflict   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Trigger autonomously when F_t >= θ_fatigue
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  NREM SLEEP — Teacher→Student Consolidation (Digital Neocortex)         │
│  • Single-copy base model toggles `slow+fast` (no_grad Teacher) vs      │
│    `slow_only` (Student) for KL + CE distillation + Anchor KL Guard.    │
│  • Synaptic Downscaling: reset Fast-LoRA weights -> 0.0000.             │
└───────────────────────────────┬─────────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  REM SLEEP — 2-Step CoT Cross-Domain Dreaming + Dual Anti-Collapse      │
│  • Unsupervised lexical-bridge discovery (ZERO ID alignment / test peek)│
│  • 4-line CoT: Step 1 (A→Bridge) -> Step 2 (Bridge→B) -> Q -> Answer    │
│  • Layer 1 Filter: Bridge Continuity Check (|shared|>=2, S1∩S2∩shared≠∅)│
│                    + Anti-Chimera hallucination guard                   │
│  • Layer 2 Filter: Dual independent backward faithfulness (>= 4.0/5)    │
│  • Persistent Verified Dream Replay Pool trained into Slow-LoRA         │
└───────────────────────────────┬─────────────────────────────────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  WAKE-UP META-HOMEOSTASIS (v0.3 RSI Controller — Zero Test-Set Access)  │
│  • Measure purely internal telemetry: under_consolidation, anchor_drift,│
│    dream_accept_rate, incomplete_cot_rate                               │
│  • Autonomously evolve φ = (θ_fatigue, λ_KL, N_nrem, T_dream) with PD   │
│    damping and safety bounds                                            │
└─────────────────────────────────────────────────────────────────────────┘
```

<p align="center">
  <img src="assets/v3_dream_filter_comparison.png" alt="v0.2 to v0.3 Dream Filter Quality Leap" width="84%" />
</p>

---

## 🚀 Quick Start (3 Steps)

### 1. Launch the Offline Sleep & Meta-Homeostasis Dashboard (30 Seconds, CPU-Only)

All precomputed lightweight JSON logs (`v0.1`, `v0.2`, `v0.3`, and 3-seed summaries) are included in the repository—**no GPU or model weights required** to explore every fatigue curve, $\phi_t$ meta-evolution trajectory, and 2-Step CoT dream log locally:

```bash
git clone https://github.com/szxtj/HomeoSleep-Brain.git
cd HomeoSleep-Brain
pip install fastapi uvicorn pydantic
uvicorn dashboard.app:app --host 127.0.0.1 --port 8090
```
Then open **http://127.0.0.1:8090** in your browser.

### 2. Run the Automated Release-Gate & Bridge-Filter Test Suite (`pytest`)

Verifies zero anchor/retention overlap (`40` vs `50`), 130-step bursty stream geometry, all `1,225` cross-domain bridge pairs (`35/35` true-pair recall, `99.92%` negative rejection, `A05×B01` false positive blocked), 6-cycle Meta-Homeostasis dry-run convergence, and offline dashboard health:

```bash
pip install pytest httpx
PYTHONPATH=. pytest -v
```

### 3. One-Click Reproduction on Free Google Colab T4 GPU

Open [`notebooks/HomeoSleep_Colab_T4.ipynb`](notebooks/HomeoSleep_Colab_T4.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`) and run top-to-bottom. All T4 runs strictly use `4-bit NF4 + torch.float16 + GradScaler(init_scale=32.0)` (no `bf16`), peak at **`~3.2 GB / 14.56 GB VRAM`**, and support `--resume` checkpointing.

To aggregate multi-seed runs locally into `results/release_v1/multi_seed_summary.json` and `assets/multi_seed_errorbars.png`:

```bash
PYTHONPATH=. python3 src/aggregate_multi_seed.py --seeds 42 137 2026
```

---

## 📁 Repository Structure

```text
HomeoSleep-Brain/
├── assets/                          # Publication-grade figures & 3-seed error-bar plots
├── dashboard/
│   └── app.py                       # Offline-capable FastAPI "AI Sleep & Fatigue Monitor" (v0.1–v0.3)
├── data/
│   ├── generate_world.py            # Synthetic two-domain world & bursty stream generator
│   └── world_dataset_v2.json        # 70 facts, 130-step bursty stream, 50 MCQ retention, 40 anchors
├── notebooks/
│   └── HomeoSleep_Colab_T4.ipynb    # Clean one-click Colab free T4 reproduction notebook
├── results/                         # Lightweight JSON metrics, trajectories, dreams & reports (no .pt)
│   ├── v2/                          # v0.2 equal-budget four-way & layer ablation logs + report.md
│   ├── v3/                          # v0.3 Meta-Homeostatic RSI logs + report.md
│   └── release_v1/                  # 3-seed (42, 137, 2026) runs & multi_seed_summary.json
├── src/
│   ├── bridge_filter.py             # Bridge Continuity Check & Anti-Chimera CoT dream filter
│   ├── dual_lora.py                 # Dual-track Fast/Slow LoRA manager (DeltaNet / MLP / Backbone)
│   ├── eval.py                      # Zero-Context QA & 4-Choice MCQ Forward Log-Likelihood evaluator
│   ├── homeo_sleep.py               # Core Wake / NREM / 2-Step CoT REM & experiment runner
│   ├── meta_homeostasis.py          # PD-damped Meta-Homeostatic RSI controller
│   ├── probe_model.py               # Qwen3.5 hybrid architecture prober & 4-bit T4 loader
│   ├── run_multi_seed.py            # Subprocess-isolated multi-seed runner with --resume
│   └── aggregate_multi_seed.py      # 3-seed mean ± std aggregator & error-bar plotter
└── tests/
    ├── test_v3_local.py             # v0.2 replay, 1,225-pair bridge audit & Meta-Homeostasis dry-run
    └── test_release_gates.py        # Zero-overlap anchors, bursty geometry, offline UI & privacy guard
```

---

## 🔍 Honest Limitations & v0.4 Roadmap

We believe transparent boundary reporting makes continual-learning research stronger:

1. **Text-Assisted REM Reactivation (`mode="base"`):** While final evaluation is 100% Zero-Context parametric recall, our REM dreaming phase currently reactivates consolidated fact texts and generates/verifies 2-Step CoT bridges using the frozen base model (`mode="base"`) to prevent verifier drift.
2. **Rare Lexical Bridge Collisions:** Our strict Bridge Continuity Check (`len(shared_bridge) >= 2` + `S1 ∩ S2 ∩ shared_bridge ≠ ∅`) eliminated v0.2's `ambient` false positive (`A05×B01`) and rejects `99.92%` (`1,189/1,190`) of non-bridged pairs, leaving 1 known lexical collision (`A31×B18`, which share `{'pulse', 'spirals'}` across distinct modifiers). Upgrading to noun-phrase / physical-unit matching will close this final edge case.
3. **Synthetic Dual-Domain Benchmark:** Evaluations currently run on a clean synthetic world (`Vaelor-9` planetary phenomena × `Thalassor` ecological/social rules) to guarantee zero pretraining contamination; scaling to real-world temporally evolving corpora (e.g., news/scientific literature streams) is next.

### 🗺️ Roadmap to v0.4
- **True Parametric Dreaming (Text-Free REM):** Sample memory reactivations directly from `Slow-LoRA` generative rollouts / latent prototypes without storing raw fact text strings in the replay buffer.
- **Active Epistemic Foraging:** Allow the agent to query or prioritize high-uncertainty causal bridges during Wake instead of passively receiving a fixed stream.
- **Multi-Hop Graph Consolidation & Unit-Grounded Bridge Verifier:** Extend beyond 2-hop chains and eliminate noun-modifier lexical collisions.

---

## 📚 Related Work & Positioning

HomeoSleep-Brain builds on the broader literature of Complementary Learning Systems (CLS), linear-recurrent state architectures, and bio-inspired offline consolidation for language models, including recent concurrent frameworks such as *Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories* (Behrouz et al., [arXiv:2606.03979](https://arxiv.org/abs/2606.03979)) and *Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference* (Lee et al., [arXiv:2605.26099](https://arxiv.org/abs/2605.26099)).

Rather than competing with cluster-scale pretraining or architectural redesigns, **HomeoSleep-Brain** focuses on four distinct, empirically verified open-source contributions:

1. **Interoceptive Meta-Homeostasis (Zero Test-Set Leakage):** Instead of fixed sleep schedules or external task-reward RL, a PD-damped controller autonomously evolves all four physiological parameters $\phi = (\theta_{\text{fatigue}}, \lambda_{\text{KL}}, N_{\text{nrem}}, T_{\text{dream}})$ strictly from internal signals, demonstrating 3-seed self-rescue from maladjusted initializations.
2. **Qwen3.5 Hybrid Bio-Partitioning (`Gated DeltaNet` vs. `MLP`):** 3-seed architectural ablation showing that confining `Fast-LoRA` episodic adaptation to Qwen3.5's native 90 `linear_attn` (Gated DeltaNet) layers uses 16.5% fewer parameters while cutting Direct Recall variance nearly in half relative to `MLP`-only adaptation.
3. **Unbiased Evaluation & Anti-Collapse CoT Dreaming:** Replaces fragile generative retention matching with 0-overlap 4-choice MCQ Forward Log-Likelihood evaluation, introduces an equal-budget 130-step bursty stream benchmark, and enforces a lexical Bridge Continuity Check (`|shared| >= 2`, `S1 ∩ S2 ∩ shared ≠ ∅`) with dual backward faithfulness verification.
4. **Consumer-Grade Reproducibility:** Single-copy 4-bit NF4 + `fp16` teacher-student KL distillation running at **`~3.2 GB` peak VRAM** on a free Google Colab T4, paired with automated `pytest` release gates and a zero-GPU offline inspection dashboard.

---

## 📖 Citation

If you find this repository useful in your research, please consider citing:

```bibtex
@misc{homeosleepbrain2026,
  title  = {HomeoSleep-Brain: Zero-RAG Parametric Continual Learning via Homeostatic Autonomous Sleep, 2-Step CoT Dreaming, and Meta-Homeostatic Self-Calibration},
  author = {Justin (szxtj)},
  year   = {2026},
  url    = {https://github.com/szxtj/HomeoSleep-Brain}
}
```

---

## 📜 License

Released under the [MIT License](LICENSE).
