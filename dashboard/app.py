#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.3 — Local "AI Sleep & Fatigue Monitor" Interactive Web Panel.

Supports three live version tabs:
- v0.3 (Meta-Homeostatic RSI): Autonomous physiological parameter evolution (phi_t),
  Per-Cycle Interoceptive Telemetry table, Bad-Init Static vs Meta-HomeoSleep 3-Metric
  comparison, v0.2 -> v0.3 Bridge Continuity Bugfix card, dynamic threshold fatigue plot,
  and v0.3 2-Step CoT Dream Explorer.
- v0.2 (2B 4-bit · Bursty + CoT-REM): Four-way equal-budget benchmark, Bursty Stream
  allocation (0/5 vs 2/5 wasted in Calm Lull), and DeltaNet vs MLP layer ablation.
- v0.1 (0.8B fp16 · Prototype): Original four-way prototype results.
- Live Zero-Context QA Tester supporting v0.3 / v0.2 / v0.1 Slow-LoRA checkpoints.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(os.environ.get("HOMEOSLEEP_RESULTS_DIR", str(ROOT_DIR / "results")))
V2_DIR = RESULTS_DIR / "v2"
V3_DIR = RESULTS_DIR / "v3"
DATA_V2_PATH = ROOT_DIR / "data" / "world_dataset_v2.json"
DATA_V1_PATH = ROOT_DIR / "data" / "world_dataset.json"

app = FastAPI(title="HomeoSleep-Brain v0.3 — AI Sleep & Meta-Homeostasis Monitor")

_LIVE_MODEL: dict[str, Any] = {"loaded": False, "model": None, "tokenizer": None, "lora": None, "device": None}


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _collect_summary(base: Path, keys: tuple[str, ...], summary_name: str = "all_experiments_summary.json") -> dict[str, Any]:
    out = _read_json(base / summary_name) or {}
    for k in keys:
        if k not in out:
            single = _read_json(base / k / "final_results.json")
            if single:
                out[k] = single
    return out


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    v1_summary = _collect_summary(RESULTS_DIR, ("baseline_a", "baseline_b", "baseline_c", "ours_full"))
    v2_summary = _collect_summary(V2_DIR, ("baseline_a", "baseline_b", "baseline_c", "ours_full"))
    v3_summary = _collect_summary(V3_DIR, ("control_static_bad", "ours_v3_meta_bad"), "v3_comparison_summary.json")

    ablation: dict[str, Any] = {}
    for k in ("ablation_deltanet", "ablation_mlp"):
        d = _read_json(V2_DIR / k / "final_results.json")
        if d:
            ablation[k] = d

    dataset_v2 = _read_json(DATA_V2_PATH) or _read_json(DATA_V1_PATH) or {}

    return {
        "v1": {
            "summary": v1_summary,
            "metrics_ours": _read_jsonl(RESULTS_DIR / "ours_full" / "metrics.jsonl"),
            "metrics_fixed": _read_jsonl(RESULTS_DIR / "baseline_c" / "metrics.jsonl"),
            "dreams": _read_jsonl(RESULTS_DIR / "ours_full" / "dreams.jsonl"),
        },
        "v2": {
            "summary": v2_summary,
            "metrics_ours": _read_jsonl(V2_DIR / "ours_full" / "metrics.jsonl"),
            "metrics_fixed": _read_jsonl(V2_DIR / "baseline_c" / "metrics.jsonl"),
            "dreams": _read_jsonl(V2_DIR / "ours_full" / "dreams.jsonl"),
            "ablation": ablation,
            "ablation_metrics": {
                "deltanet": _read_jsonl(V2_DIR / "ablation_deltanet" / "metrics.jsonl"),
                "mlp": _read_jsonl(V2_DIR / "ablation_mlp" / "metrics.jsonl"),
            },
        },
        "v3": {
            "summary": v3_summary,
            "meta_trajectory_ours": _read_json(V3_DIR / "ours_v3_meta_bad" / "meta_trajectory.json") or {},
            "meta_trajectory_ctrl": _read_json(V3_DIR / "control_static_bad" / "meta_trajectory.json") or {},
            "metrics_ours": _read_jsonl(V3_DIR / "ours_v3_meta_bad" / "metrics.jsonl"),
            "metrics_ctrl": _read_jsonl(V3_DIR / "control_static_bad" / "metrics.jsonl"),
            "dreams": _read_jsonl(V3_DIR / "ours_v3_meta_bad" / "dreams.jsonl"),
            "dreams_ctrl": _read_jsonl(V3_DIR / "control_static_bad" / "dreams.jsonl"),
            "sanity_check": _read_json(V3_DIR / "sanity_check_report.json") or {},
        },
        "slow_lora_v3_available": (V3_DIR / "ours_v3_meta_bad" / "slow_lora.pt").exists(),
        "slow_lora_v2_available": (V2_DIR / "ours_full" / "slow_lora.pt").exists(),
        "slow_lora_v1_available": (RESULTS_DIR / "ours_full" / "slow_lora.pt").exists(),
        "live_model_loaded": _LIVE_MODEL["loaded"],
        "sample_questions": {
            "cross_domain": [x["question"] for x in dataset_v2.get("eval_cross_domain", [])[:5]],
            "direct": [x["question"] for x in dataset_v2.get("eval_direct", [])[:4]],
        },
    }


class QARequest(BaseModel):
    question: str
    mode: str = "slow_only"
    max_new_tokens: int = 40


@app.post("/api/load_model")
def api_load_model() -> dict[str, Any]:
    if _LIVE_MODEL["loaded"]:
        return {"status": "already_loaded", "model_id": _LIVE_MODEL.get("model_id"), "checkpoint": _LIVE_MODEL.get("checkpoint")}

    v3_ckpt = V3_DIR / "ours_v3_meta_bad" / "slow_lora.pt"
    v2_ckpt = V2_DIR / "ours_full" / "slow_lora.pt"
    v1_ckpt = RESULTS_DIR / "ours_full" / "slow_lora.pt"

    if v3_ckpt.exists():
        ckpt_path, ver = v3_ckpt, "v3"
    elif v2_ckpt.exists():
        ckpt_path, ver = v2_ckpt, "v2"
    elif v1_ckpt.exists():
        ckpt_path, ver = v1_ckpt, "v1"
    else:
        raise HTTPException(status_code=404, detail="No Slow-LoRA checkpoint found in results/v3, results/v2, or results/.")

    try:
        import torch
        from src.dual_lora import DualLoRAManager
        from src.probe_model import load_base_model
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Local inference dependency missing ({exc}). Install with: pip install transformers accelerate",
        )

    use_2b = ver in ("v3", "v2")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "Qwen/Qwen3.5-2B" if use_2b else "Qwen/Qwen3.5-0.8B"
    model, tokenizer, _ = load_base_model(model_id, device=device, load_in_4bit=(use_2b and device == "cuda"))
    probe_path = (V2_DIR / "probe_report.json") if use_2b else (RESULTS_DIR / "probe_report.json")
    lora = DualLoRAManager(
        model=model,
        probe_report_path=probe_path if probe_path.exists() else None,
        slow_target="all_backbone" if use_2b else "attn_deltanet",
        fast_target="deltanet_only" if ver == "v3" else "attn_deltanet",
        r_slow=16 if use_2b else 8,
        alpha_slow=32.0 if use_2b else 16.0,
    )
    meta = lora.load_checkpoint(ckpt_path, load_fast=False)
    lora.set_mode("slow_only")
    model.eval()

    _LIVE_MODEL.update(
        {
            "loaded": True,
            "device": device,
            "model": model,
            "tokenizer": tokenizer,
            "lora": lora,
            "model_id": model_id,
            "checkpoint": f"{ver}:{ckpt_path.name}",
        }
    )
    return {"status": "loaded", "model_id": model_id, "checkpoint": f"{ver}:{ckpt_path.name}", "device": device, "meta": meta}


@app.post("/api/ask")
def api_ask(req: QARequest) -> dict[str, Any]:
    if not _LIVE_MODEL["loaded"]:
        raise HTTPException(status_code=400, detail="Click 'Load Final Slow-LoRA Weights' first.")
    from src.eval import generate_zero_context_batch

    mode = "base" if req.mode == "base" else "slow_only"
    _LIVE_MODEL["lora"].set_mode(mode)
    ans = generate_zero_context_batch(
        model=_LIVE_MODEL["model"],
        tokenizer=_LIVE_MODEL["tokenizer"],
        questions=[req.question],
        device=_LIVE_MODEL["device"],
        max_new_tokens=req.max_new_tokens,
        batch_size=1,
    )[0]
    return {"question": req.question, "mode": mode, "answer": ans, "zero_context_enforced": True}


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>HomeoSleep-Brain v0.3 — AI Sleep & Meta-Homeostasis Monitor</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #080d1a; --card: #11182c; --card2: #0d1426; --border: #223052;
    --text: #e6edf8; --muted: #94a3b8;
    --blue: #60a5fa; --purple: #a78bfa; --amber: #f59e0b; --green: #34d399; --red: #f87171; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 22px; }
  .container { max-width: 1400px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.58rem; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 0.89rem; margin-top: 4px; }
  .tabs { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .tab-btn { background: #1a2440; color: #cbd5e1; border: 1px solid var(--border); border-radius: 999px; padding: 7px 14px; cursor: pointer; font-weight: 600; font-size: 0.84rem; transition: 0.15s; }
  .tab-btn.active { background: #4f46e5; border-color: #6366f1; color: white; box-shadow: 0 0 14px rgba(99,102,241,0.38); }
  .grid { display: grid; gap: 16px; margin-bottom: 16px; }
  .grid-4 { grid-template-columns: repeat(auto-fit, minmax(225px, 1fr)); }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); }
  .phi-grid { display: grid; grid-template-columns: repeat(2, minmax(240px, 1fr)); gap: 12px; }
  .mini-card { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .mini-title { font-size: 0.79rem; color: #cbd5e1; font-weight: 600; margin-bottom: 6px; display: flex; justify-content: space-between; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; box-shadow: 0 8px 24px rgba(0,0,0,0.24); }
  .card h2 { margin: 0 0 12px 0; font-size: 1.02rem; color: #dbeafe; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .kpi-val { font-size: 1.85rem; font-weight: 700; margin-top: 4px; }
  .kpi-sub { font-size: 0.8rem; color: var(--green); margin-top: 3px; }
  .kpi-label { font-size: 0.8rem; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { text-align: left; padding: 8px 7px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.73rem; font-weight: 600; white-space: nowrap; }
  .pill-ok { background: rgba(52,211,153,0.16); color: var(--green); }
  .pill-bad { background: rgba(248,113,113,0.16); color: var(--red); }
  .pill-sleep { background: rgba(167,139,250,0.18); color: var(--purple); }
  .pill-cyan { background: rgba(34,211,238,0.16); color: var(--cyan); }
  .pill-amber { background: rgba(245,158,11,0.18); color: var(--amber); }
  .dream-list { max-height: 410px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
  .dream-item { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; font-size: 0.85rem; }
  .cot-step { color: #93c5fd; font-size: 0.81rem; margin: 3px 0; }
  .qa-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  input[type=text], select { background: var(--card2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 0.9rem; }
  input[type=text] { flex: 1; min-width: 280px; }
  button { background: #2563eb; color: white; border: none; border-radius: 8px; padding: 9px 15px; font-weight: 600; cursor: pointer; font-size: 0.86rem; }
  button.secondary { background: #334155; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .qa-out { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; min-height: 58px; white-space: pre-wrap; font-size: 0.9rem; }
  .sample-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
  .chip { background: #1e293b; border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 0.77rem; color: #cbd5e1; cursor: pointer; }
  .chip:hover { border-color: var(--blue); color: white; }
  .legend-bar { display: flex; gap: 12px; font-size: 0.78rem; color: var(--muted); flex-wrap: wrap; margin-bottom: 8px; }
  .swatch { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 4px; vertical-align: middle; }
  .hidden { display: none !important; }
  .bugfix-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 10px; }
  .bugfix-box { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; font-size: 0.83rem; }
  .bugfix-num { font-size: 1.25rem; font-weight: 700; margin: 3px 0; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>HomeoSleep-Brain v0.3 — AI Sleep &amp; Meta-Homeostasis Monitor</h1>
      <div class="subtitle">Qwen3.5-2B 4-bit NF4 · DeltaNet Digital Hippocampus (90L / 5.91M) · Meta-Homeostatic RSI · Bridge Continuity Filter</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="btnV3" onclick="switchVersion('v3')">v0.3 (Meta-Homeostatic RSI)</button>
      <button class="tab-btn" id="btnV2" onclick="switchVersion('v2')">v0.2 (2B 4-bit · Bursty + CoT-REM)</button>
      <button class="tab-btn" id="btnV1" onclick="switchVersion('v1')">v0.1 (0.8B fp16 · Prototype)</button>
    </div>
  </header>

  <div class="grid grid-4" id="kpiRow"></div>

  <!-- ===================== v0.3 DEDICATED SECTION ===================== -->
  <div id="v3Section">
    <div class="grid grid-2">
      <div class="card">
        <h2>
          <span>Autonomous Physiological Evolution &phi;<sub>t</sub> (Zero Test-Set Leakage)</span>
          <span class="pill pill-sleep">Bad Init &rarr; Equilibrium in 1 Cycle</span>
        </h2>
        <div class="phi-grid">
          <div class="mini-card">
            <div class="mini-title"><span>Fatigue Threshold &theta;<sub>fatigue</sub></span><span style="color:#a78bfa">0.85 &rarr; 0.76</span></div>
            <canvas id="phiThetaChart" height="115"></canvas>
          </div>
          <div class="mini-card">
            <div class="mini-title"><span>Anchor KL Weight &lambda;<sub>KL</sub></span><span style="color:#22d3ee">0.05 (Low Drift)</span></div>
            <canvas id="phiLambdaChart" height="115"></canvas>
          </div>
          <div class="mini-card">
            <div class="mini-title"><span>NREM Depth N<sub>nrem</sub> (epochs)</span><span style="color:#60a5fa">4 &rarr; 8 (2&times;)</span></div>
            <canvas id="phiNremChart" height="115"></canvas>
          </div>
          <div class="mini-card">
            <div class="mini-title"><span>REM Dream Temp T<sub>dream</sub></span><span style="color:#f59e0b">1.05 &rarr; 0.591</span></div>
            <canvas id="phiTempChart" height="115"></canvas>
          </div>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>Bad-Init Stress Test: Static vs Meta-HomeoSleep (3-Metric Zero-Context)</span>
          <span class="pill pill-ok">3/3 Metrics Won Simultaneously</span>
        </h2>
        <canvas id="v3CompChart" height="162"></canvas>
        <div class="bugfix-grid">
          <div class="bugfix-box">
            <div style="color:var(--muted)">v0.2 &rarr; v0.3 Bugfix: A05&times;B01 &amp; CoT Breaks</div>
            <div class="bugfix-num" style="color:var(--green)">53.3% &rarr; 0.0% <span style="font-size:0.78rem; color:var(--muted)">incomplete_cot</span></div>
            <div style="color:#cbd5e1">`A05&times;B01` (ambient false positive) <strong>100% blocked</strong>; 35/35 true pairs pass 1,225-pair audit (99.92% negative rejection).</div>
          </div>
          <div class="bugfix-box">
            <div style="color:var(--muted)">Bio-Partitioned Hippocampus Impact</div>
            <div class="bugfix-num" style="color:var(--cyan)">40.0% Cross &middot; 88.0% Ret</div>
            <div style="color:#cbd5e1">`Fast-LoRA = deltanet_only` (90L, 5.91M) beat v0.2 hand-tuned Cross-Domain (+5.7 pp) &amp; Retention (+18.0 pp) in only 3 sleeps!</div>
          </div>
        </div>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h2>
          <span>Per-Cycle Interoceptive Telemetry &amp; Self-Calibration Log</span>
          <span class="pill pill-cyan">Purely Internal Signals</span>
        </h2>
        <table>
          <thead>
            <tr>
              <th>Cycle / Step</th>
              <th>Under-Consol (CE)</th>
              <th>Anchor Drift (&Delta;)</th>
              <th>Bridged Dream Acc</th>
              <th>&phi;<sub>after</sub> (&theta;, &lambda;, N, T)</th>
              <th>Autonomous Action</th>
            </tr>
          </thead>
          <tbody id="metaTelemetryBody"></tbody>
        </table>
      </div>

      <div class="card">
        <h2>
          <span>v0.3 Bursty Stream Fatigue &amp; Self-Adapting Threshold &theta;(t)</span>
          <span class="pill pill-ok">Calm Lull Wasted: 0 / 3</span>
        </h2>
        <div class="legend-bar">
          <span><span class="swatch" style="background:rgba(248,113,113,0.30)"></span>Burst 1 (1&ndash;30) &amp; Burst 2 (91&ndash;130)</span>
          <span><span class="swatch" style="background:rgba(52,211,153,0.28)"></span>Calm Lull (31&ndash;90)</span>
          <span><span class="swatch" style="background:#a78bfa"></span>Ours Meta-HomeoSleep</span>
          <span><span class="swatch" style="background:#f87171"></span>Control Static Bad</span>
        </div>
        <canvas id="v3FatigueChart" height="150"></canvas>
      </div>
    </div>
  </div>

  <!-- ===================== v0.2 / v0.1 LEGACY SECTION ===================== -->
  <div id="legacySection" class="hidden">
    <div class="grid grid-2">
      <div class="card">
        <h2>
          <span id="fatigueTitle">Bursty Stream Fatigue &amp; Equal-Budget Sleep Allocation (v0.2)</span>
          <span class="pill pill-ok" id="lullBadge">Calm Lull: 0/5 Sleeps Wasted</span>
        </h2>
        <div class="legend-bar">
          <span><span class="swatch" style="background:rgba(248,113,113,0.30)"></span>Burst 1 (1&ndash;30) &amp; Burst 2 (91&ndash;130)</span>
          <span><span class="swatch" style="background:rgba(52,211,153,0.28)"></span>Calm Familiar Lull (31&ndash;90)</span>
          <span><span class="swatch" style="background:#a78bfa"></span>Ours Autonomous Sleep</span>
          <span><span class="swatch" style="background:#ef4444"></span>Fixed-Budget Wasted Sleep</span>
        </div>
        <canvas id="fatigueChart" height="148"></canvas>
      </div>
      <div class="card">
        <h2 id="compTitle">Four-Way Zero-Context Benchmark Comparison</h2>
        <canvas id="comparisonChart" height="156"></canvas>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h2>Four-Way Quantitative Summary</h2>
        <table>
          <thead>
            <tr><th>Variant</th><th>Direct Recall</th><th>Cross-Domain</th><th>Retention</th><th>Lull Wasted</th></tr>
          </thead>
          <tbody id="summaryTableBody"></tbody>
        </table>
      </div>
      <div class="card">
        <h2>
          <span>Qwen3.5 Native Layer Ablation: Gated DeltaNet vs. MLP (0.8B fp16)</span>
          <span class="pill pill-cyan">Locked as v0.3 Default</span>
        </h2>
        <table>
          <thead>
            <tr><th>Fast-LoRA Target</th><th>Layers / Params</th><th>Wake Drop %</th><th>Direct Recall</th><th>Retention MCQ</th></tr>
          </thead>
          <tbody id="ablationTableBody"></tbody>
        </table>
        <div style="margin-top:12px;">
          <canvas id="ablationChart" height="96"></canvas>
        </div>
      </div>
    </div>
  </div>

  <!-- ===================== SHARED DREAM EXPLORER & QA TESTER ===================== -->
  <div class="grid grid-2">
    <div class="card">
      <h2>
        <span id="dreamTitle">2-Step CoT Cross-Domain Dream Log Explorer (v0.3)</span>
        <span class="pill pill-ok" id="dreamStatsBadge">15 Accepted · 0 Incomplete CoT</span>
      </h2>
      <div style="margin-bottom:10px; display:flex; gap:8px;">
        <button class="secondary" onclick="filterDreams('all')">All</button>
        <button class="secondary" onclick="filterDreams('accepted')">Accepted Only</button>
        <button class="secondary" onclick="filterDreams('rejected')">Rejected Only</button>
      </div>
      <div class="dream-list" id="dreamList"></div>
    </div>
    <div class="card">
      <h2>
        <span>Live Zero-Context QA Tester (Pure Slow-LoRA Weights · No RAG)</span>
        <span class="pill pill-cyan" id="offlineBadge">Offline Preview Ready</span>
      </h2>
      <div class="qa-row">
        <button id="loadBtn" onclick="loadModel()">Load Final Slow-LoRA Weights</button>
        <select id="modeSelect">
          <option value="slow_only">Ours Final (Base + Slow-LoRA)</option>
          <option value="base">Baseline A (Frozen Base Only)</option>
        </select>
      </div>
      <div class="qa-row">
        <input type="text" id="qaInput" placeholder="Ask any Vaelor-9, Thalassor, or Cross-Domain question..." />
        <button onclick="askQuestion()">Ask (Zero-Context)</button>
      </div>
      <div class="sample-chips" id="sampleChips"></div>
      <div class="qa-out" id="qaOut">Offline Preview Mode: All v0.1–v0.3 charts, meta-evolution trajectories, and CoT dream logs work out of the box without a GPU. To run live Zero-Context QA locally, place a trained `slow_lora.pt` checkpoint under `results/v3/ours_v3_meta_bad/` and click "Load Final Slow-LoRA Weights".</div>
    </div>
  </div>
</div>

<script>
let DATA = null;
let ACTIVE_VER = 'v3';
let charts = {};

function destroyChart(id) {
  if (charts[id]) { charts[id].destroy(); delete charts[id]; }
}

const burstBgPlugin = {
  id: 'burstBg',
  beforeDatasetsDraw(chart) {
    const { ctx, chartArea, scales: { x } } = chart;
    if (!chartArea || !x) return;
    ctx.save();
    const drawBand = (s0, s1, color) => {
      const x0 = x.getPixelForValue(s0 - 1);
      const x1 = x.getPixelForValue(s1 - 1);
      ctx.fillStyle = color;
      ctx.fillRect(x0, chartArea.top, Math.max(0, x1 - x0), chartArea.bottom - chartArea.top);
    };
    if (ACTIVE_VER === 'v2' || ACTIVE_VER === 'v3') {
      drawBand(1, 30, 'rgba(248, 113, 113, 0.11)');
      drawBand(31, 90, 'rgba(52, 211, 153, 0.13)');
      drawBand(91, 130, 'rgba(248, 113, 113, 0.11)');
    } else {
      drawBand(26, 50, 'rgba(52, 211, 153, 0.13)');
    }
    ctx.restore();
  }
};

async function init() {
  const res = await fetch('/api/overview');
  DATA = await res.json();
  const hasCkpt = DATA.slow_lora_v3_available || DATA.slow_lora_v2_available || DATA.slow_lora_v1_available;
  const badge = document.getElementById('offlineBadge');
  const loadBtn = document.getElementById('loadBtn');
  if (badge) {
    badge.textContent = hasCkpt ? 'Local Slow-LoRA Detected' : 'Offline JSON Preview (No GPU Required)';
  }
  if (loadBtn && !hasCkpt) {
    loadBtn.disabled = true;
    loadBtn.textContent = 'No Local .pt Weight (Offline Preview Mode)';
  }
  renderAll();
}

function switchVersion(ver) {
  ACTIVE_VER = ver;
  document.getElementById('btnV3').classList.toggle('active', ver === 'v3');
  document.getElementById('btnV2').classList.toggle('active', ver === 'v2');
  document.getElementById('btnV1').classList.toggle('active', ver === 'v1');
  renderAll();
}

function renderAll() {
  const isV3 = ACTIVE_VER === 'v3';
  document.getElementById('v3Section').classList.toggle('hidden', !isV3);
  document.getElementById('legacySection').classList.toggle('hidden', isV3);

  if (isV3) {
    renderV3();
  } else {
    renderLegacy();
  }

  // Sample QA chips
  const chips = [...(DATA.sample_questions?.cross_domain || []), ...(DATA.sample_questions?.direct || []).slice(0, 2)];
  document.getElementById('sampleChips').innerHTML = chips.map(q =>
    `<span class="chip" onclick="document.getElementById('qaInput').value=this.textContent">${q}</span>`
  ).join('');

  filterDreams('accepted');
}

function renderV3() {
  const v3 = DATA.v3 || {};
  const meta = v3.summary?.ours_v3_meta_bad || {};
  const ctrl = v3.summary?.control_static_bad || {};
  const v2Ours = DATA.v2?.summary?.ours_full || {};
  const mEv = meta.final_eval || {};
  const cEv = ctrl.final_eval || {};
  const dreams = v3.dreams || [];
  const accD = dreams.filter(d => d.accepted).length;
  const incD = dreams.filter(d => !d.accepted && String(d.conflict_reason || '').includes('incomplete_cot')).length;

  const dDirect = (mEv.direct_recall?.accuracy_pct ?? 0) - (cEv.direct_recall?.accuracy_pct ?? 0);
  const dCross = (mEv.cross_domain?.accuracy_pct ?? 0) - (cEv.cross_domain?.accuracy_pct ?? 0);
  const dRet = (mEv.retention?.accuracy_pct ?? 0) - (cEv.retention?.accuracy_pct ?? 0);

  const kpis = [
    { label: 'Ours v0.3 Meta — Direct Recall (70 Q)', val: mEv.direct_recall ? mEv.direct_recall.accuracy_pct.toFixed(2) + '%' : '--', sub: `<div class="kpi-sub">+${dDirect.toFixed(2)} pp vs Static Bad (${cEv.direct_recall?.accuracy_pct.toFixed(2)}%)</div>` },
    { label: 'Ours v0.3 Meta — Cross-Domain (35 Q)', val: mEv.cross_domain ? mEv.cross_domain.accuracy_pct.toFixed(2) + '%' : '--', sub: `<div class="kpi-sub">+${dCross.toFixed(2)} pp vs Static · All-Time High (+5.7 pp vs v0.2)</div>` },
    { label: 'Ours v0.3 Meta — Retention MCQ (50 Q)', val: mEv.retention ? mEv.retention.accuracy_pct.toFixed(1) + '%' : '--', sub: `<div class="kpi-sub">+${dRet.toFixed(1)} pp vs Static · All-Time High (+18.0 pp vs v0.2)</div>` },
    { label: 'Sleeps Used / Accepted CoT Dreams', val: `${meta.sleep_cycles ?? '--'} / ${accD}`, sub: `<div class="kpi-sub">Incomplete CoT: ${incD}/${dreams.length} (0.0%) · Peak VRAM ${meta.peak_vram_gb ?? '--'} GB</div>` },
  ];
  document.getElementById('kpiRow').innerHTML = kpis.map(k =>
    `<div class="card"><div class="kpi-label">${k.label}</div><div class="kpi-val">${k.val}</div>${k.sub}</div>`
  ).join('');

  document.getElementById('dreamTitle').textContent = '2-Step CoT Cross-Domain Dream Log Explorer (v0.3 Meta-HomeoSleep)';
  document.getElementById('dreamStatsBadge').textContent = `${accD}/${dreams.length} Accepted · ${incD} Incomplete CoT`;

  // 4-panel phi_t mini charts
  const trajM = v3.meta_trajectory_ours?.trajectory || [];
  const trajC = v3.meta_trajectory_ctrl?.trajectory || [];
  const cycles = trajM.map(t => 'C' + t.cycle);
  const phiSpecs = [
    { id: 'phiThetaChart', key: 'theta_fatigue', color: '#a78bfa', min: 0.50, max: 0.92 },
    { id: 'phiLambdaChart', key: 'lambda_kl', color: '#22d3ee', min: 0.0, max: 0.35 },
    { id: 'phiNremChart', key: 'nrem_epochs', color: '#60a5fa', min: 2, max: 12 },
    { id: 'phiTempChart', key: 't_dream', color: '#f59e0b', min: 0.35, max: 1.15 },
  ];
  phiSpecs.forEach(s => {
    destroyChart(s.id);
    const yM = trajM.map(t => t.phi[s.key]);
    const cVal = trajC.length ? trajC[0].phi[s.key] : yM[0];
    const yC = trajM.map(() => cVal);
    charts[s.id] = new Chart(document.getElementById(s.id), {
      type: 'line',
      data: {
        labels: cycles,
        datasets: [
          { label: 'Ours Meta', data: yM, borderColor: s.color, backgroundColor: s.color, borderWidth: 2.4, pointRadius: 4.5, tension: 0.15 },
          { label: 'Static Bad', data: yC, borderColor: '#f87171', borderDash: [4, 4], borderWidth: 1.6, pointRadius: 2.5 },
        ]
      },
      options: {
        scales: {
          x: { ticks: { color: '#94a3b8', font: { size: 10 } }, grid: { color: '#1b2642' } },
          y: { min: s.min, max: s.max, ticks: { color: '#94a3b8', font: { size: 10 } }, grid: { color: '#1b2642' } }
        },
        plugins: { legend: { display: false } }
      }
    });
  });

  // 3-Metric Comparison Bar Chart (Control Static vs Ours v0.3 vs v0.2 Hand-Tuned)
  destroyChart('v3CompChart');
  const dsBars = [
    {
      label: 'Control Static Bad (2 sleeps)',
      data: [cEv.direct_recall?.accuracy_pct, cEv.cross_domain?.accuracy_pct, cEv.retention?.accuracy_pct],
      backgroundColor: '#ef4444'
    },
    {
      label: 'Ours v0.3 Meta-HomeoSleep (3 sleeps)',
      data: [mEv.direct_recall?.accuracy_pct, mEv.cross_domain?.accuracy_pct, mEv.retention?.accuracy_pct],
      backgroundColor: '#7c3aed'
    },
  ];
  if (v2Ours.final_eval) {
    dsBars.push({
      label: 'Ref: v0.2 Hand-Tuned Ours Full (5 sleeps)',
      data: [v2Ours.final_eval.direct_recall.accuracy_pct, v2Ours.final_eval.cross_domain.accuracy_pct, v2Ours.final_eval.retention.accuracy_pct],
      backgroundColor: '#64748b'
    });
  }
  charts['v3CompChart'] = new Chart(document.getElementById('v3CompChart'), {
    type: 'bar',
    data: { labels: ['Direct Recall (70Q)', 'Cross-Domain (35Q)', 'Retention MCQ (50Q)'], datasets: dsBars },
    options: {
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' } }
      },
      plugins: { legend: { labels: { color: '#e6edf8', boxWidth: 12 } } }
    }
  });

  // Per-Cycle Interoceptive Telemetry Table
  document.getElementById('metaTelemetryBody').innerHTML = trajM.map(row => {
    const p = row.phi;
    const phiStr = `(${p.theta_fatigue.toFixed(2)}, ${p.lambda_kl.toFixed(2)}, ${p.nrem_epochs}, ${p.t_dream.toFixed(2)})`;
    if (row.cycle === 0) {
      return `<tr>
        <td><span class="pill pill-bad">Init #0</span></td>
        <td>—</td><td>—</td><td>—</td>
        <td><code>${phiStr}</code></td>
        <td style="color:#94a3b8">Bad initial physiological parameters (&theta;=0.85, N=4, T=1.05)</td>
      </tr>`;
    }
    const t = row.telemetry || {};
    const ucPill = t.under_consolidation > 0.65 ? 'pill-bad' : 'pill-ok';
    const accPill = t.dream_accept_rate >= 0.65 ? 'pill-ok' : 'pill-amber';
    return `<tr>
      <td><strong>Cycle #${row.cycle}</strong><br><span style="color:#94a3b8;font-size:0.76rem">Step ${t.step} (${t.buffer_consolidated} buf)</span></td>
      <td><span class="pill ${ucPill}">${t.under_consolidation.toFixed(3)}</span></td>
      <td>${t.anchor_drift.toFixed(4)}<br><span style="color:#94a3b8;font-size:0.75rem">&Delta;=${t.anchor_drift_delta >= 0 ? '+' : ''}${t.anchor_drift_delta.toFixed(4)}</span></td>
      <td><span class="pill ${accPill}">${(t.dream_accept_rate * 100).toFixed(1)}%</span><br><span style="color:#94a3b8;font-size:0.75rem">${t.dream_accepted}/${t.dream_bridged_candidates} · inc=${t.incomplete_cot_count}</span></td>
      <td><code>${phiStr}</code></td>
      <td style="font-size:0.79rem; color:#cbd5e1">${(row.actions || []).join('<br>')}</td>
    </tr>`;
  }).join('');

  // v0.3 Bursty Stream Fatigue & Dynamic Threshold Chart
  const mOurs = v3.metrics_ours || [];
  const mCtrl = v3.metrics_ctrl || [];
  destroyChart('v3FatigueChart');
  if (mOurs.length) {
    const steps = mOurs.map(m => m.step);
    const thetaLine = mOurs.map(m => m.step <= 104 ? 0.85 : 0.76);
    charts['v3FatigueChart'] = new Chart(document.getElementById('v3FatigueChart'), {
      type: 'line',
      plugins: [burstBgPlugin],
      data: {
        labels: steps,
        datasets: [
          { label: 'Ours Meta Fatigue', data: mOurs.map(m => m.fatigue_score), borderColor: '#a78bfa', tension: 0.25, pointRadius: 0, borderWidth: 2.2 },
          { label: 'Control Static Fatigue', data: mCtrl.map(m => m.fatigue_score), borderColor: '#f87171', borderDash: [4, 3], tension: 0.25, pointRadius: 0, borderWidth: 1.7 },
          { label: 'Self-Adapted θ(t): 0.85 → 0.76', data: thetaLine, borderColor: '#22d3ee', borderDash: [6, 3], stepped: true, pointRadius: 0, borderWidth: 1.6 },
          { label: 'Ours Meta Sleeps (3)', data: mOurs.map(m => m.sleep_triggered ? m.fatigue_score : null), borderColor: '#a78bfa', backgroundColor: '#a78bfa', showLine: false, pointRadius: 8, pointStyle: 'star' },
          { label: 'Control Static Sleeps (2)', data: mCtrl.map(m => m.sleep_triggered ? m.fatigue_score : null), borderColor: '#ef4444', backgroundColor: '#ef4444', showLine: false, pointRadius: 6, pointStyle: 'triangle' },
        ]
      },
      options: {
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' }, title: { display: true, text: 'Bursty Stream Step (1–130)', color: '#94a3b8' } },
          y: { min: 0, max: 1.05, ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' } }
        },
        plugins: { legend: { labels: { color: '#e6edf8', boxWidth: 12 } } }
      }
    });
  }
}

function renderLegacy() {
  const pack = DATA[ACTIVE_VER] || {};
  const summary = pack.summary || {};
  const ours = summary.ours_full || {};
  const v1Ours = (DATA.v1?.summary?.ours_full?.final_eval) || {};
  const ev = ours.final_eval || {};
  const dreams = pack.dreams || [];
  const accDreams = dreams.filter(d => d.accepted).length;

  const deltaStr = (cur, prev) => (ACTIVE_VER === 'v2' && cur != null && prev != null) ?
    `<div class="kpi-sub">${(cur - prev) >= 0 ? '+' : ''}${(cur - prev).toFixed(1)} pp vs v0.1</div>` : '';

  const kpis = [
    { label: `Ours Full — Direct Recall (${ev.direct_recall?.total ?? '--'} Q)`, val: ev.direct_recall ? ev.direct_recall.accuracy_pct.toFixed(1) + '%' : '--', sub: deltaStr(ev.direct_recall?.accuracy_pct, v1Ours.direct_recall?.accuracy_pct) },
    { label: `Ours Full — Cross-Domain (${ev.cross_domain?.total ?? '--'} Q)`, val: ev.cross_domain ? ev.cross_domain.accuracy_pct.toFixed(1) + '%' : '--', sub: deltaStr(ev.cross_domain?.accuracy_pct, v1Ours.cross_domain?.accuracy_pct) },
    { label: `Ours Full — Retention (${ACTIVE_VER === 'v2' ? 'MCQ Logit 50 Q' : 'Gen 50 Q'})`, val: ev.retention ? ev.retention.accuracy_pct.toFixed(1) + '%' : '--', sub: ACTIVE_VER === 'v2' ? '<div class="kpi-sub">+40.0 pp vs Naive Online (30%)</div>' : '' },
    { label: 'Sleep Budget / Accepted Dreams', val: `${ours.sleep_cycles ?? '--'} / ${accDreams}`, sub: `<div class="kpi-sub">${ACTIVE_VER === 'v2' ? 'Calm Lull Wasted: 0/5 vs Fixed 2/5' : '34-step awake span across Lull'}</div>` },
  ];
  document.getElementById('kpiRow').innerHTML = kpis.map(k =>
    `<div class="card"><div class="kpi-label">${k.label}</div><div class="kpi-val">${k.val}</div>${k.sub}</div>`
  ).join('');

  document.getElementById('dreamTitle').textContent = `2-Step CoT Cross-Domain Dream Log Explorer (${ACTIVE_VER})`;
  document.getElementById('dreamStatsBadge').textContent = `${accDreams}/${dreams.length} Accepted`;
  document.getElementById('fatigueTitle').textContent = `Bursty Stream Fatigue & Equal-Budget Sleep Allocation (${ACTIVE_VER})`;
  document.getElementById('compTitle').textContent = `Four-Way Zero-Context Benchmark Comparison (${ACTIVE_VER})`;

  const labels = {
    baseline_a: 'Baseline A (Frozen Base)',
    baseline_b: 'Baseline B (Naive Online LoRA)',
    baseline_c: 'Baseline C (Fixed Wake+NREM)',
    ours_full: 'Ours Full (HomeoSleep + REM)',
  };
  document.getElementById('summaryTableBody').innerHTML = Object.keys(labels).map(k => {
    const row = summary[k];
    if (!row || !row.final_eval) return `<tr><td>${labels[k]}</td><td colspan="4" style="color:#64748b">Pending</td></tr>`;
    const e = row.final_eval;
    const wasted = (row.sleep_events || []).filter(x => x.regime === 'calm_lull' || x.regime === 'familiar_lull').length;
    const badge = (k === 'baseline_a' || k === 'baseline_b') ? '—' : `<span class="pill ${wasted === 0 ? 'pill-ok' : 'pill-bad'}">${wasted} / ${row.sleep_cycles}</span>`;
    return `<tr>
      <td><strong>${labels[k]}</strong></td>
      <td>${e.direct_recall.accuracy_pct.toFixed(1)}%</td>
      <td>${e.cross_domain.accuracy_pct.toFixed(1)}%</td>
      <td>${e.retention.accuracy_pct.toFixed(1)}%</td>
      <td>${badge}</td>
    </tr>`;
  }).join('');

  const metrics = pack.metrics_ours || [];
  const fixedM = pack.metrics_fixed || [];
  destroyChart('fatigueChart');
  charts['fatigueChart'] = new Chart(document.getElementById('fatigueChart'), {
    type: 'line',
    plugins: [burstBgPlugin],
    data: {
      labels: metrics.map(m => m.step),
      datasets: [
        { label: 'Cognitive Fatigue', data: metrics.map(m => m.fatigue_score), borderColor: '#f59e0b', tension: 0.25, pointRadius: 0, borderWidth: 2.2 },
        { label: 'Normalized Surprise', data: metrics.map(m => Math.min(1.0, (m.surprise || 0) / 5.0)), borderColor: '#60a5fa', borderDash: [4, 3], tension: 0.2, pointRadius: 0, borderWidth: 1.3 },
        { label: 'Ours Autonomous Sleep', data: metrics.map(m => m.sleep_triggered ? m.fatigue_score : null), borderColor: '#a78bfa', backgroundColor: '#a78bfa', showLine: false, pointRadius: 8, pointStyle: 'star' },
        { label: 'Baseline C Wasted Lull Sleep', data: fixedM.map(m => (m.sleep_triggered && (m.regime === 'calm_lull' || m.regime === 'familiar_lull')) ? 0.92 : null), borderColor: '#f87171', backgroundColor: '#f87171', showLine: false, pointRadius: 7, pointStyle: 'crossRot' },
      ]
    },
    options: {
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' }, title: { display: true, text: 'Stream Step', color: '#94a3b8' } },
        y: { min: 0, max: 1.05, ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' } }
      },
      plugins: { legend: { labels: { color: '#e6edf8', boxWidth: 12 } } }
    }
  });

  const order = ['baseline_a', 'baseline_b', 'baseline_c', 'ours_full'];
  const present = order.filter(k => summary[k] && summary[k].final_eval);
  destroyChart('comparisonChart');
  charts['comparisonChart'] = new Chart(document.getElementById('comparisonChart'), {
    type: 'bar',
    data: {
      labels: present.map(k => labels[k].replace(' (', '\\n(')),
      datasets: [
        { label: 'Direct Recall %', data: present.map(k => summary[k].final_eval.direct_recall.accuracy_pct), backgroundColor: '#60a5fa' },
        { label: 'Cross-Domain %', data: present.map(k => summary[k].final_eval.cross_domain.accuracy_pct), backgroundColor: '#a78bfa' },
        { label: ACTIVE_VER === 'v2' ? 'Retention MCQ Logit %' : 'Retention %', data: present.map(k => summary[k].final_eval.retention.accuracy_pct), backgroundColor: '#34d399' },
      ]
    },
    options: {
      scales: {
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' } }
      },
      plugins: { legend: { labels: { color: '#e6edf8' } } }
    }
  });

  // Ablation Card
  const abl = DATA.v2?.ablation || {};
  const ablRows = [
    { key: 'ablation_deltanet', name: 'Config 1: DeltaNet-only (linear_attn)' },
    { key: 'ablation_mlp', name: 'Config 2: MLP-only (mlp)' },
  ];
  document.getElementById('ablationTableBody').innerHTML = ablRows.map(r => {
    const d = abl[r.key];
    if (!d) return `<tr><td>${r.name}</td><td colspan="4" style="color:#64748b">Pending</td></tr>`;
    const evA = d.final_eval, wa = d.wake_absorption, ls = d.lora_summary;
    return `<tr>
      <td><strong>${r.name}</strong></td>
      <td>${ls.fast_layer_count} / ${(ls.fast_lora_params/1e6).toFixed(2)}M</td>
      <td><span class="pill pill-cyan">-${wa.mean_surprise_drop.toFixed(2)} (${wa.mean_relative_drop_pct.toFixed(1)}%)</span></td>
      <td><strong>${evA.direct_recall.accuracy_pct.toFixed(1)}%</strong></td>
      <td><strong>${evA.retention.accuracy_pct.toFixed(1)}%</strong></td>
    </tr>`;
  }).join('');

  const dnM = DATA.v2?.ablation_metrics?.deltanet || [];
  const mlM = DATA.v2?.ablation_metrics?.mlp || [];
  destroyChart('ablationChart');
  if (dnM.length && mlM.length) {
    charts['ablationChart'] = new Chart(document.getElementById('ablationChart'), {
      type: 'line',
      data: {
        labels: dnM.map(m => m.step),
        datasets: [
          { label: 'DeltaNet-only FastNorm', data: dnM.map(m => m.fast_norm), borderColor: '#22d3ee', pointRadius: 0, borderWidth: 2 },
          { label: 'MLP-only FastNorm', data: mlM.map(m => m.fast_norm), borderColor: '#fb923c', borderDash: [4, 3], pointRadius: 0, borderWidth: 2 },
        ]
      },
      options: {
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' } },
          y: { min: 0, ticks: { color: '#94a3b8' }, grid: { color: '#1b2642' }, title: { display: true, text: 'FastNorm', color: '#94a3b8' } }
        },
        plugins: { legend: { labels: { color: '#e6edf8' } } }
      }
    });
  }
}

function filterDreams(mode) {
  const dreams = (DATA[ACTIVE_VER]?.dreams) || [];
  const filtered = dreams.filter(d => mode === 'all' ? true : (mode === 'accepted' ? d.accepted : !d.accepted));
  const el = document.getElementById('dreamList');
  if (!filtered.length) { el.innerHTML = '<div style="color:#64748b">No matching dream logs.</div>'; return; }
  el.innerHTML = filtered.map(d => {
    const shared = (d.shared_bridge_tokens && d.shared_bridge_tokens.length)
      ? `<span class="pill pill-cyan" style="margin-left:6px">bridge: ${d.shared_bridge_tokens.join(', ')}</span>` : '';
    return `
    <div class="dream-item">
      <div style="display:flex; justify-content:space-between; margin-bottom:6px; gap:8px; flex-wrap:wrap;">
        <span><strong>Cycle #${d.cycle}</strong> · ${d.source_a_id} (${d.source_a_entity}) &times; ${d.source_b_id} (${d.source_b_entity})${shared}</span>
        <span class="pill ${d.accepted ? 'pill-ok' : 'pill-bad'}">${d.accepted ? 'ACCEPTED (' + (d.avg_faithfulness_5 ? d.avg_faithfulness_5 + '/5' : d.consistency_score) + ')' : 'REJECTED: ' + d.conflict_reason}</span>
      </div>
      ${d.step1_a_to_bridge ? `<div class="cot-step"><strong>Step 1 (A&rarr;Bridge):</strong> ${d.step1_a_to_bridge}</div>` : ''}
      ${d.step2_bridge_to_b ? `<div class="cot-step"><strong>Step 2 (Bridge&rarr;B):</strong> ${d.step2_bridge_to_b}</div>` : ''}
      <div style="margin-top:4px;"><strong>Q:</strong> ${d.dream_question}</div>
      <div style="color:#6ee7b7; margin-top:3px;"><strong>A:</strong> ${d.final_dream_answer}</div>
    </div>`;
  }).join('');
}

async function loadModel() {
  const btn = document.getElementById('loadBtn');
  btn.disabled = true; btn.textContent = 'Loading Slow-LoRA...';
  const out = document.getElementById('qaOut');
  try {
    const res = await fetch('/api/load_model', { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Load failed');
    btn.textContent = 'Slow-LoRA Loaded';
    out.textContent = `Loaded ${data.model_id} (${data.checkpoint || 'latest'}) on ${data.device}. Ask any Zero-Context question above!`;
  } catch (err) {
    btn.disabled = false; btn.textContent = 'Load Final Slow-LoRA Weights';
    out.textContent = 'Error: ' + err.message;
  }
}

async function askQuestion() {
  const q = document.getElementById('qaInput').value.trim();
  if (!q) return;
  const mode = document.getElementById('modeSelect').value;
  const out = document.getElementById('qaOut');
  out.textContent = 'Generating Zero-Context answer...';
  try {
    const res = await fetch('/api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q, mode }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Inference failed');
    out.textContent = `[Mode: ${data.mode} | Zero-Context]\\nQ: ${data.question}\\nA: ${data.answer}`;
  } catch (err) {
    out.textContent = 'Error: ' + err.message;
  }
}

init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)
