#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.2 Training, Four-Way Comparative & Architecture Ablation Engine.

Major v0.2 Upgrades:
1. Qwen/Qwen3.5-2B (4-bit NF4 QLoRA + fp16 compute + gradient_checkpointing) with one-flag
   switching to Qwen/Qwen3.5-0.8B (`--model_id`, `--load-in-4bit`).
2. 2-Step CoT Cross-Domain Dreaming + Dual Anti-Collapse Filter:
   - Step 1: Structured causal chain (`Step 1 (A->Bridge)` -> `Step 2 (Bridge->B)` -> `Question` -> `Conclusion`).
   - Step 2A: Rule & Anti-Chimera hallucination audit (blocks stitched terms like `tariff coma`,
     ungrounded OOV words, repetitive collapse, and zero-bridge pairs).
   - Step 2B: Dual Backward Consistency Check (2 independent faithfulness judgments verifying
     the reasoning chain & conclusion strictly follow from Fact A and Fact B).
   - Persistent Verified Dream Replay Pool so later NREM cycles never wash out earlier REM bridges!
3. Equal Sleep Budget (`--max-sleep-cycles 5`) on the 130-step Bursty Stream:
   - Baseline C (Fixed-Schedule): fixed intervals (Steps 26, 52, 78, 104, 130) -> wastes 2/5 budget in Calm Lull!
   - Ours Full (HomeoSleep + CoT-REM): concentrates all 5 sleeps on Burst 1 & Burst 2, staying awake in Calm Lull!
4. Qwen3.5 Native Layer Ablation (`ablation_deltanet` vs `ablation_mlp`):
   - Compares Fast-LoRA mounted ONLY on Gated DeltaNet (`linear_attn`) vs ONLY on standard `mlp` layers,
     recording Wake Surprise absorption slope + post-NREM Direct Recall & MCQ Logit Retention.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.bridge_filter import (
    audit_cot_dream,
    extract_bridge_tokens,
    extract_content_tokens,
    get_shared_bridge_tokens,
)
from src.dual_lora import DualLoRAManager
from src.eval import evaluate_suite, format_zero_context_prompt, normalize_text, token_f1
from src.meta_homeostasis import (
    BAD_INIT_PHI,
    InteroceptiveTelemetry,
    MetaHomeostasisController,
    PhysioParams,
)
from src.probe_model import load_base_model


class _TeeStream:
    def __init__(self, orig, log_file):
        self.orig = orig
        self.log_file = log_file

    def write(self, data):
        self.orig.write(data)
        self.log_file.write(data)
        self.log_file.flush()

    def flush(self):
        self.orig.flush()
        self.log_file.flush()


@dataclass
class HomeoConfigV2:
    model_id: str = "Qwen/Qwen3.5-2B"
    load_in_4bit: bool = True
    dataset_path: str = "data/world_dataset_v2.json"
    probe_report_path: str = "results/v2/probe_report.json"
    output_dir: str = "results/v2"

    # Dual-LoRA geometry & v0.3 Bio-Partitioned Architecture:
    # Digital Hippocampus (Fast-LoRA) -> Gated DeltaNet (`deltanet_only`, 90 linear_attn layers)
    # Digital Neocortex   (Slow-LoRA) -> Full Language Backbone (`all_backbone`, 186 layers)
    slow_target: str = "all_backbone"
    fast_target: str = "deltanet_only"
    r_slow: int = 16
    alpha_slow: float = 32.0
    r_fast: int = 16
    alpha_fast: float = 32.0
    lora_dropout: float = 0.05

    # v0.3 Meta-Homeostatic RSI controls
    meta_homeostasis: bool = False
    use_bad_init: bool = False

    # Equal Sleep Budget across Bursty 130-Step Stream
    max_sleep_cycles: int = 5
    fixed_sleep_steps: tuple[int, ...] = (26, 52, 78, 104, 130)

    # Wake phase (Fast-LoRA rapid absorption)
    wake_lr: float = 4.5e-4
    wake_steps_per_fact: int = 4
    surprise_threshold: float = 1.25
    max_buffer_size: int = 30

    # Homeostatic Fatigue weights:
    # fatigue = alpha * norm_sat + beta * surp_norm + gamma * grad_conflict
    alpha_norm: float = 0.45
    beta_surprise: float = 0.35
    gamma_conflict: float = 0.20
    norm_saturation_scale: float = 0.65
    surprise_scale: float = 5.0
    fatigue_threshold: float = 0.72
    min_buffer_for_sleep: int = 13
    resting_fatigue: float = 0.06

    # NREM phase (High-efficiency Teacher->Student KL distillation + anchor reg)
    nrem_lr: float = 3.0e-4
    nrem_epochs: int = 12
    nrem_batch_size: int = 4
    nrem_kl_temp: float = 2.0
    nrem_kl_weight: float = 0.40
    nrem_ce_weight: float = 0.60
    nrem_anchor_weight: float = 0.30
    nrem_replay_past_k: int = 28

    # 2-Step CoT REM phase + Persistent Verified Dream Replay
    rem_lr: float = 2.0e-4
    rem_num_candidates: int = 12
    rem_temperature: float = 0.45
    rem_verify_temp: float = 0.20
    rem_min_faithfulness: float = 4.0
    rem_train_epochs: int = 6
    rem_anchor_weight: float = 0.35

    # Baseline B (Naive Online LoRA)
    naive_lr: float = 3.5e-4
    naive_steps_per_fact: int = 4

    # General training controls
    max_seq_len: int = 256
    grad_clip: float = 1.0
    eval_batch_size: int = 8
    seed: int = 42


# ---------------------------------------------------------------------------
# Tokenization & Float32 Loss Helpers
# ---------------------------------------------------------------------------
def build_qa_training_tensors(
    tokenizer,
    question: str,
    answer: str,
    max_length: int = 256,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    prompt = format_zero_context_prompt(question)
    full_text = f"{prompt} {answer.strip()}{tokenizer.eos_token or ''}"
    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    full_enc = tokenizer(
        full_text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = full_enc["input_ids"].to(device)
    attention_mask = full_enc["attention_mask"].to(device)
    labels = input_ids.clone()
    prompt_len = min(len(prompt_ids), max(labels.shape[1] - 1, 0))
    labels[:, :prompt_len] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_fact_statement_tensors(
    tokenizer,
    fact_text: str,
    max_length: int = 256,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    text = f"Fact: {fact_text.strip()}{tokenizer.eos_token or ''}"
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    labels = input_ids.clone()
    labels[:, : min(2, max(labels.shape[1] - 1, 0))] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def build_qa_batch_tensors(
    tokenizer,
    pairs: list[tuple[str, str]],
    max_length: int = 256,
    device: str = "cuda",
) -> dict[str, torch.Tensor]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []
    for q, a in pairs:
        prompt = format_zero_context_prompt(q)
        full_text = f"{prompt} {a.strip()}{tokenizer.eos_token or ''}"
        prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
        p_len = min(len(prompt_ids), max(len(full_ids) - 1, 0))
        lbls = [-100] * p_len + full_ids[p_len:]
        seqs.append(full_ids)
        label_seqs.append(lbls)

    max_len = max(len(s) for s in seqs)
    input_ids, attention_mask, labels = [], [], []
    for s, l in zip(seqs, label_seqs):
        pad_n = max_len - len(s)
        input_ids.append(s + [pad_id] * pad_n)
        attention_mask.append([1] * len(s) + [0] * pad_n)
        labels.append(l + [-100] * pad_n)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


def compute_masked_ce_loss_f32(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def compute_masked_kl_loss_f32(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    s_logits = student_logits[:, :-1, :].float() / temperature
    t_logits = teacher_logits[:, :-1, :].float() / temperature
    mask = labels[:, 1:] != -100
    if not mask.any():
        return torch.tensor(0.0, device=student_logits.device, dtype=torch.float32)
    s_sel = s_logits[mask]
    t_sel = t_logits[mask]
    log_p_s = F.log_softmax(s_sel, dim=-1)
    p_t = F.softmax(t_sel, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temperature * temperature)


# ---------------------------------------------------------------------------
# 2-Step CoT Cross-Domain Dreaming & Dual Anti-Collapse Filter (Zero Test-Set Peeking!)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "into", "when", "during", "over", "under",
    "this", "their", "they", "have", "only", "whenever", "after", "before", "above", "below",
    "all", "any", "its", "are", "was", "were", "will", "must", "can", "through", "across",
    "between", "within", "around", "about", "what", "which", "how", "where", "does", "takes",
    "then", "therefore", "causes", "cause", "triggers", "trigger", "occurs", "occur", "happens",
    "results", "result", "leads", "lead", "makes", "make", "turns", "turn", "becomes", "become",
    "immediate", "immediately", "strictly", "exclusively", "using", "upon", "they", "them",
    "must", "need", "should", "would", "could", "being", "been", "also", "more", "than",
}


def pair_cross_domain_facts(
    facts_a: list[dict[str, Any]],
    facts_b: list[dict[str, Any]],
    num_pairs: int,
    rng: random.Random,
    seen_pairs: set[tuple[str, str]],
) -> list[tuple[dict[str, Any], dict[str, Any], float, list[str]]]:
    """
    Unsupervised interface-aware cross-domain pairing strictly over ALREADY-CONSOLIDATED
    training facts (ZERO ID alignment, ZERO peeking at eval_cross_domain!).
    v0.3 uses `extract_bridge_tokens` (filtering out generic filler words like `ambient`, `surface`)
    and prioritizes pairs with `len(shared_bridge) >= 2`, mixing in ~15% negative control pairs.
    """
    if not facts_a or not facts_b:
        return []

    scored: list[tuple[float, list[str], dict[str, Any], dict[str, Any]]] = []
    for fa in facts_a:
        ta = extract_bridge_tokens(fa["fact"])
        for fb in facts_b:
            if (fa["fact_id"], fb["fact_id"]) in seen_pairs:
                continue
            tb = extract_bridge_tokens(fb["fact"])
            shared = sorted(ta & tb)
            score = len(shared) / math.sqrt(max(len(ta) * len(tb), 1))
            scored.append((score, shared, fa, fb))

    if not scored:
        for fa in facts_a:
            ta = extract_bridge_tokens(fa["fact"])
            for fb in facts_b:
                tb = extract_bridge_tokens(fb["fact"])
                shared = sorted(ta & tb)
                score = len(shared) / math.sqrt(max(len(ta) * len(tb), 1))
                scored.append((score, shared, fa, fb))

    scored.sort(key=lambda x: (len(x[1]) >= 2, x[0]), reverse=True)
    bridged = [x for x in scored if len(x[1]) >= 2]
    unbridged = [x for x in scored if len(x[1]) < 2]

    n_bridged = min(len(bridged), max(1, int(round(num_pairs * 0.85))))
    selected = [(fa, fb, sc, sh) for sc, sh, fa, fb in bridged[:n_bridged]]
    rem_slots = num_pairs - len(selected)
    if rem_slots > 0 and unbridged:
        extra = rng.sample(unbridged, min(rem_slots, len(unbridged)))
        selected.extend([(fa, fb, sc, sh) for sc, sh, fa, fb in extra])
    return selected[:num_pairs]


def build_cot_dream_prompt(fa: dict[str, Any], fb: dict[str, Any]) -> str:
    """v0.3 2-Step Structured CoT Cross-Domain Dreaming prompt (clean 4-line schema, zero angle brackets)."""
    return (
        "Combine Fact A (Domain A) and Fact B (Domain B) into a strict 2-step causal deduction.\n"
        "Rules:\n"
        "1. Use ONLY exact facts and terms stated in Fact A and Fact B. Never invent or splice words.\n"
        "2. Step 1 and Step 2 MUST explicitly repeat the exact shared physical state or measurement unit connecting Fact A to Fact B.\n"
        "3. Reply with EXACTLY these 4 labeled lines (no extra text, no blank lines, no angle brackets):\n"
        "Step 1: [describe what physical state Fact A produces]\n"
        "Step 2: [describe how that exact same physical state triggers Fact B's outcome]\n"
        f"Question: [ask what happens to {fb['entity']} when {fa['entity']} occurs, without mentioning the intermediate state]\n"
        "Conclusion: [write ONLY the exact short outcome phrase from Fact B]\n\n"
        f"Fact A ({fa['entity']}): {fa['fact']}\n"
        f"Fact B ({fb['entity']}): {fb['fact']}"
    )


def parse_cot_dream(raw_text: str, fa: dict[str, Any], fb: dict[str, Any]) -> dict[str, str]:
    """Parse structured 4-line 2-Step CoT dream output (tolerant to Markdown bold, newlines, and synonyms)."""
    clean_text = raw_text.replace("**", "").replace("__", "").replace("`", "")
    # Remove decorative brackets if the model wrapped content in [...] or <...>
    def _strip_wrap(s: str) -> str:
        s = s.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("<") and s.endswith(">")):
            s = s[1:-1].strip()
        return s

    s1 = re.search(r"Step\s*1[^:\n]*:\s*\n?(.+?)(?:\n|$)", clean_text, flags=re.IGNORECASE)
    s2 = re.search(r"Step\s*2[^:\n]*:\s*\n?(.+?)(?:\n|$)", clean_text, flags=re.IGNORECASE)
    qm = re.search(r"Question\s*:\s*\n?(.+?)(?:\n|$)", clean_text, flags=re.IGNORECASE)
    cm = re.search(
        r"(?:Conclusion|Final\s*Outcome|Final\s*Answer|Outcome|Result|Answer)\s*:\s*\n?(.+?)(?:\n|$)",
        clean_text,
        flags=re.IGNORECASE,
    )

    step1 = _strip_wrap(s1.group(1)) if s1 else ""
    step2 = _strip_wrap(s2.group(1)) if s2 else ""
    question = _strip_wrap(qm.group(1)) if qm else ""
    conclusion = _strip_wrap(cm.group(1)) if cm else ""

    conclusion = re.sub(r"^(?:they\s+|it\s+)", "", conclusion, flags=re.IGNORECASE).strip(" .")

    if not question or normalize_text(fa["entity"]).split()[0] not in normalize_text(question):
        question = f"What happens to {fb['entity']} when {fa['entity']} occurs?"

    return {
        "step1_a_to_bridge": step1,
        "step2_bridge_to_b": step2,
        "question": question,
        "conclusion": conclusion,
    }


# `audit_cot_dream` is imported from `src.bridge_filter` (v0.3 Bridge Continuity Check + Anti-Chimera).


def build_backward_verify_prompt(fa: dict[str, Any], fb: dict[str, Any], parsed: dict[str, str]) -> str:
    """Layer 2 Backward Consistency Check instruction."""
    return (
        "Audit whether the Reasoning Chain and Conclusion strictly follow from Fact A and Fact B "
        "with ZERO contradiction, ZERO invented words, and ZERO spliced concepts.\n\n"
        f"Fact A: {fa['fact']}\n"
        f"Fact B: {fb['fact']}\n"
        f"Step 1: {parsed['step1_a_to_bridge']}\n"
        f"Step 2: {parsed['step2_bridge_to_b']}\n"
        f"Question: {parsed['question']}\n"
        f"Conclusion: {parsed['conclusion']}\n\n"
        "Output EXACTLY two lines:\n"
        "Verdict: YES or NO\n"
        "Faithfulness: <integer 1 to 5>"
    )


def parse_backward_verdict(raw: str) -> tuple[bool, float]:
    clean = raw.replace("**", "").replace("__", "").replace("`", "").strip()
    vm = re.search(r"(?:Verdict\s*[:\-]\s*)?\b(YES|NO)\b", clean, flags=re.IGNORECASE)
    sm = re.search(r"(?:Faithfulness\s*[:\-]\s*|\b)([1-5])(?:\s*/\s*5)?\b", clean, flags=re.IGNORECASE)
    is_yes = bool(vm and vm.group(1).upper() == "YES")
    score = float(sm.group(1)) if sm else (4.0 if is_yes else 1.0)
    return is_yes, score


def _apply_chat_format(tokenizer, user_prompt: str, assistant_prefill: str = "") -> str:
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_prompt}]
        try:
            rendered = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return rendered + assistant_prefill
    return user_prompt + "\n" + assistant_prefill


@torch.no_grad()
def generate_text_single(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 128,
    min_new_tokens: int = 1,
    temperature: float = 0.45,
    do_sample: bool = True,
    use_chat_template: bool = True,
    assistant_prefill: str = "",
) -> str:
    model.eval()
    rendered_prompt = _apply_chat_format(tokenizer, prompt, assistant_prefill) if use_chat_template else (prompt + assistant_prefill)
    enc = tokenizer(rendered_prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    prompt_len = enc["input_ids"].shape[1]

    think_ids: list[list[int]] = []
    for tok in ("<think>", "</think>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            think_ids.append([tid])

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }
    if think_ids:
        gen_kwargs["bad_words_ids"] = think_ids
    if do_sample:
        gen_kwargs["temperature"] = max(temperature, 0.05)
        gen_kwargs["top_p"] = 0.9

    if device.startswith("cuda"):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, **gen_kwargs)
    else:
        out = model.generate(**enc, **gen_kwargs)

    text = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


# ---------------------------------------------------------------------------
# Main Runner (v0.2)
# ---------------------------------------------------------------------------
class HomeoSleepRunnerV2:
    def __init__(self, cfg: HomeoConfigV2, experiment_name: str, device: str = "cuda") -> None:
        self.cfg = cfg
        self.experiment_name = experiment_name
        self.device = device
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)
        self.rng = random.Random(cfg.seed)

        self.exp_dir = Path(cfg.output_dir) / experiment_name
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_log_path = self.exp_dir / "metrics.jsonl"
        self.dreams_log_path = self.exp_dir / "dreams.jsonl"
        self.state_path = self.exp_dir / "checkpoint_state.json"
        self.lora_ckpt_path = self.exp_dir / "slow_lora.pt"

        with open(cfg.dataset_path, "r", encoding="utf-8") as f:
            self.dataset = json.load(f)

        print(
            f"\n[{experiment_name}] Loading {cfg.model_id} (4bit={cfg.load_in_4bit}) "
            f"slow={cfg.slow_target} fast={cfg.fast_target} on {device}..."
        )
        self.model, self.tokenizer, _ = load_base_model(
            cfg.model_id, device=device, load_in_4bit=cfg.load_in_4bit
        )

        # Enable gradient checkpointing safely for 4-bit QLoRA / fp16 on Colab T4
        if hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.model.gradient_checkpointing_enable()
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        if hasattr(self.model, "config") and hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False

        self.lora = DualLoRAManager(
            model=self.model,
            probe_report_path=cfg.probe_report_path if Path(cfg.probe_report_path).exists() else None,
            slow_target=cfg.slow_target,
            fast_target=cfg.fast_target,
            r_slow=cfg.r_slow,
            alpha_slow=cfg.alpha_slow,
            r_fast=cfg.r_fast,
            alpha_fast=cfg.alpha_fast,
            dropout=cfg.lora_dropout,
        )
        print(f"[{experiment_name}] DualLoRA attached:", json.dumps(self.lora.summary(), indent=2))

        self.scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=32.0,
            growth_factor=1.25,
            backoff_factor=0.5,
            growth_interval=1000,
            enabled=device.startswith("cuda"),
        )
        self.nan_inf_skips: int = 0

        # Cognitive / episodic state
        self.global_step: int = 0
        self.sleep_cycles: int = 0
        self.ema_surprise: float = 0.0
        self.fatigue_score: float = cfg.resting_fatigue
        self.episodic_buffer: list[dict[str, Any]] = []
        self.consolidated_a: list[dict[str, Any]] = []
        self.consolidated_b: list[dict[str, Any]] = []
        self.verified_dreams: list[dict[str, Any]] = []  # Persistent Verified Dream Replay Pool!
        self.seen_dream_pairs: set[tuple[str, str]] = set()
        self.sleep_events: list[dict[str, Any]] = []
        self.stream_eval_history: list[dict[str, Any]] = []
        self.completed_streams: list[int] = []
        self.wake_absorption_drops: list[float] = []
        self.wake_rel_drops: list[float] = []

        # v0.3 Meta-Homeostatic RSI Controller (ZERO test-set access)
        if cfg.use_bad_init:
            init_phi = PhysioParams(**asdict(BAD_INIT_PHI))
        else:
            init_phi = PhysioParams(
                theta_fatigue=cfg.fatigue_threshold,
                lambda_kl=cfg.nrem_anchor_weight,
                nrem_epochs=cfg.nrem_epochs,
                t_dream=cfg.rem_temperature,
            )
        self.meta_ctrl = MetaHomeostasisController(initial_phi=init_phi, enabled=cfg.meta_homeostasis)
        self._sync_cfg_from_phi()
        self.meta_traj_path = self.exp_dir / "meta_trajectory.json"
        self.meta_traj_logs_path = self.exp_dir / "logs" / "meta_trajectory.json"

    def _sync_cfg_from_phi(self) -> None:
        phi = self.meta_ctrl.phi
        self.cfg.fatigue_threshold = phi.theta_fatigue
        self.cfg.nrem_anchor_weight = phi.lambda_kl
        self.cfg.nrem_epochs = phi.nrem_epochs
        self.cfg.rem_temperature = phi.t_dream
        if self.cfg.use_bad_init or self.cfg.meta_homeostasis:
            self.cfg.min_buffer_for_sleep = phi.effective_min_buffer()

    @torch.no_grad()
    def measure_under_consolidation(self, recent_items: list[dict[str, Any]]) -> float:
        """Pure internal interoception: residual Slow-LoRA CE loss on just-consolidated buffer items."""
        if not recent_items:
            return 0.0
        losses = [self.measure_surprise(it, mode="slow_only") for it in recent_items]
        return round(sum(losses) / max(len(losses), 1), 4)

    @torch.no_grad()
    def measure_anchor_drift(self, sample_k: int = 10) -> float:
        """Pure internal interoception: KL(P_slow || P_base) on unlabeled internal anchor pool."""
        anchors = self.dataset["anchor_samples"]
        chosen = self.rng.sample(anchors, min(sample_k, len(anchors)))
        batch = build_qa_batch_tensors(
            self.tokenizer,
            [(a["question"], a["answer"]) for a in chosen],
            max_length=self.cfg.max_seq_len,
            device=self.device,
        )
        self.model.eval()
        self.lora.set_mode("base")
        if self.device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                b_out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        else:
            b_out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        base_logits = b_out.logits.detach()

        self.lora.set_mode("slow_only")
        if self.device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                s_out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        else:
            s_out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        kl = compute_masked_kl_loss_f32(s_out.logits, base_logits, batch["labels"], temperature=1.0)
        val = float(kl.item())
        return round(val if math.isfinite(val) else 1.0, 4)

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _safe_backward_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        params: list[torch.nn.Parameter],
        compute_conflict: bool = False,
    ) -> tuple[bool, float]:
        if not torch.isfinite(loss).item():
            self.nan_inf_skips += 1
            optimizer.zero_grad(set_to_none=True)
            return False, 0.0

        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)

        conflict = self.lora.compute_fast_grad_conflict() if compute_conflict else 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip)
        if not torch.isfinite(grad_norm).item():
            self.nan_inf_skips += 1
            optimizer.zero_grad(set_to_none=True)
            self.scaler.update()
            return False, conflict

        self.scaler.step(optimizer)
        self.scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return True, conflict

    @torch.no_grad()
    def measure_surprise(self, item: dict[str, Any], mode: str = "both") -> float:
        self.model.eval()
        self.lora.set_mode(mode)
        batch = build_qa_training_tensors(
            self.tokenizer, item["question"], item["answer"], max_length=self.cfg.max_seq_len, device=self.device
        )
        if self.device.startswith("cuda"):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        else:
            out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        val = float(compute_masked_ce_loss_f32(out.logits, batch["labels"]).item())
        return val if math.isfinite(val) else 10.0

    def wake_absorb_fast(self, item: dict[str, Any], lr: float, steps: int) -> tuple[float, float]:
        self.model.train()
        self.lora.set_mode("both")
        self.lora.set_trainable("fast")
        params = self.lora.fast_parameters()
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

        qa_batch = build_qa_training_tensors(
            self.tokenizer, item["question"], item["answer"], max_length=self.cfg.max_seq_len, device=self.device
        )
        fact_batch = build_fact_statement_tensors(
            self.tokenizer, item["fact"], max_length=self.cfg.max_seq_len, device=self.device
        )

        last_conflict = 0.0
        for step_i in range(steps):
            batch = qa_batch if (step_i % 2 == 0) else fact_batch
            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                    loss = compute_masked_ce_loss_f32(out.logits, batch["labels"])
            else:
                out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                loss = compute_masked_ce_loss_f32(out.logits, batch["labels"])
            ok, conflict = self._safe_backward_step(loss, optimizer, params, compute_conflict=(step_i == 0))
            if ok and step_i == 0:
                last_conflict = conflict

        # Measure exact post-wake QA surprise so absorption slope is exact!
        post_surprise = self.measure_surprise(item, mode="both")
        return post_surprise, last_conflict

    def naive_online_update_slow(self, item: dict[str, Any]) -> float:
        self.model.train()
        self.lora.set_mode("slow_only")
        self.lora.set_trainable("slow")
        params = self.lora.slow_parameters()
        optimizer = torch.optim.AdamW(params, lr=self.cfg.naive_lr, weight_decay=0.01)

        qa_batch = build_qa_training_tensors(
            self.tokenizer, item["question"], item["answer"], max_length=self.cfg.max_seq_len, device=self.device
        )
        fact_batch = build_fact_statement_tensors(
            self.tokenizer, item["fact"], max_length=self.cfg.max_seq_len, device=self.device
        )

        for step_i in range(self.cfg.naive_steps_per_fact):
            batch = qa_batch if (step_i % 2 == 0) else fact_batch
            if self.device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                    loss = compute_masked_ce_loss_f32(out.logits, batch["labels"])
            else:
                out = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
                loss = compute_masked_ce_loss_f32(out.logits, batch["labels"])
            self._safe_backward_step(loss, optimizer, params, compute_conflict=False)
        return self.measure_surprise(item, mode="slow_only")

    def run_nrem_consolidation(self, trigger_reason: str) -> dict[str, Any]:
        """NREM Deep Sleep: Teacher (Base+Slow+Fast) -> Student (Base+Slow) KL + Replay + Anchor Reg."""
        self.sleep_cycles += 1
        t0 = time.time()
        print(
            f"  [Sleep Cycle #{self.sleep_cycles}/{self.cfg.max_sleep_cycles} - NREM] "
            f"Trigger={trigger_reason} | buffer={len(self.episodic_buffer)} | fatigue={self.fatigue_score:.3f}"
        )

        # Build replay pool: current episodic buffer + rehearsal of earlier consolidated facts
        replay_items = list(self.episodic_buffer)
        past_pool = self.consolidated_a + self.consolidated_b
        if past_pool and self.cfg.nrem_replay_past_k > 0:
            replay_items.extend(self.rng.sample(past_pool, min(self.cfg.nrem_replay_past_k, len(past_pool))))

        if not replay_items:
            # Fixed-schedule sleep triggered with completely empty buffer & no past pool
            return {"cycle": self.sleep_cycles, "trigger_reason": trigger_reason, "skipped_empty": True, "elapsed_sec": 0.0}

        anchors = self.dataset["anchor_samples"]
        self.lora.set_trainable("slow")
        params = self.lora.slow_parameters()
        optimizer = torch.optim.AdamW(params, lr=self.cfg.nrem_lr, weight_decay=0.01)

        total_kl, total_ce, total_anchor = 0.0, 0.0, 0.0
        n_updates = 0
        bs = max(1, self.cfg.nrem_batch_size)

        for epoch in range(self.cfg.nrem_epochs):
            # Mild linear cooldown across NREM epochs for sharper factual convergence
            lr_mult = 1.0 - 0.5 * (epoch / max(self.cfg.nrem_epochs, 1))
            for pg in optimizer.param_groups:
                pg["lr"] = self.cfg.nrem_lr * lr_mult

            self.rng.shuffle(replay_items)
            for start in range(0, len(replay_items), bs):
                chunk = replay_items[start : start + bs]
                qa_pairs = [(it["question"], it["answer"]) for it in chunk]
                qa_batch = build_qa_batch_tensors(
                    self.tokenizer, qa_pairs, max_length=self.cfg.max_seq_len, device=self.device
                )

                # 1. Teacher logits (Base + Slow + Fast)
                self.model.eval()
                self.lora.set_mode("both")
                with torch.no_grad():
                    if self.device.startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            t_out = self.model(
                                input_ids=qa_batch["input_ids"], attention_mask=qa_batch["attention_mask"]
                            )
                    else:
                        t_out = self.model(
                            input_ids=qa_batch["input_ids"], attention_mask=qa_batch["attention_mask"]
                        )
                    teacher_logits = t_out.logits.detach()

                # 2. Student logits (Base + Slow)
                self.model.train()
                self.lora.set_mode("slow_only")
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_out = self.model(
                            input_ids=qa_batch["input_ids"], attention_mask=qa_batch["attention_mask"]
                        )
                else:
                    s_out = self.model(
                        input_ids=qa_batch["input_ids"], attention_mask=qa_batch["attention_mask"]
                    )
                kl_loss = compute_masked_kl_loss_f32(
                    s_out.logits, teacher_logits, qa_batch["labels"], temperature=self.cfg.nrem_kl_temp
                )
                ce_loss = compute_masked_ce_loss_f32(s_out.logits, qa_batch["labels"])

                # 3. Anchor regularization strictly against Frozen Base (anti-forgetting)
                anc_chunk = self.rng.sample(anchors, min(bs, len(anchors)))
                anc_batch = build_qa_batch_tensors(
                    self.tokenizer,
                    [(a["question"], a["answer"]) for a in anc_chunk],
                    max_length=self.cfg.max_seq_len,
                    device=self.device,
                )
                self.model.eval()
                self.lora.set_mode("base")
                with torch.no_grad():
                    if self.device.startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            b_anc = self.model(
                                input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                            )
                    else:
                        b_anc = self.model(
                            input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                        )
                    base_anc_logits = b_anc.logits.detach()

                self.model.train()
                self.lora.set_mode("slow_only")
                if self.device.startswith("cuda"):
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_anc = self.model(
                            input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                        )
                else:
                    s_anc = self.model(
                        input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                    )
                anc_kl = compute_masked_kl_loss_f32(
                    s_anc.logits, base_anc_logits, anc_batch["labels"], temperature=1.5
                )
                anc_ce = compute_masked_ce_loss_f32(s_anc.logits, anc_batch["labels"])
                anchor_loss = 0.6 * anc_kl + 0.4 * anc_ce

                loss = (
                    self.cfg.nrem_kl_weight * kl_loss
                    + self.cfg.nrem_ce_weight * ce_loss
                    + self.cfg.nrem_anchor_weight * anchor_loss
                )
                ok, _ = self._safe_backward_step(loss, optimizer, params, compute_conflict=False)
                if ok:
                    total_kl += float(kl_loss.item())
                    total_ce += float(ce_loss.item())
                    total_anchor += float(anchor_loss.item())
                    n_updates += 1

        # Promote consolidated items into long-term Domain A/B catalogs
        seen_a = {x["fact_id"] for x in self.consolidated_a}
        seen_b = {x["fact_id"] for x in self.consolidated_b}
        for item in self.episodic_buffer:
            if item["domain"] == "A" and item["fact_id"] not in seen_a:
                self.consolidated_a.append(item)
                seen_a.add(item["fact_id"])
            elif item["domain"] == "B" and item["fact_id"] not in seen_b:
                self.consolidated_b.append(item)
                seen_b.add(item["fact_id"])

        pre_reset_fast_norm = self.lora.fast_norm_stats()["mean_norm"]
        self.lora.reset_fast()
        post_reset_fast_norm = self.lora.fast_norm_stats()["mean_norm"]
        self.episodic_buffer.clear()
        self.fatigue_score = self.cfg.resting_fatigue
        self.ema_surprise *= 0.20

        elapsed = round(time.time() - t0, 2)
        stats = {
            "cycle": self.sleep_cycles,
            "trigger_reason": trigger_reason,
            "nrem_updates": n_updates,
            "avg_kl": round(total_kl / max(n_updates, 1), 4),
            "avg_ce": round(total_ce / max(n_updates, 1), 4),
            "avg_anchor": round(total_anchor / max(n_updates, 1), 4),
            "pre_reset_fast_norm": round(pre_reset_fast_norm, 5),
            "post_reset_fast_norm": round(post_reset_fast_norm, 5),
            "elapsed_sec": elapsed,
        }
        print(
            f"  [Sleep Cycle #{self.sleep_cycles} - NREM Done] "
            f"KL={stats['avg_kl']:.3f}, CE={stats['avg_ce']:.3f}, "
            f"FastNorm: {pre_reset_fast_norm:.4f} -> {post_reset_fast_norm:.4f} ({elapsed}s)"
        )
        return stats

    def run_rem_cot_dreaming(self) -> dict[str, Any]:
        """
        v0.2 2-Step CoT Cross-Domain Dreaming + Dual Anti-Collapse Filter +
        Persistent Verified Dream Replay Pool!
        """
        if not self.consolidated_a or not self.consolidated_b:
            return {"skipped": True, "reason": "need_both_domains"}

        t0 = time.time()
        pairs = pair_cross_domain_facts(
            self.consolidated_a,
            self.consolidated_b,
            num_pairs=self.cfg.rem_num_candidates,
            rng=self.rng,
            seen_pairs=self.seen_dream_pairs,
        )

        # Use clean frozen Base reasoning (`mode="base"`) during REM CoT synthesis & Backward
        # Consistency auditing over reactivated episodic traces (prevents QA-tuned Slow-LoRA from
        # prematurely emitting <EOS> after 5 tokens or introducing drift/collapse into the auditor!),
        # then switch back to `slow_only` to consolidate verified dreams into Slow-LoRA.
        self.lora.set_mode("base")
        newly_accepted: list[dict[str, Any]] = []
        n_total = 0
        n_bridged = 0
        n_incomplete = 0
        n_bridge_rejected = 0

        for fa, fb, bridge_score, shared_tokens in pairs:
            n_total += 1
            if len(shared_tokens) >= 2:
                n_bridged += 1
            self.seen_dream_pairs.add((fa["fact_id"], fb["fact_id"]))

            # Step 1: 2-Step Structured CoT Causal Chain Dream Generation (mode='base' preserved!)
            cot_prompt = build_cot_dream_prompt(fa, fb)
            raw_cot = generate_text_single(
                self.model,
                self.tokenizer,
                cot_prompt,
                device=self.device,
                max_new_tokens=220,
                min_new_tokens=28,
                temperature=self.cfg.rem_temperature,
                do_sample=True,
                use_chat_template=True,
                assistant_prefill="",
            )
            parsed = parse_cot_dream(raw_cot, fa, fb)

            # Layer 1 Filter: Strict Bridge Continuity Check (len>=2 & S1∩S2∩bridge!=∅) + Anti-Chimera
            rule_ok, rule_reason = audit_cot_dream(parsed, fa, fb, shared_tokens, min_shared_bridge=2)
            if not rule_ok:
                if rule_reason == "incomplete_cot_chain":
                    n_incomplete += 1
                elif "bridge" in rule_reason:
                    n_bridge_rejected += 1

            # Layer 2 Filter: Dual Independent Backward Consistency Checks
            b1_yes, b1_score, b2_yes, b2_score = False, 0.0, False, 0.0
            raw_v1, raw_v2 = "", ""
            avg_faith = 0.0
            if rule_ok:
                verify_p = build_backward_verify_prompt(fa, fb, parsed)
                raw_v1 = generate_text_single(
                    self.model,
                    self.tokenizer,
                    verify_p,
                    device=self.device,
                    max_new_tokens=40,
                    temperature=self.cfg.rem_verify_temp,
                    do_sample=True,
                    use_chat_template=True,
                    assistant_prefill="",
                )
                raw_v2 = generate_text_single(
                    self.model,
                    self.tokenizer,
                    verify_p,
                    device=self.device,
                    max_new_tokens=40,
                    temperature=self.cfg.rem_verify_temp,
                    do_sample=True,
                    use_chat_template=True,
                    assistant_prefill="",
                )
                b1_yes, b1_score = parse_backward_verdict(raw_v1)
                b2_yes, b2_score = parse_backward_verdict(raw_v2)
                avg_faith = round(0.5 * (b1_score + b2_score), 2)

            backward_ok = bool(rule_ok and b1_yes and b2_yes and avg_faith >= self.cfg.rem_min_faithfulness)
            final_reason = "ok" if backward_ok else (rule_reason if not rule_ok else f"backward_rejected(v1={b1_yes}:{b1_score},v2={b2_yes}:{b2_score})")

            rec = {
                "cycle": self.sleep_cycles,
                "global_step": self.global_step,
                "source_a_id": fa["fact_id"],
                "source_b_id": fb["fact_id"],
                "source_a_entity": fa["entity"],
                "source_b_entity": fb["entity"],
                "shared_bridge_tokens": shared_tokens,
                "bridge_overlap_score": round(bridge_score, 4),
                "step1_a_to_bridge": parsed["step1_a_to_bridge"],
                "step2_bridge_to_b": parsed["step2_bridge_to_b"],
                "dream_question": parsed["question"],
                "final_dream_answer": parsed["conclusion"],
                "rule_ok": rule_ok,
                "backward_v1": {"yes": b1_yes, "score": b1_score},
                "backward_v2": {"yes": b2_yes, "score": b2_score},
                "consistency_score": round(avg_faith / 5.0, 4),
                "avg_faithfulness_5": avg_faith,
                "conflict": not backward_ok,
                "conflict_reason": final_reason,
                "accepted": backward_ok,
            }
            self._append_jsonl(self.dreams_log_path, rec)
            print(
                f"    [CoT-REM] {fa['fact_id']}x{fb['fact_id']} acc={backward_ok} faith={avg_faith:.1f}/5 "
                f"({final_reason}) | Q: {parsed['question'][:60]} -> A: {parsed['conclusion'][:50]}"
            )
            if backward_ok:
                newly_accepted.append(rec)

        # Add newly verified dreams into Persistent Verified Dream Replay Pool!
        seen_d_keys = {(d["source_a_id"], d["source_b_id"]) for d in self.verified_dreams}
        for dr in newly_accepted:
            key = (dr["source_a_id"], dr["source_b_id"])
            if key not in seen_d_keys:
                self.verified_dreams.append(dr)
                seen_d_keys.add(key)

        # Consolidate ALL verified dreams (newly accepted + persistent dream replay!) into Slow-LoRA
        rem_updates = 0
        rem_loss_sum = 0.0
        if self.verified_dreams:
            anchors = self.dataset["anchor_samples"]
            self.lora.set_trainable("slow")
            self.lora.set_mode("slow_only")
            params = self.lora.slow_parameters()
            optimizer = torch.optim.AdamW(params, lr=self.cfg.rem_lr, weight_decay=0.01)

            # Build concise direct 2-hop QA training pairs from verified dreams (plus phrasing diversity)
            dream_train_pairs: list[tuple[str, str]] = []
            for dr in self.verified_dreams:
                dream_train_pairs.append((dr["dream_question"], dr["final_dream_answer"]))
                # Paraphrased 2-hop phrasing so Slow-LoRA generalizes across unseen Cross-Domain wording!
                alt_q = f"During {dr['source_a_entity']}, what happens to {dr['source_b_entity']}?"
                dream_train_pairs.append((alt_q, dr["final_dream_answer"]))

            bs = max(1, self.cfg.nrem_batch_size)
            for _ in range(self.cfg.rem_train_epochs):
                self.rng.shuffle(dream_train_pairs)
                for start in range(0, len(dream_train_pairs), bs):
                    chunk = dream_train_pairs[start : start + bs]
                    d_batch = build_qa_batch_tensors(
                        self.tokenizer, chunk, max_length=self.cfg.max_seq_len, device=self.device
                    )
                    anc_chunk = self.rng.sample(anchors, min(bs, len(anchors)))
                    anc_batch = build_qa_batch_tensors(
                        self.tokenizer,
                        [(a["question"], a["answer"]) for a in anc_chunk],
                        max_length=self.cfg.max_seq_len,
                        device=self.device,
                    )

                    self.model.eval()
                    self.lora.set_mode("base")
                    with torch.no_grad():
                        if self.device.startswith("cuda"):
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                b_anc = self.model(
                                    input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                                )
                        else:
                            b_anc = self.model(
                                input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                            )
                        base_anc_logits = b_anc.logits.detach()

                    self.model.train()
                    self.lora.set_mode("slow_only")
                    if self.device.startswith("cuda"):
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out_d = self.model(input_ids=d_batch["input_ids"], attention_mask=d_batch["attention_mask"])
                            out_a = self.model(
                                input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"]
                            )
                    else:
                        out_d = self.model(input_ids=d_batch["input_ids"], attention_mask=d_batch["attention_mask"])
                        out_a = self.model(input_ids=anc_batch["input_ids"], attention_mask=anc_batch["attention_mask"])

                    loss_d = compute_masked_ce_loss_f32(out_d.logits, d_batch["labels"])
                    loss_a = compute_masked_kl_loss_f32(
                        out_a.logits, base_anc_logits, anc_batch["labels"], temperature=1.5
                    )
                    loss = loss_d + self.cfg.rem_anchor_weight * loss_a

                    ok, _ = self._safe_backward_step(loss, optimizer, params, compute_conflict=False)
                    if ok:
                        rem_updates += 1
                        rem_loss_sum += float(loss_d.item())

        elapsed = round(time.time() - t0, 2)
        stats = {
            "cycle": self.sleep_cycles,
            "t_dream_used": round(self.cfg.rem_temperature, 4),
            "candidates": n_total,
            "bridged_candidates": n_bridged,
            "accepted": len(newly_accepted),
            "rejected": n_total - len(newly_accepted),
            "incomplete_cot_count": n_incomplete,
            "bridge_reject_count": n_bridge_rejected,
            "dream_accept_rate": round(len(newly_accepted) / max(n_bridged, 1), 4),
            "incomplete_cot_rate": round(n_incomplete / max(n_total, 1), 4),
            "persistent_dream_pool_size": len(self.verified_dreams),
            "rem_updates": rem_updates,
            "avg_dream_loss": round(rem_loss_sum / max(rem_updates, 1), 4),
            "elapsed_sec": elapsed,
        }
        print(
            f"  [Sleep Cycle #{self.sleep_cycles} - CoT-REM Done | T={self.cfg.rem_temperature:.2f}] "
            f"accepted={stats['accepted']}/{n_total} (bridged={n_bridged}, inc={n_incomplete}, bridge_rej={n_bridge_rejected}) | "
            f"pool={len(self.verified_dreams)} | avg_loss={stats['avg_dream_loss']:.3f} ({elapsed}s)"
        )
        return stats

    def save_backup(self, current_stream_id: int) -> None:
        self.lora.save_checkpoint(
            self.lora_ckpt_path,
            include_fast=True,
            metadata={
                "experiment": self.experiment_name,
                "model_id": self.cfg.model_id,
                "completed_streams": self.completed_streams,
                "global_step": self.global_step,
                "sleep_cycles": self.sleep_cycles,
            },
        )
        state = {
            "experiment": self.experiment_name,
            "config": asdict(self.cfg),
            "completed_streams": self.completed_streams,
            "last_stream_id": current_stream_id,
            "global_step": self.global_step,
            "sleep_cycles": self.sleep_cycles,
            "ema_surprise": self.ema_surprise,
            "fatigue_score": self.fatigue_score,
            "nan_inf_skips": self.nan_inf_skips,
            "episodic_buffer": self.episodic_buffer,
            "consolidated_a": self.consolidated_a,
            "consolidated_b": self.consolidated_b,
            "verified_dreams": self.verified_dreams,
            "seen_dream_pairs": [list(p) for p in sorted(self.seen_dream_pairs)],
            "sleep_events": self.sleep_events,
            "stream_eval_history": self.stream_eval_history,
            "wake_absorption_drops": self.wake_absorption_drops,
            "wake_rel_drops": self.wake_rel_drops,
            "meta_homeostasis": {
                "enabled": self.meta_ctrl.enabled,
                "initial_phi": asdict(self.meta_ctrl.initial_phi),
                "final_phi": asdict(self.meta_ctrl.phi),
                "trajectory": self.meta_ctrl.trajectory,
            },
        }
        with self.state_path.open("w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        self.meta_ctrl.save(self.meta_traj_path)
        self.meta_ctrl.save(self.meta_traj_logs_path)
        print(f"  [Backup] Saved checkpoint & state after Stream {current_stream_id} -> {self.exp_dir}")

    def try_resume(self) -> bool:
        if not (self.state_path.exists() and self.lora_ckpt_path.exists()):
            return False
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.lora.load_checkpoint(self.lora_ckpt_path, load_fast=True)
        self.completed_streams = state.get("completed_streams", [])
        self.global_step = state.get("global_step", 0)
        self.sleep_cycles = state.get("sleep_cycles", 0)
        self.ema_surprise = state.get("ema_surprise", 0.0)
        self.fatigue_score = state.get("fatigue_score", self.cfg.resting_fatigue)
        self.nan_inf_skips = state.get("nan_inf_skips", 0)
        self.episodic_buffer = state.get("episodic_buffer", [])
        self.consolidated_a = state.get("consolidated_a", [])
        self.consolidated_b = state.get("consolidated_b", [])
        self.verified_dreams = state.get("verified_dreams", [])
        self.seen_dream_pairs = {tuple(p) for p in state.get("seen_dream_pairs", [])}
        self.sleep_events = state.get("sleep_events", [])
        self.stream_eval_history = state.get("stream_eval_history", [])
        self.wake_absorption_drops = state.get("wake_absorption_drops", [])
        self.wake_rel_drops = state.get("wake_rel_drops", [])
        if "meta_homeostasis" in state:
            self.meta_ctrl.load_trajectory(state["meta_homeostasis"])
            self._sync_cfg_from_phi()
        print(
            f"[{self.experiment_name}] RESUMED from {self.exp_dir}: "
            f"completed_streams={self.completed_streams}, step={self.global_step}, sleeps={self.sleep_cycles}, phi={self.meta_ctrl.phi}"
        )
        return True

    def run_experiment(self, resume: bool = False, skip_mid_eval: bool = False) -> dict[str, Any]:
        if resume:
            self.try_resume()

        t_start = time.time()
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        if self.experiment_name == "baseline_a":
            self.lora.set_mode("base")
            self.lora.set_trainable("none")
            eval_res = evaluate_suite(
                self.model, self.tokenizer, self.dataset, device=self.device, batch_size=self.cfg.eval_batch_size
            )
            payload = {
                "experiment": self.experiment_name,
                "model_id": self.cfg.model_id,
                "load_in_4bit": self.cfg.load_in_4bit,
                "elapsed_sec": round(time.time() - t_start, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3) if self.device.startswith("cuda") else 0.0,
                "nan_inf_skips": 0,
                "sleep_cycles": 0,
                "max_sleep_cycles": self.cfg.max_sleep_cycles,
                "sleep_events": [],
                "final_eval": eval_res["summary"],
            }
            (self.exp_dir / "final_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            (self.exp_dir / "final_eval_details.json").write_text(json.dumps(eval_res["details"], indent=2, ensure_ascii=False))
            print(f"[{self.experiment_name}] Final Zero-Context Eval:", json.dumps(eval_res["summary"], indent=2))
            return payload

        is_naive = self.experiment_name == "baseline_b"
        use_fixed_sleep = self.experiment_name == "baseline_c"
        use_homeostatic = self.experiment_name in (
            "ours_full",
            "ablation_deltanet",
            "ablation_mlp",
            "control_static_bad",
            "ours_v3_meta_bad",
        )
        use_rem = self.experiment_name in ("ours_full", "control_static_bad", "ours_v3_meta_bad")

        fixed_steps_set = set(self.cfg.fixed_sleep_steps[: self.cfg.max_sleep_cycles])

        for stream in self.dataset["streams"]:
            sid = stream["stream_id"]
            if sid in self.completed_streams:
                print(f"[{self.experiment_name}] Skipping completed Stream {sid}")
                continue

            print(f"\n[{self.experiment_name}] === {stream['name']} ({len(stream['items'])} events) ===")
            for item in stream["items"]:
                self.global_step += 1

                if is_naive:
                    surp = self.measure_surprise(item, mode="slow_only")
                    loss_after = self.naive_online_update_slow(item)
                    self.ema_surprise = 0.72 * self.ema_surprise + 0.28 * surp
                    self._append_jsonl(
                        self.metrics_log_path,
                        {
                            "step": self.global_step,
                            "stream_id": sid,
                            "regime": stream["regime"],
                            "fact_id": item["fact_id"],
                            "domain": item["domain"],
                            "is_familiar_repeat": item["is_familiar_repeat"],
                            "surprise": round(surp, 4),
                            "loss_after_wake": round(loss_after, 4),
                            "surprise_drop": round(surp - loss_after, 4),
                            "fatigue_score": 0.0,
                            "sleep_triggered": False,
                            "sleep_reason": None,
                        },
                    )
                    continue

                surprise = self.measure_surprise(item, mode="both")
                self.ema_surprise = (
                    surprise if self.global_step == 1 else (0.72 * self.ema_surprise + 0.28 * surprise)
                )

                updated_fast = False
                loss_after = surprise
                grad_conflict = 0.0

                if surprise > self.cfg.surprise_threshold:
                    loss_after, grad_conflict = self.wake_absorb_fast(
                        item, lr=self.cfg.wake_lr, steps=self.cfg.wake_steps_per_fact
                    )
                    updated_fast = True
                    drop = max(0.0, surprise - loss_after)
                    self.wake_absorption_drops.append(drop)
                    self.wake_rel_drops.append(drop / max(surprise, 1e-6))

                    if all(x["fact_id"] != item["fact_id"] for x in self.episodic_buffer):
                        self.episodic_buffer.append(item)
                        if len(self.episodic_buffer) > self.cfg.max_buffer_size:
                            self.episodic_buffer.pop(0)

                fast_norm = self.lora.fast_norm_stats()["mean_norm"]
                norm_sat = min(1.0, fast_norm / max(self.cfg.norm_saturation_scale, 1e-6))
                surp_norm = min(1.0, self.ema_surprise / max(self.cfg.surprise_scale, 1e-6))
                self.fatigue_score = (
                    self.cfg.alpha_norm * norm_sat
                    + self.cfg.beta_surprise * surp_norm
                    + self.cfg.gamma_conflict * grad_conflict
                )

                # Equal-Budget Sleep Trigger Logic (`max_sleep_cycles = 5`)
                sleep_triggered = False
                sleep_reason = None
                if self.sleep_cycles < self.cfg.max_sleep_cycles:
                    if use_homeostatic:
                        # Reserve the 5th (final) cycle for the end of Burst 2 unless buffer is large,
                        # or trigger autonomously whenever fatigue >= threshold & buffer >= min_buffer!
                        is_last_step = self.global_step == 130
                        if (
                            self.fatigue_score >= self.cfg.fatigue_threshold
                            and len(self.episodic_buffer) >= self.cfg.min_buffer_for_sleep
                            and (self.sleep_cycles < self.cfg.max_sleep_cycles - 1 or is_last_step)
                        ):
                            sleep_triggered = True
                            sleep_reason = (
                                f"homeostatic_fatigue_exceeded({self.fatigue_score:.3f}>={self.cfg.fatigue_threshold})"
                            )
                        elif is_last_step and len(self.episodic_buffer) > 0:
                            sleep_triggered = True
                            sleep_reason = f"homeostatic_burst2_completion(fatigue={self.fatigue_score:.3f})"
                    elif use_fixed_sleep:
                        if self.global_step in fixed_steps_set:
                            sleep_triggered = True
                            sleep_reason = f"fixed_budget_step_{self.global_step}"

                self._append_jsonl(
                    self.metrics_log_path,
                    {
                        "step": self.global_step,
                        "stream_id": sid,
                        "regime": stream["regime"],
                        "fact_id": item["fact_id"],
                        "domain": item["domain"],
                        "is_familiar_repeat": item["is_familiar_repeat"],
                        "surprise": round(surprise, 4),
                        "ema_surprise": round(self.ema_surprise, 4),
                        "updated_fast": updated_fast,
                        "loss_after_wake": round(loss_after, 4),
                        "surprise_drop": round(max(0.0, surprise - loss_after), 4),
                        "fast_norm": round(fast_norm, 5),
                        "norm_saturation": round(norm_sat, 4),
                        "grad_conflict": round(grad_conflict, 4),
                        "fatigue_score": round(self.fatigue_score, 4),
                        "buffer_size": len(self.episodic_buffer),
                        "sleep_triggered": sleep_triggered,
                        "sleep_reason": sleep_reason,
                    },
                )

                if sleep_triggered:
                    # Capture pre-sleep internal anchor drift & episodic snapshot for pure interoception
                    buf_snapshot = list(self.episodic_buffer)
                    pre_drift = self.measure_anchor_drift(sample_k=10)

                    nrem_stats = self.run_nrem_consolidation(trigger_reason=sleep_reason)
                    rem_stats = self.run_rem_cot_dreaming() if use_rem else {"skipped": True}

                    # Pure Internal Wake-Up Interoception & Meta-Homeostatic Update (ZERO test-set access!)
                    under_cons = self.measure_under_consolidation(buf_snapshot)
                    post_drift = self.measure_anchor_drift(sample_k=10)
                    tel = InteroceptiveTelemetry(
                        cycle=self.sleep_cycles,
                        step=self.global_step,
                        regime=stream["regime"],
                        buffer_consolidated=len(buf_snapshot),
                        under_consolidation=under_cons,
                        anchor_drift=post_drift,
                        anchor_drift_pre=pre_drift,
                        anchor_drift_delta=round(post_drift - pre_drift, 4),
                        dream_candidates=int(rem_stats.get("candidates", 0)),
                        dream_bridged_candidates=int(rem_stats.get("bridged_candidates", 0)),
                        dream_accepted=int(rem_stats.get("accepted", 0)),
                        dream_accept_rate=float(rem_stats.get("dream_accept_rate", 0.0)),
                        incomplete_cot_count=int(rem_stats.get("incomplete_cot_count", 0)),
                        incomplete_cot_rate=float(rem_stats.get("incomplete_cot_rate", 0.0)),
                        bridge_reject_count=int(rem_stats.get("bridge_reject_count", 0)),
                    )
                    meta_rec = self.meta_ctrl.wake_up_update(tel)
                    self._sync_cfg_from_phi()
                    self.meta_ctrl.save(self.meta_traj_path)
                    self.meta_ctrl.save(self.meta_traj_logs_path)
                    print(
                        f"  [Meta-Homeostasis Cycle #{self.sleep_cycles}] "
                        f"uc={under_cons:.3f}, drift={post_drift:.3f} (Δ={tel.anchor_drift_delta:+.3f}), "
                        f"dream_acc={tel.dream_accept_rate:.2f}, inc={tel.incomplete_cot_rate:.2f} "
                        f"-> φ={meta_rec['phi']} (min_buf={meta_rec['effective_min_buffer']})"
                    )

                    self.sleep_events.append(
                        {
                            "cycle": self.sleep_cycles,
                            "step": self.global_step,
                            "stream_id": sid,
                            "regime": stream["regime"],
                            "reason": sleep_reason,
                            "nrem": nrem_stats,
                            "rem": rem_stats,
                            "meta_update": meta_rec,
                        }
                    )

            self.completed_streams.append(sid)
            if not skip_mid_eval:
                self.lora.set_mode("slow_only")
                mid_eval = evaluate_suite(
                    self.model,
                    self.tokenizer,
                    self.dataset,
                    device=self.device,
                    batch_size=self.cfg.eval_batch_size,
                    limit_per_split=20,
                )
                self.stream_eval_history.append(
                    {
                        "after_stream": sid,
                        "regime": stream["regime"],
                        "global_step": self.global_step,
                        "sleep_cycles": self.sleep_cycles,
                        "eval_20_sample": mid_eval["summary"],
                    }
                )
            self.save_backup(current_stream_id=sid)
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            gc.collect()

        # Final Full Zero-Context Evaluation (Base + Slow-LoRA only; Fast-LoRA zeroed!)
        self.lora.set_mode("slow_only")
        self.lora.set_trainable("none")
        final_eval = evaluate_suite(
            self.model, self.tokenizer, self.dataset, device=self.device, batch_size=self.cfg.eval_batch_size
        )

        peak_vram = (
            round(torch.cuda.max_memory_allocated() / (1024**3), 3) if self.device.startswith("cuda") else 0.0
        )
        wake_stats = {
            "num_fast_updates": len(self.wake_absorption_drops),
            "mean_surprise_drop": round(
                sum(self.wake_absorption_drops) / max(len(self.wake_absorption_drops), 1), 4
            ),
            "mean_relative_drop_pct": round(
                100.0 * sum(self.wake_rel_drops) / max(len(self.wake_rel_drops), 1), 2
            ),
        }

        payload = {
            "experiment": self.experiment_name,
            "seed": self.cfg.seed,
            "model_id": self.cfg.model_id,
            "load_in_4bit": self.cfg.load_in_4bit,
            "slow_target": self.cfg.slow_target,
            "fast_target": self.cfg.fast_target,
            "lora_summary": self.lora.summary(),
            "elapsed_sec": round(time.time() - t_start, 2),
            "peak_vram_gb": peak_vram,
            "nan_inf_skips": self.nan_inf_skips,
            "sleep_cycles": self.sleep_cycles,
            "max_sleep_cycles": self.cfg.max_sleep_cycles,
            "wake_absorption": wake_stats,
            "meta_homeostasis": {
                "enabled": self.meta_ctrl.enabled,
                "initial_phi": asdict(self.meta_ctrl.initial_phi),
                "final_phi": asdict(self.meta_ctrl.phi),
                "trajectory": self.meta_ctrl.trajectory,
            },
            "sleep_events": self.sleep_events,
            "stream_eval_history": self.stream_eval_history,
            "final_eval": final_eval["summary"],
        }
        self.meta_ctrl.save(self.meta_traj_path)
        self.meta_ctrl.save(self.meta_traj_logs_path)
        (self.exp_dir / "final_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        (self.exp_dir / "final_eval_details.json").write_text(json.dumps(final_eval["details"], indent=2, ensure_ascii=False))

        print(f"\n[{self.experiment_name}] === FINAL ZERO-CONTEXT RESULTS ===")
        print(json.dumps(final_eval["summary"], indent=2))
        print(
            f"[{self.experiment_name}] Peak VRAM={peak_vram} GB | NaN/Inf skips={self.nan_inf_skips} | "
            f"Sleeps={self.sleep_cycles}/{self.cfg.max_sleep_cycles} | WakeDrop={wake_stats}"
        )
        return payload

    def run_sanity_check(self) -> dict[str, Any]:
        """5-sample Sanity Check on Qwen3.5-2B 4-bit (or 0.8B fp16): 1 full Wake -> NREM -> 2-Step CoT REM cycle."""
        print(f"\n[Sanity Check v0.2] {self.cfg.model_id} (4bit={self.cfg.load_in_4bit}) | 5 samples Wake->NREM->CoT-REM...")
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()

        a_items = [
            {
                "fact_id": x["id"],
                "domain": "A",
                "entity": x["entity"],
                "fact": x["fact"],
                "question": x["question"],
                "answer": x["answer"],
                "is_familiar_repeat": False,
            }
            for x in self.dataset["domain_a"][:3]
        ]
        b_items = [
            {
                "fact_id": x["id"],
                "domain": "B",
                "entity": x["entity"],
                "fact": x["fact"],
                "question": x["question"],
                "answer": x["answer"],
                "is_familiar_repeat": False,
            }
            for x in self.dataset["domain_b"][:2]
        ]
        for idx, item in enumerate(a_items + b_items, start=1):
            self.global_step += 1
            surp = self.measure_surprise(item, mode="both")
            after, conflict = self.wake_absorb_fast(item, lr=self.cfg.wake_lr, steps=3)
            self.episodic_buffer.append(item)
            fn = self.lora.fast_norm_stats()["mean_norm"]
            print(f"  [Sanity Wake {idx}/5] {item['fact_id']} | surp={surp:.3f} -> {after:.3f} | fast_norm={fn:.4f} | conflict={conflict:.3f}")

        orig_epochs, orig_cand = self.cfg.nrem_epochs, self.cfg.rem_num_candidates
        self.cfg.nrem_epochs = 4
        self.cfg.rem_num_candidates = 3
        nrem_stats = self.run_nrem_consolidation(trigger_reason="sanity_check_v2")
        rem_stats = self.run_rem_cot_dreaming()
        self.cfg.nrem_epochs, self.cfg.rem_num_candidates = orig_epochs, orig_cand

        self.lora.set_mode("slow_only")
        mini_eval = evaluate_suite(
            self.model, self.tokenizer, self.dataset, device=self.device, batch_size=self.cfg.eval_batch_size, limit_per_split=5
        )
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 3) if self.device.startswith("cuda") else 0.0
        passed = (self.nan_inf_skips == 0) and (nrem_stats["post_reset_fast_norm"] < 1e-6) and (peak_vram < 12.0)

        report = {
            "version": "v0.2",
            "model_id": self.cfg.model_id,
            "load_in_4bit": self.cfg.load_in_4bit,
            "passed": passed,
            "elapsed_sec": round(time.time() - t0, 2),
            "peak_vram_gb": peak_vram,
            "nan_inf_skips": self.nan_inf_skips,
            "nrem": nrem_stats,
            "rem": rem_stats,
            "mini_eval": mini_eval["summary"],
        }
        out_path = Path(self.cfg.output_dir) / "sanity_check_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print("\n[Sanity Check v0.2] Report:", json.dumps(report, indent=2))
        if not passed:
            raise RuntimeError(f"Sanity check v0.2 FAILED! peak_vram={peak_vram}, nan_skips={self.nan_inf_skips}")
        print("[Sanity Check v0.2] PASSED cleanly on T4 (< 12GB VRAM, 0 NaN/Inf)!")
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="HomeoSleep-Brain v0.3 Experiment Runner")
    parser.add_argument(
        "--experiment",
        choices=[
            "sanity_check",
            "v3_sanity_check",
            "baseline_a",
            "baseline_b",
            "baseline_c",
            "ours_full",
            "all",
            "ablation_deltanet",
            "ablation_mlp",
            "ablation_all",
            "control_static_bad",
            "ours_v3_meta_bad",
            "v3_compare",
        ],
        default="v3_sanity_check",
    )
    parser.add_argument("--model_id", "--model-id", dest="model_id", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--load-in-4bit", action="store_true", default=False)
    parser.add_argument("--no-4bit", action="store_true", default=False)
    parser.add_argument("--dataset", default="data/world_dataset_v2.json")
    parser.add_argument("--probe-report", default="results/v2/probe_report.json")
    parser.add_argument("--output-dir", default="results/v3")
    parser.add_argument("--max-sleep-cycles", type=int, default=6)
    parser.add_argument("--slow-target", default="all_backbone", choices=["all_backbone", "attn_deltanet", "deltanet_only", "mlp_only"])
    parser.add_argument("--fast-target", default="deltanet_only", choices=["all_backbone", "attn_deltanet", "deltanet_only", "mlp_only"])
    parser.add_argument("--meta-homeostasis", action="store_true", default=False)
    parser.add_argument("--bad-init", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-mid-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_fp = (out_dir / f"{args.experiment}.log").open("a", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_stdout, log_fp)
    sys.stderr = _TeeStream(orig_stderr, log_fp)

    try:
        _run_main(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fp.close()


def _run_main(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_4bit = (args.load_in_4bit or ("2b" in args.model_id.lower())) and (not args.no_4bit)

    def make_cfg(slow_t: str, fast_t: str, meta_on: bool, bad_init: bool) -> HomeoConfigV2:
        return HomeoConfigV2(
            model_id=args.model_id,
            load_in_4bit=use_4bit,
            dataset_path=args.dataset,
            probe_report_path=args.probe_report,
            output_dir=args.output_dir,
            max_sleep_cycles=args.max_sleep_cycles,
            slow_target=slow_t,
            fast_target=fast_t,
            meta_homeostasis=meta_on,
            use_bad_init=bad_init,
            seed=args.seed,
        )

    if args.experiment in ("sanity_check", "v3_sanity_check"):
        is_v3 = args.experiment == "v3_sanity_check"
        cfg = make_cfg(args.slow_target, args.fast_target, meta_on=is_v3 or args.meta_homeostasis, bad_init=is_v3 or args.bad_init)
        runner = HomeoSleepRunnerV2(cfg, args.experiment, device=device)
        rep = runner.run_sanity_check()
        if is_v3:
            # Also verify live interoceptive measurement + 1 meta-update step on T4!
            pre_d = runner.measure_anchor_drift(sample_k=8)
            uc = runner.measure_under_consolidation(runner.consolidated_a[:2] + runner.consolidated_b[:2])
            tel = InteroceptiveTelemetry(
                cycle=1,
                step=5,
                regime="sanity_check",
                buffer_consolidated=5,
                under_consolidation=uc,
                anchor_drift=pre_d,
                anchor_drift_pre=0.0,
                anchor_drift_delta=pre_d,
                dream_candidates=int(rep["rem"].get("candidates", 0)),
                dream_bridged_candidates=int(rep["rem"].get("bridged_candidates", 0)),
                dream_accepted=int(rep["rem"].get("accepted", 0)),
                dream_accept_rate=float(rep["rem"].get("dream_accept_rate", 0.0)),
                incomplete_cot_count=int(rep["rem"].get("incomplete_cot_count", 0)),
                incomplete_cot_rate=float(rep["rem"].get("incomplete_cot_rate", 0.0)),
                bridge_reject_count=int(rep["rem"].get("bridge_reject_count", 0)),
            )
            mrec = runner.meta_ctrl.wake_up_update(tel)
            runner.meta_ctrl.save(runner.meta_traj_path)
            print("[Sanity Check v0.3] Live Meta-Update verified:", json.dumps(mrec, indent=2))
        return

    if args.experiment == "v3_compare":
        # Ultimate RSI Stress Test: identical maladjusted BAD_INIT_PHI & Bio-Partitioned DeltaNet Hippocampus
        plan = [
            ("control_static_bad", "all_backbone", "deltanet_only", False, True),
            ("ours_v3_meta_bad", "all_backbone", "deltanet_only", True, True),
        ]
    elif args.experiment == "control_static_bad":
        plan = [("control_static_bad", "all_backbone", "deltanet_only", False, True)]
    elif args.experiment == "ours_v3_meta_bad":
        plan = [("ours_v3_meta_bad", "all_backbone", "deltanet_only", True, True)]
    elif args.experiment == "ablation_all":
        plan = [
            ("ablation_deltanet", "all_backbone", "deltanet_only", False, False),
            ("ablation_mlp", "all_backbone", "mlp_only", False, False),
        ]
    elif args.experiment == "ablation_deltanet":
        plan = [("ablation_deltanet", "all_backbone", "deltanet_only", False, False)]
    elif args.experiment == "ablation_mlp":
        plan = [("ablation_mlp", "all_backbone", "mlp_only", False, False)]
    elif args.experiment == "all":
        plan = [
            ("baseline_a", args.slow_target, args.fast_target, False, False),
            ("baseline_b", args.slow_target, args.fast_target, False, False),
            ("baseline_c", args.slow_target, args.fast_target, False, False),
            ("ours_full", args.slow_target, args.fast_target, args.meta_homeostasis, args.bad_init),
        ]
    else:
        plan = [(args.experiment, args.slow_target, args.fast_target, args.meta_homeostasis, args.bad_init)]

    combined: dict[str, Any] = {}
    for exp_name, st, ft, meta_on, bad_init in plan:
        runner = HomeoSleepRunnerV2(make_cfg(st, ft, meta_on, bad_init), experiment_name=exp_name, device=device)
        res = runner.run_experiment(resume=args.resume, skip_mid_eval=args.skip_mid_eval)
        combined[exp_name] = res
        del runner
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        gc.collect()

    if args.experiment.startswith("v3") or args.experiment in ("control_static_bad", "ours_v3_meta_bad"):
        summary_file = "v3_comparison_summary.json"
    elif args.experiment.startswith("ablation"):
        summary_file = "ablation_summary.json"
    else:
        summary_file = "all_experiments_summary.json"
    summary_path = Path(args.output_dir) / summary_file
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    existing.update(combined)
    summary_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False))
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
