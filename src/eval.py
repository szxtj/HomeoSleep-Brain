#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.2 Strictly Zero-Context Evaluation Suite.

Key v0.2 Scientific Fixes:
1. **Retention MCQ Forward Log-Likelihood Evaluation (`evaluate_retention_mcq`)**:
   - Evaluates 50 standard A/B/C/D multiple-choice questions by directly comparing
     forward log-probabilities (`log_softmax(logits[-1])`) of option tokens `A`, `B`, `C`, `D`
     in `float32` — ZERO text generation, ZERO regex fragility, and ZERO LoRA format bonus!
2. **Zero-Context Direct Recall & Cross-Domain Evaluation**:
   - Strictly independent single-turn prompts with ZERO RAG, ZERO history, and `<think>`
     token suppression for 100% fair comparison across Frozen Base and LoRA variants.
"""

from __future__ import annotations

import math
import re
import string
from typing import Any

import torch
import torch.nn.functional as F


SYSTEM_QA_PREFIX = (
    "Answer the following question concisely and directly using only your internal knowledge.\n"
)


def format_zero_context_prompt(question: str) -> str:
    return f"{SYSTEM_QA_PREFIX}Question: {question.strip()}\nAnswer:"


def format_mcq_prompt(item: dict[str, Any], tokenizer=None) -> str:
    ch = item["choices"]
    user_body = (
        "Choose the single correct option letter (A, B, C, or D). "
        "Reply with ONLY the single letter A, B, C, or D.\n\n"
        f"Question: {item['question'].strip()}\n"
        f"A. {ch['A']}\n"
        f"B. {ch['B']}\n"
        f"C. {ch['C']}\n"
        f"D. {ch['D']}"
    )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": user_body}]
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return user_body + "\nAnswer:"


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = text.split("\n")[0].strip()
    punct = string.punctuation.replace("-", "")
    text = text.translate(str.maketrans("", "", punct))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common: dict[str, int] = {}
    for t in p_toks:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in g_toks:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def score_prediction(prediction: str, gold_answer: str, keywords: list[str]) -> dict[str, Any]:
    norm_pred = normalize_text(prediction)
    norm_gold = normalize_text(gold_answer)
    exact_contains = bool(norm_gold and norm_gold in norm_pred)

    kw_norm = [normalize_text(k) for k in keywords if normalize_text(k)]
    if not kw_norm:
        kw_hit = exact_contains
        kw_ratio = 1.0 if exact_contains else 0.0
    else:
        hits = [1 for k in kw_norm if k in norm_pred]
        kw_ratio = sum(hits) / len(kw_norm)
        if len(norm_gold.split()) <= 2 and any(k == norm_gold for k in kw_norm):
            kw_hit = sum(hits) >= 1
        else:
            kw_hit = sum(hits) == len(kw_norm)

    f1 = token_f1(prediction, gold_answer)
    correct = bool(exact_contains or kw_hit)
    return {
        "correct": correct,
        "exact_contains": exact_contains,
        "keyword_hit": kw_hit,
        "keyword_ratio": round(kw_ratio, 4),
        "token_f1": round(f1, 4),
    }


def _resolve_option_token_ids(tokenizer) -> dict[str, list[int]]:
    """Map each choice letter A/B/C/D to its single-token IDs (both bare 'A' and leading-space ' A')."""
    mapping: dict[str, list[int]] = {}
    for letter in ("A", "B", "C", "D"):
        cands: list[int] = []
        for variant in (f" {letter}", letter):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in cands:
                cands.append(ids[0])
        if not cands:
            cands.append(tokenizer.encode(letter, add_special_tokens=False)[-1])
        mapping[letter] = cands
    return mapping


@torch.no_grad()
def evaluate_retention_mcq(
    model,
    tokenizer,
    mcq_items: list[dict[str, Any]],
    device: str = "cuda",
    batch_size: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Evaluate 4-choice Retention MCQ strictly via forward Log-Likelihood over option tokens A/B/C/D.
    Eliminates generation/formatting artifacts completely!
    """
    model.eval()
    opt_ids = _resolve_option_token_ids(tokenizer)
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [format_mcq_prompt(it, tokenizer=tokenizer) for it in mcq_items]
    rows: list[dict[str, Any]] = []
    n_correct = 0
    gold_prob_sum = 0.0

    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_items = mcq_items[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)

            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            else:
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])

            # Left-padded -> the final position (-1) is always the last token of every prompt!
            last_logits = out.logits[:, -1, :].float()
            log_probs = F.log_softmax(last_logits, dim=-1)

            for i, item in enumerate(batch_items):
                scores: dict[str, float] = {}
                for letter, tid_list in opt_ids.items():
                    # Log-sum-exp over bare 'A' and space-prefixed ' A' variants for exact total probability mass
                    vals = torch.stack([log_probs[i, tid] for tid in tid_list])
                    scores[letter] = float(torch.logsumexp(vals, dim=0).item())

                # Renormalize strictly over the 4 valid options {A, B, C, D}
                max_s = max(scores.values())
                exp_s = {k: math.exp(v - max_s) for k, v in scores.items()}
                z = sum(exp_s.values())
                opt_probs = {k: round(exp_s[k] / z, 4) for k in ("A", "B", "C", "D")}

                pred_letter = max(("A", "B", "C", "D"), key=lambda k: scores[k])
                gold_letter = item["answer_letter"]
                correct = pred_letter == gold_letter
                n_correct += int(correct)
                gold_prob_sum += opt_probs[gold_letter]

                rows.append(
                    {
                        "id": item["id"],
                        "question": item["question"],
                        "gold_letter": gold_letter,
                        "gold_text": item["choices"][gold_letter],
                        "pred_letter": pred_letter,
                        "pred_text": item["choices"][pred_letter],
                        "correct": correct,
                        "option_log_probs": {k: round(v, 4) for k, v in scores.items()},
                        "option_probs": opt_probs,
                        "gold_prob": opt_probs[gold_letter],
                    }
                )
    finally:
        tokenizer.padding_side = prev_padding_side

    acc = n_correct / max(len(mcq_items), 1)
    summary = {
        "protocol": "mcq_logit_4choice",
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "avg_gold_prob": round(gold_prob_sum / max(len(mcq_items), 1), 4),
        "correct": n_correct,
        "total": len(mcq_items),
    }
    return summary, rows


@torch.no_grad()
def generate_zero_context_batch(
    model,
    tokenizer,
    questions: list[str],
    device: str = "cuda",
    max_new_tokens: int = 36,
    batch_size: int = 8,
) -> list[str]:
    """Deterministic greedy generation in strictly independent Zero-Context batches."""
    model.eval()
    prev_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    outputs_text: list[str] = []
    prompts = [format_zero_context_prompt(q) for q in questions]

    bad_words_ids = None
    think_ids: list[list[int]] = []
    for tok in ("<think>", "</think>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            think_ids.append([tid])
    if think_ids:
        bad_words_ids = think_ids

    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
            }
            if bad_words_ids:
                gen_kwargs["bad_words_ids"] = bad_words_ids

            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    gen = model.generate(**enc, **gen_kwargs)
            else:
                gen = model.generate(**enc, **gen_kwargs)

            new_tokens = gen[:, prompt_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for text in decoded:
                cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
                clean = cleaned.split("\n")[0].strip()
                outputs_text.append(clean)
    finally:
        tokenizer.padding_side = prev_padding_side

    return outputs_text


def evaluate_suite(
    model,
    tokenizer,
    dataset: dict[str, Any],
    device: str = "cuda",
    max_new_tokens: int = 36,
    batch_size: int = 8,
    limit_per_split: int | None = None,
) -> dict[str, Any]:
    """
    Run full v0.2 Zero-Context evaluation:
    - Direct Recall (generation QA)
    - Cross-Domain Held-out (generation QA)
    - Retention (4-Choice MCQ Forward Log-Likelihood if `eval_retention_mcq` present, else fallback)
    """
    summary: dict[str, Any] = {}
    details: dict[str, list[dict[str, Any]]] = {}

    for split_name, key in (("direct_recall", "eval_direct"), ("cross_domain", "eval_cross_domain")):
        items = dataset[key]
        subset = items[:limit_per_split] if limit_per_split else items
        qs = [it["question"] for it in subset]
        preds = generate_zero_context_batch(
            model=model,
            tokenizer=tokenizer,
            questions=qs,
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )

        split_rows: list[dict[str, Any]] = []
        n_correct = 0
        f1_sum = 0.0
        for item, pred in zip(subset, preds):
            sc = score_prediction(pred, item["answer"], item.get("keywords", []))
            n_correct += int(sc["correct"])
            f1_sum += sc["token_f1"]
            split_rows.append(
                {
                    "id": item["id"],
                    "domain": item.get("domain", split_name),
                    "question": item["question"],
                    "gold": item["answer"],
                    "prediction": pred,
                    **sc,
                }
            )

        acc = n_correct / max(len(subset), 1)
        avg_f1 = f1_sum / max(len(subset), 1)
        summary[split_name] = {
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100.0, 2),
            "avg_f1": round(avg_f1, 4),
            "correct": n_correct,
            "total": len(subset),
        }
        if split_name == "direct_recall":
            a_rows = [r for r in split_rows if r["domain"] == "A"]
            b_rows = [r for r in split_rows if r["domain"] == "B"]
            summary[split_name]["domain_a_acc_pct"] = round(
                100.0 * sum(int(r["correct"]) for r in a_rows) / max(len(a_rows), 1), 2
            )
            summary[split_name]["domain_b_acc_pct"] = round(
                100.0 * sum(int(r["correct"]) for r in b_rows) / max(len(b_rows), 1), 2
            )
        details[split_name] = split_rows

    # Retention Evaluation: v0.2 MCQ Log-Likelihood (primary) or v0.1 fallback
    if "eval_retention_mcq" in dataset:
        mcq_items = dataset["eval_retention_mcq"]
        subset = mcq_items[:limit_per_split] if limit_per_split else mcq_items
        ret_summary, ret_rows = evaluate_retention_mcq(
            model=model,
            tokenizer=tokenizer,
            mcq_items=subset,
            device=device,
            batch_size=batch_size,
        )
        summary["retention"] = ret_summary
        details["retention"] = ret_rows
    else:
        items = dataset["eval_retention"]
        subset = items[:limit_per_split] if limit_per_split else items
        preds = generate_zero_context_batch(
            model=model,
            tokenizer=tokenizer,
            questions=[it["question"] for it in subset],
            device=device,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
        ret_rows = []
        n_correct = 0
        f1_sum = 0.0
        for item, pred in zip(subset, preds):
            sc = score_prediction(pred, item["answer"], item.get("keywords", []))
            n_correct += int(sc["correct"])
            f1_sum += sc["token_f1"]
            ret_rows.append({"id": item["id"], "question": item["question"], "gold": item["answer"], "prediction": pred, **sc})
        acc = n_correct / max(len(subset), 1)
        summary["retention"] = {
            "protocol": "legacy_gen_v1",
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100.0, 2),
            "avg_f1": round(f1_sum / max(len(subset), 1), 4),
            "correct": n_correct,
            "total": len(subset),
        }
        details["retention"] = ret_rows

    return {"summary": summary, "details": details}
