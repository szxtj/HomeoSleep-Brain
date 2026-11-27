#!/usr/bin/env python3
"""
Colab T4 Model Architecture Probe for Qwen3.5 (2B 4-bit NF4 & 0.8B fp16).

Inspects `model.named_modules()` BEFORE any LoRA attachment:
1. Confirms GPU type (T4 / Turing -> fp16 compute, NEVER bf16).
2. Supports both `Qwen/Qwen3.5-2B` (4-bit NF4 via bitsandbytes + fp16 compute)
   and `Qwen/Qwen3.5-0.8B` (fp16) via `--model_id` / `--load-in-4bit`.
3. Separates vision encoder modules (frozen) from pure-text language backbone modules.
4. Categorizes real language-backbone linear modules (including `bnb.nn.Linear4bit`) into:
   - `deltanet_linear_names` (`linear_attn` Gated DeltaNet projections)
   - `self_attn_linear_names` (`self_attn` projections)
   - `mlp_linear_names` (`mlp` projections)
5. Runs a lightweight fp16 forward pass and saves `probe_report.json`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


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


VISION_KEYWORDS = (
    "visual",
    "vision",
    "image",
    "patch_embed",
    "merger",
    "mm_projector",
    "multi_modal",
    "vit",
)
EXCLUDE_LEAF_NAMES = ("lm_head", "embed_tokens", "wte", "output_projection")


def is_vision_module(module_name: str) -> bool:
    lower = module_name.lower()
    return any(tok in lower for tok in VISION_KEYWORDS)


def is_linear_like(module: nn.Module) -> bool:
    """Detect standard nn.Linear and bitsandbytes 4-bit/8-bit quantized Linear layers."""
    if isinstance(module, nn.Linear):
        return True
    cls_name = module.__class__.__name__.lower()
    return ("linear4bit" in cls_name or "linear8bit" in cls_name) and hasattr(module, "in_features")


def is_language_linear(module_name: str, module: nn.Module) -> bool:
    if not is_linear_like(module):
        return False
    if is_vision_module(module_name):
        return False
    leaf = module_name.split(".")[-1]
    if leaf in EXCLUDE_LEAF_NAMES:
        return False
    return True


def classify_block_family(module_name: str, block_type: str, leaf: str) -> str:
    bt = block_type.lower()
    lf = leaf.lower()
    if any(k in bt for k in ("linear_attn", "delta", "ssm", "mamba", "gated_delta")) or lf in (
        "in_proj_a",
        "in_proj_b",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    ):
        return "deltanet"
    if any(k in bt for k in ("self_attn", "attn")) or lf in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return "self_attn"
    if "mlp" in bt or "ffn" in bt or lf in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
        return "mlp"
    return "other"


def discover_language_linear_modules(model: nn.Module) -> dict[str, Any]:
    """Inspect model.named_modules() and categorize language-backbone linear layers."""
    all_module_count = 0
    vision_modules: list[str] = []
    language_linears: list[dict[str, Any]] = []
    leaf_counter: Counter[str] = Counter()
    block_types: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()

    deltanet_names: list[str] = []
    self_attn_names: list[str] = []
    mlp_names: list[str] = []

    for name, mod in model.named_modules():
        if not name:
            continue
        all_module_count += 1
        if is_vision_module(name):
            vision_modules.append(name)
            continue
        if is_language_linear(name, mod):
            leaf = name.split(".")[-1]
            leaf_counter[leaf] += 1
            m = re.search(r"layers\.\d+\.([^.]+)", name)
            block_type = m.group(1) if m else "other"
            block_types[block_type] += 1
            family = classify_block_family(name, block_type, leaf)
            family_counts[family] += 1

            if family == "deltanet":
                deltanet_names.append(name)
            elif family == "self_attn":
                self_attn_names.append(name)
            elif family == "mlp":
                mlp_names.append(name)

            language_linears.append(
                {
                    "name": name,
                    "leaf": leaf,
                    "block_type": block_type,
                    "family": family,
                    "module_class": mod.__class__.__name__,
                    "in_features": int(mod.in_features),
                    "out_features": int(mod.out_features),
                }
            )

    attn_deltanet_leaves = sorted(
        {item["leaf"] for item in language_linears if item["family"] in ("deltanet", "self_attn")}
    )
    mlp_leaves = sorted({item["leaf"] for item in language_linears if item["family"] == "mlp"})
    all_leaves = sorted(leaf_counter.keys())

    return {
        "total_modules": all_module_count,
        "vision_module_count": len(vision_modules),
        "vision_sample_names": vision_modules[:15],
        "language_linear_count": len(language_linears),
        "leaf_name_counts": dict(sorted(leaf_counter.items())),
        "block_type_counts": dict(sorted(block_types.items())),
        "family_counts": dict(sorted(family_counts.items())),
        "recommended_lora_leaf_names": attn_deltanet_leaves or all_leaves,
        "deltanet_leaf_names": sorted({item["leaf"] for item in language_linears if item["family"] == "deltanet"}),
        "self_attn_leaf_names": sorted({item["leaf"] for item in language_linears if item["family"] == "self_attn"}),
        "mlp_leaf_names": mlp_leaves,
        "all_backbone_leaf_names": all_leaves,
        "deltanet_linear_names": deltanet_names,
        "self_attn_linear_names": self_attn_names,
        "mlp_linear_names": mlp_names,
        "sample_language_linears": language_linears[:30],
        "all_language_linear_names": [x["name"] for x in language_linears],
    }


def load_base_model(model_id: str, device: str = "cuda", load_in_4bit: bool = False):
    """
    Load Qwen3.5 cleanly for Colab T4 (Turing, NO bf16!):
    - If `load_in_4bit=True` on CUDA: bitsandbytes 4-bit NF4 double-quant + fp16 compute.
    - Else on CUDA: `torch.float16`.
    - Else on CPU/MPS: `torch.float32`.
    """
    import transformers

    print(
        f"[Probe] transformers={transformers.__version__}, torch={torch.__version__}, "
        f"model_id={model_id}, load_in_4bit={load_in_4bit}"
    )
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_4bit = bool(load_in_4bit and device.startswith("cuda"))
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if use_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        load_kwargs["quantization_config"] = bnb_cfg
        load_kwargs["device_map"] = {"": 0}
        load_kwargs["dtype"] = torch.float16
    else:
        load_kwargs["dtype"] = torch.float16 if device.startswith("cuda") else torch.float32

    def _try_load(cls, kwargs):
        try:
            return cls.from_pretrained(model_id, **kwargs)
        except TypeError:
            k2 = dict(kwargs)
            if "dtype" in k2:
                k2["torch_dtype"] = k2.pop("dtype")
            return cls.from_pretrained(model_id, **k2)

    try:
        model = _try_load(AutoModelForCausalLM, load_kwargs)
    except Exception as exc:
        print(f"[Probe] AutoModelForCausalLM fallback ({exc}); trying AutoModelForImageTextToText...")
        from transformers import AutoModelForImageTextToText

        model = _try_load(AutoModelForImageTextToText, load_kwargs)

    if not use_4bit:
        model.to(device)

    return model, tokenizer, config


# Backward-compatible alias for v0.1 dashboard/scripts
def load_base_model_fp16(model_id: str, device: str = "cuda", load_in_4bit: bool = False):
    return load_base_model(model_id=model_id, device=device, load_in_4bit=load_in_4bit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Qwen3.5 module architecture on Colab T4 (fp16 / 4-bit NF4).")
    parser.add_argument("--model_id", "--model-id", dest="model_id", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load 4-bit NF4 quantized weights with fp16 compute")
    parser.add_argument("--out", default="results/v2/probe_report.json")
    parser.add_argument("--print-all", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = (out_path.parent / "probe.log").open("w", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_stdout, log_fp)
    sys.stderr = _TeeStream(orig_stderr, log_fp)

    try:
        _run_probe(args, out_path)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_fp.close()


def _run_probe(args, out_path: Path) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_info: dict[str, Any] = {"device": device, "load_in_4bit": bool(args.load_in_4bit)}
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "selected_compute_dtype": "torch.float16",
            }
        )
        torch.cuda.reset_peak_memory_stats()
    print("[Probe] Hardware:", json.dumps(gpu_info, indent=2))

    model, tokenizer, config = load_base_model(args.model_id, device=device, load_in_4bit=args.load_in_4bit)

    total_params = sum(p.numel() for p in model.parameters())
    discovery = discover_language_linear_modules(model)

    print(f"\n[Probe] Model class: {model.__class__.__name__}")
    print(f"[Probe] Config model_type: {getattr(config, 'model_type', 'unknown')}")
    print(f"[Probe] Total stored params: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"[Probe] Vision modules detected (will be FROZEN): {discovery['vision_module_count']}")
    print(f"[Probe] Language backbone Linear modules: {discovery['language_linear_count']}")
    print("[Probe] Family breakdown (DeltaNet vs Self-Attn vs MLP):", json.dumps(discovery["family_counts"], indent=2))
    print("[Probe] Block types:", json.dumps(discovery["block_type_counts"], indent=2))
    print("[Probe] Leaf counts:", json.dumps(discovery["leaf_name_counts"], indent=2))
    print("[Probe] DeltaNet leaves:", discovery["deltanet_leaf_names"])
    print("[Probe] Self-Attn leaves:", discovery["self_attn_leaf_names"])
    print("[Probe] MLP leaves:", discovery["mlp_leaf_names"])

    sample_text = "Question: What is 2 + 2?\nAnswer: 4"
    inputs = tokenizer(sample_text, return_tensors="pt").to(device)
    model.eval()
    with torch.no_grad():
        if device == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**inputs, labels=inputs["input_ids"])
        else:
            out = model(**inputs, labels=inputs["input_ids"])

    loss_val = float(out.loss.detach().float().item())
    has_nan = not torch.isfinite(out.loss).item()

    mem_stats: dict[str, Any] = {}
    if device == "cuda":
        mem_stats = {
            "allocated_gb": round(torch.cuda.memory_allocated() / (1024**3), 3),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 3),
        }

    print(f"\n[Probe] fp16 forward loss={loss_val:.4f}, finite={not has_nan}")
    if mem_stats:
        print("[Probe] GPU VRAM:", json.dumps(mem_stats, indent=2))

    report = {
        "model_id": args.model_id,
        "load_in_4bit": bool(args.load_in_4bit),
        "model_class": model.__class__.__name__,
        "model_type": getattr(config, "model_type", "unknown"),
        "total_params": total_params,
        "gpu": gpu_info,
        "vram_after_probe": mem_stats,
        "forward_loss": loss_val,
        "forward_finite": not has_nan,
        "discovery": discovery,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"[Probe] Saved probe report to {out_path}")


if __name__ == "__main__":
    main()
