#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.2 Dual-Track Fast/Slow LoRA Architecture.

Upgrades over v0.1:
1. Full 4-bit NF4 QLoRA support (`bitsandbytes.nn.Linear4bit` + fp16 compute) for
   `Qwen/Qwen3.5-2B` on Colab Free T4 (15GB VRAM), alongside `fp16` for `Qwen3.5-0.8B`.
2. Independent layer-family targeting for Slow-LoRA and Fast-LoRA:
   - `slow_target`: `"all_backbone"` | `"attn_deltanet"` | `"deltanet_only"` | `"mlp_only"`
   - `fast_target`: `"all_backbone"` | `"attn_deltanet"` | `"deltanet_only"` | `"mlp_only"`
   Directly enables the Qwen3.5 native architecture ablation:
   Config 1 (`fast_target="deltanet_only"`) vs Config 2 (`fast_target="mlp_only"`)!
3. Zero-copy mode switching (`"base"`, `"slow_only"`, `"both"`) so NREM Teacher/Student
   KL distillation requires only ONE copy of the quantized base model in VRAM.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.probe_model import discover_language_linear_modules, is_linear_like, is_vision_module


class DualTrackLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear / bnb.nn.Linear4bit with optional Slow-LoRA and Fast-LoRA tracks."""

    def __init__(
        self,
        base_layer: nn.Module,
        enable_slow: bool = True,
        enable_fast: bool = True,
        r_slow: int = 16,
        alpha_slow: float = 32.0,
        r_fast: int = 16,
        alpha_fast: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_features = int(base_layer.in_features)
        out_features = int(base_layer.out_features)
        device = base_layer.weight.device

        self.in_features = in_features
        self.out_features = out_features
        self.enable_slow = enable_slow
        self.enable_fast = enable_fast
        self.r_slow = r_slow
        self.r_fast = r_fast
        self.scale_slow = alpha_slow / max(r_slow, 1)
        self.scale_fast = alpha_fast / max(r_fast, 1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        if enable_slow:
            self.slow_A = nn.Parameter(torch.empty((r_slow, in_features), device=device, dtype=torch.float32))
            self.slow_B = nn.Parameter(torch.zeros((out_features, r_slow), device=device, dtype=torch.float32))
            self.reset_slow()
        else:
            self.register_parameter("slow_A", None)
            self.register_parameter("slow_B", None)

        if enable_fast:
            self.fast_A = nn.Parameter(torch.empty((r_fast, in_features), device=device, dtype=torch.float32))
            self.fast_B = nn.Parameter(torch.zeros((out_features, r_fast), device=device, dtype=torch.float32))
            self.reset_fast()
        else:
            self.register_parameter("fast_A", None)
            self.register_parameter("fast_B", None)

        self.active_mode: str = "both"

    def reset_slow(self) -> None:
        if not self.enable_slow:
            return
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.slow_A, a=math.sqrt(5))
            self.slow_B.zero_()

    def reset_fast(self) -> None:
        if not self.enable_fast:
            return
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.fast_A, a=math.sqrt(5))
            self.fast_B.zero_()

    def fast_delta_norm(self) -> float:
        if not self.enable_fast:
            return 0.0
        with torch.no_grad():
            btb = self.fast_B.t() @ self.fast_B
            aat = self.fast_A @ self.fast_A.t()
            frob_sq = torch.sum(btb * aat).clamp(min=0.0)
            return float(torch.sqrt(frob_sq).item()) * self.scale_fast

    def slow_delta_norm(self) -> float:
        if not self.enable_slow:
            return 0.0
        with torch.no_grad():
            btb = self.slow_B.t() @ self.slow_B
            aat = self.slow_A @ self.slow_A.t()
            frob_sq = torch.sum(btb * aat).clamp(min=0.0)
            return float(torch.sqrt(frob_sq).item()) * self.scale_slow

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if self.active_mode == "base":
            return out

        x_drop = self.dropout(x)
        orig_dtype = out.dtype
        x_f32 = x_drop.to(torch.float32)

        delta = None
        if self.enable_slow and self.active_mode in ("slow_only", "both"):
            slow_h = F.linear(x_f32, self.slow_A)
            slow_out = F.linear(slow_h, self.slow_B) * self.scale_slow
            delta = slow_out

        if self.enable_fast and self.active_mode == "both":
            fast_h = F.linear(x_f32, self.fast_A)
            fast_out = F.linear(fast_h, self.fast_B) * self.scale_fast
            delta = fast_out if delta is None else (delta + fast_out)

        if delta is not None:
            out = out + delta.to(orig_dtype)
        return out


def resolve_target_module_names(discovery: dict, target_spec: str) -> set[str]:
    """Map semantic layer target spec to exact discovered language-backbone module names."""
    deltanet = set(discovery.get("deltanet_linear_names", []))
    self_attn = set(discovery.get("self_attn_linear_names", []))
    mlp = set(discovery.get("mlp_linear_names", []))
    all_lin = set(discovery.get("all_language_linear_names", []))

    if target_spec == "all_backbone":
        return all_lin
    if target_spec == "attn_deltanet":
        chosen = deltanet | self_attn
        return chosen if chosen else all_lin
    if target_spec == "deltanet_only":
        if not deltanet:
            raise RuntimeError("No Gated DeltaNet (`linear_attn`) modules discovered in this model!")
        return deltanet
    if target_spec == "mlp_only":
        if not mlp:
            raise RuntimeError("No MLP (`mlp`) modules discovered in this model!")
        return mlp
    raise ValueError(f"Unknown target_spec: {target_spec}")


class DualLoRAManager:
    """Manages Dual-Track LoRA injection (4-bit QLoRA & fp16), layer-family routing, and checkpoints."""

    def __init__(
        self,
        model: nn.Module,
        target_leaf_names: list[str] | None = None,
        probe_report_path: str | Path | None = None,
        slow_target: str = "all_backbone",
        fast_target: str = "attn_deltanet",
        r_slow: int = 16,
        alpha_slow: float = 32.0,
        r_fast: int = 16,
        alpha_fast: float = 32.0,
        dropout: float = 0.05,
        include_mlp: bool = False,
    ) -> None:
        self.model = model
        self.r_slow = r_slow
        self.alpha_slow = alpha_slow
        self.r_fast = r_fast
        self.alpha_fast = alpha_fast
        self.slow_target = slow_target
        self.fast_target = fast_target
        self.wrapped_modules: dict[str, DualTrackLoRALinear] = {}
        self.frozen_vision_params: int = 0

        # Freeze entire base model first (including vision encoder if present)
        for name, param in self.model.named_parameters():
            param.requires_grad = False
            if is_vision_module(name):
                self.frozen_vision_params += param.numel()

        # Discover exact language-backbone modules dynamically
        if probe_report_path and Path(probe_report_path).exists():
            with open(probe_report_path, "r", encoding="utf-8") as f:
                rep = json.load(f)
            discovery = rep.get("discovery", {})
            # If probe report is from v0.1 (missing deltanet_linear_names), re-discover live
            if "deltanet_linear_names" not in discovery:
                discovery = discover_language_linear_modules(self.model)
        else:
            discovery = discover_language_linear_modules(self.model)

        if target_leaf_names is not None:
            # Explicit override (v0.1 compatibility)
            slow_names = {
                n for n in discovery["all_language_linear_names"] if n.split(".")[-1] in set(target_leaf_names)
            }
            fast_names = set(slow_names)
        else:
            slow_names = resolve_target_module_names(discovery, "all_backbone" if include_mlp else slow_target)
            fast_names = resolve_target_module_names(discovery, "all_backbone" if include_mlp else fast_target)

        self.slow_module_names = sorted(slow_names)
        self.fast_module_names = sorted(fast_names)
        self.target_leaf_names = sorted({n.split(".")[-1] for n in (slow_names | fast_names)})
        self._inject(slow_names=slow_names, fast_names=fast_names, dropout=dropout)

        self._ema_fast_grad: torch.Tensor | None = None
        self._ema_decay: float = 0.7

    def _inject(self, slow_names: set[str], fast_names: set[str], dropout: float) -> None:
        all_target = slow_names | fast_names
        candidates: list[tuple[str, nn.Module]] = []
        for full_name, mod in self.model.named_modules():
            if full_name in all_target and is_linear_like(mod) and not is_vision_module(full_name):
                candidates.append((full_name, mod))

        if not candidates:
            raise RuntimeError(
                f"No language-backbone linear layers matched slow_target={self.slow_target}, fast_target={self.fast_target}."
            )

        for full_name, linear_mod in candidates:
            parts = full_name.split(".")
            parent = self.model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            wrapped = DualTrackLoRALinear(
                base_layer=linear_mod,
                enable_slow=(full_name in slow_names),
                enable_fast=(full_name in fast_names),
                r_slow=self.r_slow,
                alpha_slow=self.alpha_slow,
                r_fast=self.r_fast,
                alpha_fast=self.alpha_fast,
                dropout=dropout,
            )
            setattr(parent, parts[-1], wrapped)
            self.wrapped_modules[full_name] = wrapped

    def summary(self) -> dict:
        slow_params = sum(p.numel() for p in self.slow_parameters())
        fast_params = sum(p.numel() for p in self.fast_parameters())
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            "slow_target": self.slow_target,
            "fast_target": self.fast_target,
            "wrapped_linear_count": len(self.wrapped_modules),
            "slow_layer_count": sum(1 for m in self.wrapped_modules.values() if m.enable_slow),
            "fast_layer_count": sum(1 for m in self.wrapped_modules.values() if m.enable_fast),
            "target_leaf_names": self.target_leaf_names,
            "slow_lora_params": slow_params,
            "fast_lora_params": fast_params,
            "frozen_vision_params": self.frozen_vision_params,
            "total_params": total_params,
        }

    def slow_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.wrapped_modules.values():
            if mod.enable_slow:
                params.extend([mod.slow_A, mod.slow_B])
        return params

    def fast_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in self.wrapped_modules.values():
            if mod.enable_fast:
                params.extend([mod.fast_A, mod.fast_B])
        return params

    def set_mode(self, mode: str) -> None:
        if mode not in ("base", "slow_only", "both"):
            raise ValueError(f"Unknown DualLoRA mode: {mode}")
        for mod in self.wrapped_modules.values():
            mod.active_mode = mode

    def set_trainable(self, track: str) -> None:
        if track not in ("none", "fast", "slow"):
            raise ValueError(f"Unknown trainable track: {track}")
        for mod in self.wrapped_modules.values():
            if mod.enable_slow:
                mod.slow_A.requires_grad = track == "slow"
                mod.slow_B.requires_grad = track == "slow"
            if mod.enable_fast:
                mod.fast_A.requires_grad = track == "fast"
                mod.fast_B.requires_grad = track == "fast"

    def reset_fast(self) -> None:
        for mod in self.wrapped_modules.values():
            mod.reset_fast()
        self._ema_fast_grad = None

    def reset_slow(self) -> None:
        for mod in self.wrapped_modules.values():
            mod.reset_slow()

    def fast_norm_stats(self) -> dict[str, float]:
        norms = [mod.fast_delta_norm() for mod in self.wrapped_modules.values() if mod.enable_fast]
        if not norms:
            return {"mean_norm": 0.0, "total_l2": 0.0, "max_norm": 0.0}
        return {
            "mean_norm": sum(norms) / len(norms),
            "total_l2": math.sqrt(sum(n * n for n in norms)),
            "max_norm": max(norms),
        }

    def slow_norm_stats(self) -> dict[str, float]:
        norms = [mod.slow_delta_norm() for mod in self.wrapped_modules.values() if mod.enable_slow]
        if not norms:
            return {"mean_norm": 0.0, "total_l2": 0.0}
        return {
            "mean_norm": sum(norms) / len(norms),
            "total_l2": math.sqrt(sum(n * n for n in norms)),
        }

    def compute_fast_grad_conflict(self) -> float:
        grads: list[torch.Tensor] = []
        for p in self.fast_parameters():
            if p.grad is not None:
                grads.append(p.grad.detach().float().reshape(-1))
        if not grads:
            return 0.0
        g_vec = torch.cat(grads)
        g_norm = torch.norm(g_vec)
        if not torch.isfinite(g_norm) or g_norm.item() < 1e-12:
            return 0.0
        g_unit = g_vec / g_norm

        if self._ema_fast_grad is None:
            self._ema_fast_grad = g_unit.clone()
            return 0.0

        cos_sim = float(torch.dot(g_unit, self._ema_fast_grad).clamp(-1.0, 1.0).item())
        conflict = 0.5 * (1.0 - cos_sim)
        updated = self._ema_decay * self._ema_fast_grad + (1.0 - self._ema_decay) * g_unit
        u_norm = torch.norm(updated)
        if torch.isfinite(u_norm) and u_norm.item() > 1e-12:
            self._ema_fast_grad = updated / u_norm
        return float(conflict)

    def get_slow_state_dict(self) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for name, mod in self.wrapped_modules.items():
            if mod.enable_slow:
                state[f"{name}.slow_A"] = mod.slow_A.detach().cpu().clone()
                state[f"{name}.slow_B"] = mod.slow_B.detach().cpu().clone()
        return state

    def get_fast_state_dict(self) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for name, mod in self.wrapped_modules.items():
            if mod.enable_fast:
                state[f"{name}.fast_A"] = mod.fast_A.detach().cpu().clone()
                state[f"{name}.fast_B"] = mod.fast_B.detach().cpu().clone()
        return state

    def save_checkpoint(self, path: str | Path, include_fast: bool = False, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "slow_target": self.slow_target,
                "fast_target": self.fast_target,
                "target_leaf_names": self.target_leaf_names,
                "r_slow": self.r_slow,
                "alpha_slow": self.alpha_slow,
                "r_fast": self.r_fast,
                "alpha_fast": self.alpha_fast,
            },
            "slow_state": self.get_slow_state_dict(),
            "metadata": metadata or {},
        }
        if include_fast:
            payload["fast_state"] = self.get_fast_state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path, load_fast: bool = False) -> dict:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        slow_state = payload["slow_state"]
        with torch.no_grad():
            for name, mod in self.wrapped_modules.items():
                if mod.enable_slow and f"{name}.slow_A" in slow_state:
                    mod.slow_A.copy_(slow_state[f"{name}.slow_A"].to(mod.slow_A.device, dtype=torch.float32))
                    mod.slow_B.copy_(slow_state[f"{name}.slow_B"].to(mod.slow_B.device, dtype=torch.float32))
            if load_fast and "fast_state" in payload:
                fast_state = payload["fast_state"]
                for name, mod in self.wrapped_modules.items():
                    if mod.enable_fast and f"{name}.fast_A" in fast_state:
                        mod.fast_A.copy_(fast_state[f"{name}.fast_A"].to(mod.fast_A.device, dtype=torch.float32))
                        mod.fast_B.copy_(fast_state[f"{name}.fast_B"].to(mod.fast_B.device, dtype=torch.float32))
        return payload.get("metadata", {})
