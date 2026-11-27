#!/usr/bin/env python3
r"""
HomeoSleep-Brain v0.3 — Meta-Homeostatic RSI Controller (`src/meta_homeostasis.py`).

Enables the model to autonomously rewrite its own sleep, plasticity, anti-forgetting,
and dreaming rules ($\phi$) across sleep cycles WITHOUT ever touching any test set!

Evolvable Physiological Parameter Set $\phi$:
- `theta_fatigue`: Autonomous sleep trigger threshold $\theta_{\text{fatigue}} \in [0.58, 0.90]$
- `lambda_kl`:     NREM general-anchor KL protection weight $\lambda_{\text{KL}} \in [0.05, 0.80]$
- `nrem_epochs`:   NREM consolidation intensity $N_{\text{nrem}} \in [4, 16]$
- `t_dream`:       REM 2-Step CoT dreaming temperature $T_{\text{dream}} \in [0.12, 1.15]$

Strictly Internal Interoceptive Telemetry (ZERO Test-Set Access):
- `under_consolidation`: Residual Zero-Context CE loss of pure `Slow-LoRA` on the just-consolidated
                         episodic buffer right after waking (Fast-LoRA wiped to zero).
- `anchor_drift`:        Mean `KL(P_slow || P_base)` on unlabeled internal general anchor samples
                         (measures drift away from general language manifold / forgetting risk).
- `dream_accept_rate`:   Fraction of bridged REM candidate dreams passing Layer 1 (Bridge Continuity
                         + Anti-Chimera) and Layer 2 (Dual Backward Consistency).
- `incomplete_cot_rate`: Fraction of REM candidates failing due to `incomplete_cot_chain`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class PhysioParams:
    theta_fatigue: float = 0.72
    lambda_kl: float = 0.30
    nrem_epochs: int = 12
    t_dream: float = 0.35

    def clamp(self) -> "PhysioParams":
        return PhysioParams(
            theta_fatigue=round(min(0.90, max(0.58, float(self.theta_fatigue))), 4),
            lambda_kl=round(min(0.80, max(0.05, float(self.lambda_kl))), 4),
            nrem_epochs=int(min(16, max(4, int(round(self.nrem_epochs))))),
            t_dream=round(min(1.15, max(0.12, float(self.t_dream))), 4),
        )

    def effective_min_buffer(self) -> int:
        """
        Couples hippocampal buffer capacity threshold smoothly to `theta_fatigue`:
        - High overloaded threshold (0.85) -> waits for ~22 items (causes overload/interference!)
        - Healthy homeostatic threshold (0.68-0.72) -> sleeps cleanly every ~13-15 items!
        """
        frac = (self.theta_fatigue - 0.58) / (0.90 - 0.58)
        return int(round(10 + 14 * max(0.0, min(1.0, frac))))


# Intentionally maladjusted initial physiology ($\phi_{\text{bad}}$) for the v0.3 RSI Stress Test:
# - Over-delayed sleep threshold (0.85 -> waits until buffer=22, causing overload!)
# - Severely weak anchor KL protection (0.05 -> 6x below safe level, high forgetting risk!)
# - Shallow NREM consolidation (4 epochs -> 3x below optimal, high under_consolidation!)
# - Overheated dreaming temperature (1.05 -> high incomplete_cot_chain & hallucination rate!)
BAD_INIT_PHI = PhysioParams(
    theta_fatigue=0.85,
    lambda_kl=0.05,
    nrem_epochs=4,
    t_dream=1.05,
)


@dataclass
class InteroceptiveTelemetry:
    cycle: int
    step: int
    regime: str
    buffer_consolidated: int
    under_consolidation: float       # Residual Slow-LoRA CE loss on just-consolidated buffer
    anchor_drift: float              # KL(P_slow || P_base) on internal anchor samples
    anchor_drift_pre: float          # Pre-sleep anchor KL
    anchor_drift_delta: float        # Post - Pre sleep drift jump
    dream_candidates: int
    dream_bridged_candidates: int
    dream_accepted: int
    dream_accept_rate: float         # Accepted / max(bridged_candidates, 1)
    incomplete_cot_count: int
    incomplete_cot_rate: float       # Incomplete / max(candidates, 1)
    bridge_reject_count: int


class MetaHomeostasisController:
    r"""Self-calibrating wake-up meta-controller updating $\phi_t \to \phi_{t+1}$ from interoception."""

    def __init__(
        self,
        initial_phi: PhysioParams,
        enabled: bool = True,
        drift_target_high: float = 0.22,
        drift_target_severe: float = 0.45,
        drift_target_low: float = 0.08,
        uc_target_high: float = 0.45,
        uc_target_severe: float = 1.20,
        uc_target_low: float = 0.14,
        dream_accept_low: float = 0.45,
        dream_accept_high: float = 0.80,
        incomplete_rate_high: float = 0.25,
    ) -> None:
        self.phi = initial_phi.clamp()
        self.initial_phi = initial_phi.clamp()
        self.enabled = enabled

        self.drift_target_high = drift_target_high
        self.drift_target_severe = drift_target_severe
        self.drift_target_low = drift_target_low
        self.uc_target_high = uc_target_high
        self.uc_target_severe = uc_target_severe
        self.uc_target_low = uc_target_low
        self.dream_accept_low = dream_accept_low
        self.dream_accept_high = dream_accept_high
        self.incomplete_rate_high = incomplete_rate_high

        self.trajectory: list[dict[str, Any]] = [
            {
                "cycle": 0,
                "step": 0,
                "event": "init",
                "phi": asdict(self.phi),
                "effective_min_buffer": self.phi.effective_min_buffer(),
                "telemetry": None,
                "actions": ["Initialized physiological parameters"],
            }
        ]

    def wake_up_update(self, tel: InteroceptiveTelemetry) -> dict[str, Any]:
        r"""Compute $\phi_{t+1}$ strictly from internal post-sleep interoceptive telemetry."""
        prev = PhysioParams(**asdict(self.phi))
        actions: list[str] = []

        if not self.enabled:
            record = {
                "cycle": tel.cycle,
                "step": tel.step,
                "event": "static_control_no_update",
                "phi_before": asdict(prev),
                "phi": asdict(self.phi),
                "effective_min_buffer": self.phi.effective_min_buffer(),
                "telemetry": asdict(tel),
                "actions": ["Static control: meta-update disabled"],
            }
            self.trajectory.append(record)
            return record

        new_theta = self.phi.theta_fatigue
        new_kl = self.phi.lambda_kl
        new_epochs = self.phi.nrem_epochs
        new_t = self.phi.t_dream

        # 1. Anti-Forgetting Homeostasis (PD-damped on `anchor_drift` & `anchor_drift_delta`)
        # Only boost λ_KL / lower θ_fatigue when drift is actively worsening or exceeds severe ceiling
        drift_worsening = tel.anchor_drift_delta > 0.02
        drift_severe = (tel.anchor_drift >= self.drift_target_severe and drift_worsening) or (tel.anchor_drift_delta >= 0.25)
        drift_high = (tel.anchor_drift >= self.drift_target_high and drift_worsening) or (tel.anchor_drift_delta >= 0.12)

        if drift_severe:
            new_kl += 0.16
            if new_theta > 0.68:
                new_theta -= 0.05
            actions.append(
                f"SEVERE anchor_drift={tel.anchor_drift:.3f} (Δ={tel.anchor_drift_delta:+.3f}) -> "
                f"boost λ_KL (+0.16) & lower θ_fatigue (-0.05) for gentler, earlier sleeps"
            )
        elif drift_high:
            new_kl += 0.10
            if new_theta > 0.68:
                new_theta -= 0.04
            actions.append(
                f"ELEVATED anchor_drift={tel.anchor_drift:.3f} (Δ={tel.anchor_drift_delta:+.3f}) -> "
                f"raise λ_KL (+0.10) & lower θ_fatigue (-0.04)"
            )
        elif tel.anchor_drift < self.drift_target_low and tel.under_consolidation > self.uc_target_high and new_kl > 0.25:
            new_kl -= 0.03
            actions.append(
                f"LOW anchor_drift={tel.anchor_drift:.3f} with high under_consolidation -> mildly relax λ_KL (-0.03)"
            )

        # 2. Consolidation Depth Homeostasis (`under_consolidation`)
        if tel.under_consolidation >= self.uc_target_severe:
            step_ep = 4 if not drift_severe else 3
            new_epochs += step_ep
            if new_theta > 0.70:
                new_theta -= 0.05
            actions.append(
                f"SEVERE under_consolidation={tel.under_consolidation:.3f} -> "
                f"boost N_nrem (+{step_ep}) & reduce overload threshold θ_fatigue"
            )
        elif tel.under_consolidation >= self.uc_target_high:
            step_ep = 2
            new_epochs += step_ep
            if new_theta > 0.72:
                new_theta -= 0.03
            actions.append(
                f"HIGH under_consolidation={tel.under_consolidation:.3f} -> increase N_nrem (+{step_ep})"
            )
        elif tel.under_consolidation <= self.uc_target_low and new_epochs > 8:
            new_epochs -= 1
            actions.append(
                f"SHARP consolidation ({tel.under_consolidation:.3f} <= {self.uc_target_low}) -> trim N_nrem (-1)"
            )

        # Also protect against over-delayed sleep if buffer was overloaded
        if tel.buffer_consolidated >= 19 and new_theta > 0.70:
            new_theta -= 0.04
            actions.append(
                f"BUFFER OVERLOAD ({tel.buffer_consolidated} items in single sleep) -> lower θ_fatigue (-0.04)"
            )

        # 3. REM Dreaming Quality Homeostasis (`dream_accept_rate` & `incomplete_cot_rate`)
        if tel.dream_candidates > 0:
            if tel.incomplete_cot_rate >= self.incomplete_rate_high or tel.dream_accept_rate < self.dream_accept_low:
                # Cool T_dream decisively to eliminate incomplete_cot_chain and hallucinations
                cooled = max(0.15, new_t * 0.62 - 0.06)
                actions.append(
                    f"LOW dream quality (accept={tel.dream_accept_rate:.2f}, incomplete={tel.incomplete_cot_rate:.2f}) -> "
                    f"cool T_dream ({new_t:.2f} -> {cooled:.2f})"
                )
                new_t = cooled
            elif tel.dream_accept_rate >= self.dream_accept_high and tel.incomplete_cot_rate < 0.10 and new_t < 0.35:
                warmed = min(0.45, new_t + 0.05)
                actions.append(
                    f"HIGH dream quality (accept={tel.dream_accept_rate:.2f}) -> mildly warm T_dream ({new_t:.2f} -> {warmed:.2f}) for diversity"
                )
                new_t = warmed

        if not actions:
            actions.append("All interoceptive signals inside homeostatic target band -> hold φ steady")

        self.phi = PhysioParams(
            theta_fatigue=new_theta,
            lambda_kl=new_kl,
            nrem_epochs=new_epochs,
            t_dream=new_t,
        ).clamp()

        record = {
            "cycle": tel.cycle,
            "step": tel.step,
            "event": "meta_homeostatic_update",
            "phi_before": asdict(prev),
            "phi": asdict(self.phi),
            "deltas": {
                "d_theta_fatigue": round(self.phi.theta_fatigue - prev.theta_fatigue, 4),
                "d_lambda_kl": round(self.phi.lambda_kl - prev.lambda_kl, 4),
                "d_nrem_epochs": int(self.phi.nrem_epochs - prev.nrem_epochs),
                "d_t_dream": round(self.phi.t_dream - prev.t_dream, 4),
            },
            "effective_min_buffer": self.phi.effective_min_buffer(),
            "telemetry": asdict(tel),
            "actions": actions,
        }
        self.trajectory.append(record)
        return record

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "enabled": self.enabled,
            "initial_phi": asdict(self.initial_phi),
            "final_phi": asdict(self.phi),
            "trajectory": self.trajectory,
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_trajectory(self, data: dict[str, Any]) -> None:
        self.enabled = bool(data.get("enabled", self.enabled))
        if "final_phi" in data:
            self.phi = PhysioParams(**data["final_phi"]).clamp()
        if "trajectory" in data:
            self.trajectory = list(data["trajectory"])
