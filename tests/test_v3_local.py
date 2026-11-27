#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.3 Local Verification & Dry-Run Suite (Step 1 + Step 2):
1. Replays v0.2 saved dreams (`A05 x B01`, `A01 x B01`, `A07 x B07`, and all 10 v0.2 accepted
   dreams) through the new v0.3 Bridge Continuity Check (`len(shared_bridge) >= 2` +
   `BRIDGE_STOPWORDS` excluding `ambient/surface` + `S1 ∩ S2 ∩ shared_bridge != ∅`).
2. Audits ALL 1,225 pairs (`35 x 35`) in `data/world_dataset_v2.json` to confirm 35/35 true-pair
   recall and near-zero false-pair leakage.
3. Runs a full 6-cycle closed-loop Meta-Homeostasis RSI Dry-Run starting from maladjusted
   `BAD_INIT_PHI = (theta=0.85, lambda_kl=0.05, nrem_epochs=4, t_dream=1.05)` and verifies
   autonomous convergence into the healthy physiological target zone without any test-set access!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bridge_filter import audit_cot_dream, extract_bridge_tokens, get_shared_bridge_tokens
from src.meta_homeostasis import BAD_INIT_PHI, InteroceptiveTelemetry, MetaHomeostasisController


def test_v2_replay_and_full_matrix() -> None:
    print("=== TEST 1: v0.2 SAVED DREAM REPLAY (A05xB01 vs A01xB01 vs A07xB07 & ALL 10) ===")
    ds = json.loads(Path("data/world_dataset_v2.json").read_text(encoding="utf-8"))
    a_map = {x["id"]: x for x in ds["domain_a"]}
    b_map = {x["id"]: x for x in ds["domain_b"]}

    v2_dreams = [
        json.loads(l)
        for l in Path("results/v2/ours_full/dreams.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    v2_accepted = [d for d in v2_dreams if d["accepted"]]

    results_by_pair: dict[str, tuple[bool, str, list[str]]] = {}
    for d in v2_accepted:
        aid, bid = d["source_a_id"], d["source_b_id"]
        fa, fb = a_map[aid], b_map[bid]
        shared = get_shared_bridge_tokens(fa["fact"], fb["fact"])
        parsed = {
            "step1_a_to_bridge": d["step1_a_to_bridge"],
            "step2_bridge_to_b": d["step2_bridge_to_b"],
            "question": d["dream_question"],
            "conclusion": d["final_dream_answer"],
        }
        ok, reason = audit_cot_dream(parsed, fa, fb, shared)
        key = f"{aid}x{bid}"
        results_by_pair[key] = (ok, reason, shared)
        status = "PASS" if ok else f"BLOCKED ({reason})"
        print(f"  {key:8s} | shared={shared} -> {status}")

    # Critical assertions requested by user:
    assert results_by_pair["A05xB01"][0] is False, "A05xB01 false positive MUST be blocked!"
    assert "bridge" in results_by_pair["A05xB01"][1], f"Expected bridge rejection, got {results_by_pair['A05xB01'][1]}"
    assert results_by_pair["A01xB01"][0] is True, f"A01xB01 MUST pass, got {results_by_pair['A01xB01']}"
    assert results_by_pair["A07xB07"][0] is True, f"A07xB07 MUST pass, got {results_by_pair['A07xB07']}"

    # Also test a synthetic broken-continuity dream on a valid pair (A01xB01 where Step 1 & Step 2 fail to overlap!)
    broken_parsed = {
        "step1_a_to_bridge": "Surface ambient temperature drops to 19 kelv-orbs.",
        "step2_bridge_to_b": "Ambient air vibration reaches 88 kilo-varns so Silt-Clan halts salt-barter.",
        "question": "What happens to Silt-Clan when Zorvian Perihelion occurs?",
        "conclusion": "halts all salt-barter and seals the Obsidian Granary",
    }
    b_ok, b_reason = audit_cot_dream(broken_parsed, a_map["A01"], b_map["B01"], get_shared_bridge_tokens(a_map["A01"]["fact"], b_map["B01"]["fact"]))
    assert (not b_ok) and b_reason == "broken_bridge_continuity", f"Expected broken_bridge_continuity, got {b_ok}, {b_reason}"
    print(f"  [Synthetic Mismatch S1!=S2] -> BLOCKED ({b_reason}) [OK]")

    # Full 35 x 35 matrix audit
    true_pass = 0
    false_leak = 0
    for fa in ds["domain_a"]:
        for fb in ds["domain_b"]:
            sh = get_shared_bridge_tokens(fa["fact"], fb["fact"])
            if fa["paired_with"] == fb["id"]:
                if len(sh) >= 2:
                    true_pass += 1
            else:
                if len(sh) >= 2:
                    false_leak += 1
    print(f"\n=== TEST 2: FULL 1,225-PAIR MATRIX AUDIT (len(shared_bridge) >= 2) ===")
    print(f"  True pairs passed:  {true_pass}/35 ({100*true_pass/35:.1f}%)")
    print(f"  False pairs leaked: {false_leak}/1190 ({100*false_leak/1190:.2f}% leakage)")
    assert true_pass == 35, f"Expected 35/35 true pairs, got {true_pass}"
    assert false_leak <= 2, f"Too many false leaks: {false_leak}"


def test_meta_homeostasis_dry_run() -> None:
    print("\n=== TEST 3: META-HOMEOSTASIS RSI CLOSED-LOOP DRY-RUN (6 CYCLES FROM BAD_INIT_PHI) ===")
    ctrl = MetaHomeostasisController(initial_phi=BAD_INIT_PHI, enabled=True)
    print(f"  Init φ_0 = {ctrl.phi} (effective_min_buffer={ctrl.phi.effective_min_buffer()})")

    # Realistic coupled plant simulation of interoceptive signals responding to φ_t (ZERO test set!)
    cum_drift = 0.12
    for cyc in range(1, 7):
        phi = ctrl.phi
        buf = phi.effective_min_buffer()
        # Higher epochs -> lower under_consolidation; overloaded buffer -> higher under_consolidation
        uc = max(0.08, 1.85 - 0.13 * phi.nrem_epochs + 0.04 * max(0, buf - 13))
        # Low lambda_kl & large buffer -> higher drift; strong lambda_kl -> stabilizes drift
        drift_step = max(-0.04, 0.34 - 0.85 * phi.lambda_kl + 0.015 * max(0, buf - 14))
        pre_drift = cum_drift
        cum_drift = max(0.05, cum_drift + drift_step)
        # Hot T_dream -> high incomplete_cot_rate & low accept_rate; cool T_dream -> high accept_rate
        inc_rate = min(0.85, max(0.05, 0.65 * (phi.t_dream - 0.15)))
        acc_rate = max(0.08, min(0.85, 0.82 - 0.72 * (phi.t_dream - 0.15)))

        tel = InteroceptiveTelemetry(
            cycle=cyc,
            step=cyc * 20,
            regime="burst_1" if cyc <= 2 else "burst_2",
            buffer_consolidated=buf,
            under_consolidation=round(uc, 4),
            anchor_drift=round(cum_drift, 4),
            anchor_drift_pre=round(pre_drift, 4),
            anchor_drift_delta=round(cum_drift - pre_drift, 4),
            dream_candidates=12,
            dream_bridged_candidates=10,
            dream_accepted=int(round(10 * acc_rate)),
            dream_accept_rate=round(acc_rate, 4),
            incomplete_cot_count=int(round(12 * inc_rate)),
            incomplete_cot_rate=round(inc_rate, 4),
            bridge_reject_count=2,
        )
        rec = ctrl.wake_up_update(tel)
        p = rec["phi"]
        print(
            f"  Cycle #{cyc}: uc={uc:.2f}, drift={cum_drift:.2f} (Δ={tel.anchor_drift_delta:+.2f}), "
            f"acc={acc_rate:.2f}, inc={inc_rate:.2f} "
            f"==> φ_{cyc}=(θ={p['theta_fatigue']:.2f}, λ_KL={p['lambda_kl']:.2f}, N={p['nrem_epochs']}, T={p['t_dream']:.2f}, min_buf={rec['effective_min_buffer']})"
        )

    final = ctrl.phi
    assert final.theta_fatigue <= 0.74, f"theta_fatigue failed to self-lower: {final.theta_fatigue}"
    assert final.lambda_kl >= 0.25, f"lambda_kl failed to self-boost: {final.lambda_kl}"
    assert final.nrem_epochs >= 10, f"nrem_epochs failed to self-boost: {final.nrem_epochs}"
    assert final.t_dream <= 0.35, f"t_dream failed to self-cool: {final.t_dream}"

    out_path = Path("results/v3/dry_run_meta_trajectory.json")
    ctrl.save(out_path)
    print(f"\n  [OK] Meta-Homeostasis converged cleanly from BAD_INIT_PHI into optimal zone! Saved -> {out_path}")


if __name__ == "__main__":
    test_v2_replay_and_full_matrix()
    test_meta_homeostasis_dry_run()
    print("\nALL v0.3 STEP 1 & STEP 2 LOCAL VERIFICATION TESTS PASSED!")
