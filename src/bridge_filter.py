#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.3 — Strict Bridge Continuity & Anti-Chimera Dream Filter (`src/bridge_filter.py`).

Pure-Python module (zero GPU/transformers dependency so local unit tests run anywhere):
1. `BRIDGE_STOPWORDS`: filters generic environmental/adjectival filler words (`ambient`, `surface`,
   `local`, `upper`, `lower`, `atmospheric`, `coastal`, etc.) so two unrelated facts cannot spuriously
   pair on generic adjectives like `ambient`.
2. `get_shared_bridge_tokens(fact_a, fact_b)`: extracts domain-specific tokens (including numeric
   quantities like `88`, `19`, `42`) shared between Fact A and Fact B; v0.3 strictly requires
   `len(shared_bridge) >= 2`.
3. `audit_cot_dream(parsed, fa, fb, shared_bridge_tokens)`:
   - Enforces `len(shared_bridge_tokens) >= 2`.
   - **Bridge Continuity Check**: extracts domain token set $S_1$ from `Step 1 (A->Bridge)` and $S_2$
     from `Step 2 (Bridge->B)` and strictly requires `S1 ∩ S2 ∩ shared_bridge != ∅` (at least one
     core shared domain entity/unit token appears in BOTH Step 1 AND Step 2 AND both source facts).
     Otherwise rejects immediately as `broken_bridge_continuity`!
   - Enforces Anti-Chimera conclusion grounding (`>= 80%` grounded in Fact A/B), anti-repetition,
     and negation consistency.
"""

from __future__ import annotations

import re
import string
from typing import Any


BASE_STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "into", "when", "during", "over", "under",
    "this", "their", "they", "have", "only", "whenever", "after", "before", "above", "below",
    "all", "any", "its", "are", "was", "were", "will", "must", "can", "through", "across",
    "between", "within", "around", "about", "what", "which", "how", "where", "does", "takes",
    "then", "therefore", "causes", "cause", "triggers", "trigger", "occurs", "occur", "happens",
    "results", "result", "leads", "lead", "makes", "make", "turns", "turn", "becomes", "become",
    "immediate", "immediately", "strictly", "exclusively", "using", "upon", "them", "need",
    "should", "would", "could", "being", "been", "also", "more", "than", "such", "that", "there",
    "reaches", "reach", "exceeds", "exceed", "produces", "produce", "creates", "create", "forms",
    "form", "enters", "enter", "state", "effect", "event", "outcome", "action", "process",
}

# Generic environmental / descriptive words that MUST NOT form false cross-domain bridges
# (fixes v0.2's `A05 x B01` false positive that paired on `ambient`!)
BRIDGE_STOPWORDS = {
    "ambient", "surface", "local", "upper", "lower", "outer", "inner", "dense", "sharp",
    "high", "low", "exact", "exactly", "continuous", "sudden", "rapid", "steady", "brief",
    "standard", "natural", "planetary", "atmospheric", "coastal", "island", "ocean", "mountain",
    "thick", "pale", "warm", "bright", "dark", "pure", "raw", "solid", "liquid", "glowing",
    "luminous", "silky", "bitter", "brittle", "hollow", "spherical", "aligned", "rotating",
    "sterile", "vitreous", "chalk-white", "ultralight", "harmless", "persistent", "temporary",
    "three", "four", "five", "six", "nine", "twenty", "hours", "minutes", "days", "meters",
}

ALL_BRIDGE_STOP = BASE_STOPWORDS | BRIDGE_STOPWORDS


def normalize_text_basic(text: str) -> str:
    text = text.lower().strip()
    text = text.split("\n")[0].strip()
    punct = string.punctuation.replace("-", "")
    text = text.translate(str.maketrans("", "", punct))
    return re.sub(r"\s+", " ", text).strip()


def extract_content_tokens(text: str) -> set[str]:
    norm = normalize_text_basic(text)
    return {t for t in norm.split() if (len(t) >= 3 or t.isdigit()) and t not in BASE_STOPWORDS}


def extract_bridge_tokens(text: str) -> set[str]:
    """Extract domain-specific physical/entity/unit tokens, excluding generic filler like `ambient`/`surface`."""
    norm = normalize_text_basic(text)
    return {t for t in norm.split() if (len(t) >= 3 or t.isdigit()) and t not in ALL_BRIDGE_STOP}


def get_shared_bridge_tokens(fact_a: str, fact_b: str) -> list[str]:
    return sorted(extract_bridge_tokens(fact_a) & extract_bridge_tokens(fact_b))


def audit_cot_dream(
    parsed: dict[str, str],
    fa: dict[str, Any],
    fb: dict[str, Any],
    shared_bridge_tokens: list[str],
    min_shared_bridge: int = 2,
) -> tuple[bool, str]:
    r"""
    v0.3 Layer 1 Dream Auditor with strict Bridge Continuity Check:
    1. Requires `len(shared_bridge_tokens) >= 2` (blocks single-word spurious overlaps like `ambient`).
    2. Requires complete non-empty 2-Step CoT chain (Step 1, Step 2, Question, Conclusion).
    3. **Bridge Continuity Check**: extracts $S_1 = \text{extract\_bridge\_tokens}(Step 1)$ and
       $S_2 = \text{extract\_bridge\_tokens}(Step 2)$ and strictly requires:
           `S1 ∩ S2 ∩ shared_bridge_tokens != ∅`
       If empty (e.g., Step 1 talks about `19 kelv-orbs` while Step 2 talks about `88 kilo-varns`),
       rejects immediately with `broken_bridge_continuity`!
    4. Enforces Anti-Chimera grounding (`>= 80%` of conclusion content tokens grounded in Fact A/B),
       anti-repetition collapse, ASCII cleanliness, and negation consistency.
    """
    if len(shared_bridge_tokens) < min_shared_bridge:
        return False, f"no_causal_bridge_between_domains(shared={len(shared_bridge_tokens)}<{min_shared_bridge})"

    s1 = parsed.get("step1_a_to_bridge", "")
    s2 = parsed.get("step2_bridge_to_b", "")
    conc = parsed.get("conclusion", "")

    norm_c = normalize_text_basic(conc)
    if len(norm_c) < 3 or len(normalize_text_basic(s1)) < 8 or len(normalize_text_basic(s2)) < 8:
        return False, "incomplete_cot_chain"

    # Degenerate repetition check
    c_toks = norm_c.split()
    if len(c_toks) >= 5 and len(set(c_toks)) / len(c_toks) < 0.55:
        return False, "repetitive_collapse"
    if re.search(r"(.{3,})\1{2,}", norm_c):
        return False, "char_repetition_collapse"

    # Non-ASCII garble check
    if any(ord(ch) > 127 for ch in conc):
        return False, "non_ascii_garble"

    if norm_c in ("yes", "no", "true", "false") or norm_c.startswith("question"):
        return False, "non_factual_conclusion"

    # v0.3 STRICT BRIDGE CONTINUITY CHECK: S1 ∩ S2 ∩ shared_bridge != ∅
    bridge_set = set(shared_bridge_tokens)
    s1_bridge = extract_bridge_tokens(s1)
    s2_bridge = extract_bridge_tokens(s2)
    continuity_overlap = s1_bridge & s2_bridge & bridge_set
    if not continuity_overlap:
        return False, "broken_bridge_continuity"

    # Also verify Step 1 references Fact A and Step 2 references Fact B
    src_a_toks = extract_content_tokens(fa["fact"] + " " + fa["entity"])
    src_b_toks = extract_content_tokens(fb["fact"] + " " + fb["entity"])
    if not (extract_content_tokens(s1) & src_a_toks) or not (extract_content_tokens(s2) & src_b_toks):
        return False, "broken_bridge_continuity"

    # Anti-Chimera grounding check (>= 80% of conclusion content grounded in Fact A or Fact B)
    all_src_toks = src_a_toks | src_b_toks
    conc_content = extract_content_tokens(conc)
    if not conc_content:
        return False, "empty_conclusion_content"
    grounded_ratio = len(conc_content & all_src_toks) / len(conc_content)
    if grounded_ratio < 0.80:
        return False, f"chimera_or_invented_terms(grounded={grounded_ratio:.2f})"

    # Negation contradiction guard
    src_lower = (fa["fact"] + " " + fb["fact"]).lower()
    if (" never " in f" {norm_c} " or " cannot " in f" {norm_c} ") and not any(
        w in src_lower for w in ("never", "cannot", "forbid", "ban", "halt", "suspend")
    ):
        return False, "negation_conflict"

    return True, "ok"
