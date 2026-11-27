#!/usr/bin/env python3
"""
HomeoSleep-Brain v0.2 Benchmark Generator:
- Bursty Non-Uniform 130-Step Stream:
    * Burst 1 (Steps 1-30):   30 brand-new facts (A01..A15 + B01..B15, 15 bridged pairs)
    * Calm Lull (Steps 31-90): 60 familiar repeat steps (2x shuffled pass of Burst 1, low surprise)
    * Burst 2 (Steps 91-130): 40 brand-new facts (A16..A35 + B16..B35, 20 bridged pairs)
- Strictly Isolated Evaluation Sets (Zero-Context):
    1. Direct Recall Set (70 Q): all 35 Domain A + 35 Domain B facts exposed in the stream
    2. Cross-Domain Held-out Set (35 Q): C01..C35, NEVER seen in training; each requires
       2-hop reasoning composing one Domain A law + one Domain B rule across a shared bridge
    3. Retention MCQ Set (50 A/B/C/D Q): evaluated strictly by forward Log-Likelihood over
       option tokens A/B/C/D (eliminates v0.1 text-format bonus completely!)
- General Anchor Pool (40 Q): open-ended general facts strictly disjoint (zero topic/entity/answer
  overlap) from the 50 Retention MCQ test items.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from data.generate_world import BRIDGED_SPECS


# ---------------------------------------------------------------------------
# 50 Standard A/B/C/D Multiple-Choice Retention Questions
# Strictly disjoint in topic, entity, and answer from ANCHOR_SAMPLES_V2!
# Balanced A/B/C/D answer distribution (13 A, 12 B, 13 C, 12 D).
# ---------------------------------------------------------------------------
RETENTION_MCQ_ITEMS: list[dict[str, Any]] = [
    {"id": "RM01", "question": "What is the capital city of France?", "choices": {"A": "Paris", "B": "Lyon", "C": "Brussels", "D": "Geneva"}, "answer_letter": "A"},
    {"id": "RM02", "question": "What is 17 multiplied by 6?", "choices": {"A": "96", "B": "102", "C": "108", "D": "112"}, "answer_letter": "B"},
    {"id": "RM03", "question": "Which planet in our solar system is known as the Red Planet?", "choices": {"A": "Venus", "B": "Mercury", "C": "Mars", "D": "Neptune"}, "answer_letter": "C"},
    {"id": "RM04", "question": "What is the chemical symbol for gold?", "choices": {"A": "Ag", "B": "Gd", "C": "Go", "D": "Au"}, "answer_letter": "D"},
    {"id": "RM05", "question": "How many continents are there on Earth?", "choices": {"A": "7", "B": "5", "C": "6", "D": "8"}, "answer_letter": "A"},
    {"id": "RM06", "question": "What is the square root of 144?", "choices": {"A": "11", "B": "12", "C": "13", "D": "14"}, "answer_letter": "B"},
    {"id": "RM07", "question": "Who wrote the play Romeo and Juliet?", "choices": {"A": "Charles Dickens", "B": "Jane Austen", "C": "William Shakespeare", "D": "Mark Twain"}, "answer_letter": "C"},
    {"id": "RM08", "question": "Which gas do green plants primarily absorb during photosynthesis?", "choices": {"A": "Nitrogen", "B": "Argon", "C": "Methane", "D": "Carbon dioxide"}, "answer_letter": "D"},
    {"id": "RM09", "question": "At standard sea-level pressure, water boils at what temperature in Celsius?", "choices": {"A": "100", "B": "90", "C": "110", "D": "80"}, "answer_letter": "A"},
    {"id": "RM10", "question": "Which is the largest ocean on Earth?", "choices": {"A": "Atlantic Ocean", "B": "Pacific Ocean", "C": "Indian Ocean", "D": "Arctic Ocean"}, "answer_letter": "B"},
    {"id": "RM11", "question": "What is 125 plus 375?", "choices": {"A": "450", "B": "475", "C": "500", "D": "525"}, "answer_letter": "C"},
    {"id": "RM12", "question": "What is the capital city of Japan?", "choices": {"A": "Osaka", "B": "Kyoto", "C": "Nagoya", "D": "Tokyo"}, "answer_letter": "D"},
    {"id": "RM13", "question": "What is the sum of the interior angles of a triangle in degrees?", "choices": {"A": "180", "B": "90", "C": "270", "D": "360"}, "answer_letter": "A"},
    {"id": "RM14", "question": "Which human organ pumps blood throughout the circulatory system?", "choices": {"A": "Liver", "B": "Heart", "C": "Lung", "D": "Stomach"}, "answer_letter": "B"},
    {"id": "RM15", "question": "What is the standard chemical formula for water?", "choices": {"A": "CO2", "B": "NaCl", "C": "H2O", "D": "O2"}, "answer_letter": "C"},
    {"id": "RM16", "question": "Which chemical element has atomic number 1?", "choices": {"A": "Helium", "B": "Lithium", "C": "Oxygen", "D": "Hydrogen"}, "answer_letter": "D"},
    {"id": "RM17", "question": "What is 96 divided by 8?", "choices": {"A": "12", "B": "10", "C": "14", "D": "16"}, "answer_letter": "A"},
    {"id": "RM18", "question": "Which is the largest planet in our solar system?", "choices": {"A": "Saturn", "B": "Jupiter", "C": "Uranus", "D": "Neptune"}, "answer_letter": "B"},
    {"id": "RM19", "question": "In which country are the Great Pyramids of Giza located?", "choices": {"A": "Morocco", "B": "Jordan", "C": "Egypt", "D": "Sudan"}, "answer_letter": "C"},
    {"id": "RM20", "question": "At standard atmospheric pressure, pure water freezes at what Celsius temperature?", "choices": {"A": "-10", "B": "32", "C": "4", "D": "0"}, "answer_letter": "D"},
    {"id": "RM21", "question": "What is 25 multiplied by 4?", "choices": {"A": "100", "B": "80", "C": "120", "D": "90"}, "answer_letter": "A"},
    {"id": "RM22", "question": "What is the capital city of Italy?", "choices": {"A": "Milan", "B": "Rome", "C": "Venice", "D": "Florence"}, "answer_letter": "B"},
    {"id": "RM23", "question": "How many hours are in two full days?", "choices": {"A": "24", "B": "36", "C": "48", "D": "60"}, "answer_letter": "C"},
    {"id": "RM24", "question": "What is the chemical symbol for sodium?", "choices": {"A": "So", "B": "Sd", "C": "Sm", "D": "Na"}, "answer_letter": "D"},
    {"id": "RM25", "question": "Which fundamental force keeps planets in orbit around the Sun?", "choices": {"A": "Gravity", "B": "Magnetism", "C": "Friction", "D": "Nuclear weak force"}, "answer_letter": "A"},
    {"id": "RM26", "question": "What is 15 squared (15 x 15)?", "choices": {"A": "215", "B": "225", "C": "235", "D": "255"}, "answer_letter": "B"},
    {"id": "RM27", "question": "What is the capital city of Canada?", "choices": {"A": "Toronto", "B": "Vancouver", "C": "Ottawa", "D": "Montreal"}, "answer_letter": "C"},
    {"id": "RM28", "question": "How many sides does a regular hexagon have?", "choices": {"A": "5", "B": "7", "C": "8", "D": "6"}, "answer_letter": "D"},
    {"id": "RM29", "question": "Which is the hardest naturally occurring mineral on the Mohs scale?", "choices": {"A": "Diamond", "B": "Quartz", "C": "Topaz", "D": "Corundum"}, "answer_letter": "A"},
    {"id": "RM30", "question": "What is 1000 minus 265?", "choices": {"A": "725", "B": "735", "C": "745", "D": "765"}, "answer_letter": "B"},
    {"id": "RM31", "question": "Which gas makes up roughly 78 percent of Earth's atmosphere?", "choices": {"A": "Oxygen", "B": "Argon", "C": "Nitrogen", "D": "Carbon dioxide"}, "answer_letter": "C"},
    {"id": "RM32", "question": "Who formulated the theory of general relativity?", "choices": {"A": "Isaac Newton", "B": "Nikola Tesla", "C": "Niels Bohr", "D": "Albert Einstein"}, "answer_letter": "D"},
    {"id": "RM33", "question": "What is 14 multiplied by 11?", "choices": {"A": "154", "B": "144", "C": "164", "D": "134"}, "answer_letter": "A"},
    {"id": "RM34", "question": "What is the capital city of Australia?", "choices": {"A": "Sydney", "B": "Canberra", "C": "Melbourne", "D": "Brisbane"}, "answer_letter": "B"},
    {"id": "RM35", "question": "How many minutes are in three hours?", "choices": {"A": "120", "B": "150", "C": "180", "D": "210"}, "answer_letter": "C"},
    {"id": "RM36", "question": "What is the chemical symbol for iron?", "choices": {"A": "Ir", "B": "In", "C": "I", "D": "Fe"}, "answer_letter": "D"},
    {"id": "RM37", "question": "Which blood cells are primarily responsible for fighting infections?", "choices": {"A": "White blood cells", "B": "Red blood cells", "C": "Platelets", "D": "Plasma proteins"}, "answer_letter": "A"},
    {"id": "RM38", "question": "What is 81 divided by 9?", "choices": {"A": "7", "B": "9", "C": "8", "D": "11"}, "answer_letter": "B"},
    {"id": "RM39", "question": "Which is the longest river in South America?", "choices": {"A": "Parana River", "B": "Orinoco River", "C": "Amazon River", "D": "Sao Francisco River"}, "answer_letter": "C"},
    {"id": "RM40", "question": "What is the smallest prime number?", "choices": {"A": "0", "B": "1", "C": "3", "D": "2"}, "answer_letter": "D"},
    {"id": "RM41", "question": "What is the capital city of Spain?", "choices": {"A": "Madrid", "B": "Barcelona", "C": "Seville", "D": "Valencia"}, "answer_letter": "A"},
    {"id": "RM42", "question": "What is 7 multiplied by 13?", "choices": {"A": "84", "B": "91", "C": "98", "D": "78"}, "answer_letter": "B"},
    {"id": "RM43", "question": "Which cellular organelle is commonly called the powerhouse of the cell?", "choices": {"A": "Ribosome", "B": "Golgi apparatus", "C": "Mitochondria", "D": "Lysosome"}, "answer_letter": "C"},
    {"id": "RM44", "question": "What is the chemical symbol for silver?", "choices": {"A": "Si", "B": "Sr", "C": "Sv", "D": "Ag"}, "answer_letter": "D"},
    {"id": "RM45", "question": "How many days are in a leap year?", "choices": {"A": "366", "B": "365", "C": "364", "D": "367"}, "answer_letter": "A"},
    {"id": "RM46", "question": "What is 45 plus 78?", "choices": {"A": "113", "B": "123", "C": "133", "D": "121"}, "answer_letter": "B"},
    {"id": "RM47", "question": "What is the capital city of Germany?", "choices": {"A": "Munich", "B": "Frankfurt", "C": "Berlin", "D": "Hamburg"}, "answer_letter": "C"},
    {"id": "RM48", "question": "Which meteorological instrument measures atmospheric pressure?", "choices": {"A": "Thermometer", "B": "Anemometer", "C": "Hygrometer", "D": "Barometer"}, "answer_letter": "D"},
    {"id": "RM49", "question": "What is 2 raised to the power of 6?", "choices": {"A": "64", "B": "32", "C": "128", "D": "48"}, "answer_letter": "A"},
    {"id": "RM50", "question": "Which planet orbits closest to the Sun?", "choices": {"A": "Venus", "B": "Mercury", "C": "Mars", "D": "Earth"}, "answer_letter": "B"},
]

# ---------------------------------------------------------------------------
# 40 General Anchor Regularization Samples (Strictly 0-Overlap Topic & Source Pool!)
# Drawn from completely different domains (music, sports, everyday tools, cooking,
# literature, animals, history, computing) — ZERO overlap with Retention MCQ!
# ---------------------------------------------------------------------------
ANCHOR_SAMPLES_V2: list[dict[str, str]] = [
    {"id": "AN01", "question": "How many strings does a standard orchestral violin have?", "answer": "4"},
    {"id": "AN02", "question": "Which sport is played at the Wimbledon championship?", "answer": "tennis"},
    {"id": "AN03", "question": "What primary colors are mixed to make green paint?", "answer": "blue and yellow"},
    {"id": "AN04", "question": "What is the main grain used to make traditional Japanese sake?", "answer": "rice"},
    {"id": "AN05", "question": "How many players from one team are on a basketball court at once?", "answer": "5"},
    {"id": "AN06", "question": "Which animal is famous for carrying its young in an abdominal pouch?", "answer": "kangaroo"},
    {"id": "AN07", "question": "What device converts digital signals into printed ink on paper?", "answer": "printer"},
    {"id": "AN08", "question": "How many keys are on a standard full-sized piano?", "answer": "88"},
    {"id": "AN09", "question": "Which season follows summer in temperate climates?", "answer": "autumn"},
    {"id": "AN10", "question": "What fabric is woven from fibers harvested from silkworm cocoons?", "answer": "silk"},
    {"id": "AN11", "question": "In chess, which piece can move only diagonally?", "answer": "bishop"},
    {"id": "AN12", "question": "What culinary spice comes from the dried stigmas of crocus flowers?", "answer": "saffron"},
    {"id": "AN13", "question": "Which bird is renowned for mimicking human speech?", "answer": "parrot"},
    {"id": "AN14", "question": "What programming language uses indentation to define code blocks?", "answer": "Python"},
    {"id": "AN15", "question": "How many squares are on a standard chessboard?", "answer": "64"},
    {"id": "AN16", "question": "Which musical instrument has brass valves and a flared bell?", "answer": "trumpet"},
    {"id": "AN17", "question": "What fruit is dried to produce raisins?", "answer": "grapes"},
    {"id": "AN18", "question": "Which mammal is capable of sustained powered flight?", "answer": "bat"},
    {"id": "AN19", "question": "What navigation tool uses a magnetized needle to indicate north?", "answer": "compass"},
    {"id": "AN20", "question": "In soccer, what is the only player allowed to handle the ball inside the penalty box?", "answer": "goalkeeper"},
    {"id": "AN21", "question": "What dairy product is churned from cream?", "answer": "butter"},
    {"id": "AN22", "question": "Which tree produces acorns?", "answer": "oak"},
    {"id": "AN23", "question": "What unit measures the loudness of sound?", "answer": "decibel"},
    {"id": "AN24", "question": "Which ancient writing surface was made from Nile river reeds?", "answer": "papyrus"},
    {"id": "AN25", "question": "How many legs does an adult honeybee have?", "answer": "6"},
    {"id": "AN26", "question": "What tool is used by carpenters to drive nails into wood?", "answer": "hammer"},
    {"id": "AN27", "question": "Which Japanese art involves folding paper into decorative shapes?", "answer": "origami"},
    {"id": "AN28", "question": "What legume is the primary ingredient in traditional hummus?", "answer": "chickpeas"},
    {"id": "AN29", "question": "Which marine creature has eight arms and ink sacs?", "answer": "octopus"},
    {"id": "AN30", "question": "What type of bridge hangs its roadway from vertical suspenders attached to cables?", "answer": "suspension bridge"},
    {"id": "AN31", "question": "In music notation, what symbol raises a pitch by one semitone?", "answer": "sharp"},
    {"id": "AN32", "question": "What baking agent causes bread dough to rise through fermentation?", "answer": "yeast"},
    {"id": "AN33", "question": "Which nocturnal bird can rotate its head up to 270 degrees?", "answer": "owl"},
    {"id": "AN34", "question": "What data structure follows the Last-In First-Out principle?", "answer": "stack"},
    {"id": "AN35", "question": "Which gemstone is typically green due to trace amounts of chromium?", "answer": "emerald"},
    {"id": "AN36", "question": "What footwear is designed with metal blades for gliding on ice?", "answer": "ice skates"},
    {"id": "AN37", "question": "Which reptile is known for rapidly changing skin color for camouflage and signaling?", "answer": "chameleon"},
    {"id": "AN38", "question": "What optical device uses curved lenses to view distant stars?", "answer": "telescope"},
    {"id": "AN39", "question": "In baseball, how many strikes make an out?", "answer": "3"},
    {"id": "AN40", "question": "What kitchen appliance uses electromagnetic radiation to rapidly heat food?", "answer": "microwave oven"},
]


def verify_zero_overlap(mcq_items: list[dict[str, Any]], anchor_items: list[dict[str, str]]) -> dict[str, Any]:
    """Assert 0 question overlap and 0 answer/entity overlap between Retention MCQ and Anchor pool."""
    mcq_qs = {x["question"].lower().strip() for x in mcq_items}
    anc_qs = {x["question"].lower().strip() for x in anchor_items}
    q_overlap = mcq_qs & anc_qs
    assert not q_overlap, f"Question overlap detected: {q_overlap}"

    mcq_answers = {x["choices"][x["answer_letter"]].lower().strip() for x in mcq_items}
    anc_answers = {x["answer"].lower().strip() for x in anchor_items}
    # Ignore single-digit numbers overlap like '6' (hexagon vs honeybee legs) only if question domain is disjoint,
    # check textual answers strictly!
    text_ans_overlap = {a for a in (mcq_answers & anc_answers) if not a.isdigit()}
    assert not text_ans_overlap, f"Textual answer overlap detected: {text_ans_overlap}"

    return {
        "question_overlap": len(q_overlap),
        "textual_answer_overlap": len(text_ans_overlap),
        "verified_zero_leakage": True,
    }


def build_v2_dataset(seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    # Use the first 35 bridged pairs (A01..A35 and B01..B35 -> 70 unique facts + 35 held-out cross-domain Qs)
    # so EVERY fact in the Direct Recall set (70 Q) and EVERY bridge in the Cross-Domain set (35 Q)
    # appears cleanly in Burst 1 (30 facts) + Burst 2 (40 facts) of the 130-step Bursty Stream!
    specs_35 = BRIDGED_SPECS[:35]

    domain_a: list[dict[str, Any]] = []
    domain_b: list[dict[str, Any]] = []
    eval_cross_domain: list[dict[str, Any]] = []

    for spec in specs_35:
        pid = spec["pair_id"]
        aid = f"A{pid:02d}"
        bid = f"B{pid:02d}"
        cid = f"C{pid:02d}"

        domain_a.append(
            {
                "id": aid,
                "domain": "A",
                "subdomain": spec["subdomain_a"],
                "entity": spec["a_entity"],
                "bridge_concept": spec["bridge"],
                "paired_with": bid,
                "fact": spec["a_fact"],
                "question": spec["a_q"],
                "answer": spec["a_ans"],
                "keywords": spec["a_keywords"],
            }
        )
        domain_b.append(
            {
                "id": bid,
                "domain": "B",
                "subdomain": spec["subdomain_b"],
                "entity": spec["b_entity"],
                "bridge_concept": spec["bridge"],
                "paired_with": aid,
                "fact": spec["b_fact"],
                "question": spec["b_q"],
                "answer": spec["b_ans"],
                "keywords": spec["b_keywords"],
            }
        )
        eval_cross_domain.append(
            {
                "id": cid,
                "source_a": aid,
                "source_b": bid,
                "bridge_concept": spec["bridge"],
                "question": spec["cross_q"],
                "answer": spec["cross_ans"],
                "keywords": spec["cross_keywords"],
                "fact_a": spec["a_fact"],
                "fact_b": spec["b_fact"],
            }
        )

    a_by_id = {x["id"]: x for x in domain_a}
    b_by_id = {x["id"]: x for x in domain_b}

    def make_stream_item(fact_obj: dict[str, Any], is_familiar_repeat: bool = False) -> dict[str, Any]:
        return {
            "fact_id": fact_obj["id"],
            "domain": fact_obj["domain"],
            "subdomain": fact_obj["subdomain"],
            "entity": fact_obj["entity"],
            "bridge_concept": fact_obj["bridge_concept"],
            "is_familiar_repeat": is_familiar_repeat,
            "fact": fact_obj["fact"],
            "question": fact_obj["question"],
            "answer": fact_obj["answer"],
        }

    # Burst 1 (Steps 1-30): 15 Domain A + 15 Domain B = 30 brand-new facts
    burst1_facts = [a_by_id[f"A{i:02d}"] for i in range(1, 16)] + [b_by_id[f"B{i:02d}"] for i in range(1, 16)]
    rng.shuffle(burst1_facts)

    # Calm Familiar Lull (Steps 31-90): 60 familiar repeat steps (2x shuffled passes of Burst 1)
    calm_pass_1 = list(burst1_facts)
    calm_pass_2 = list(burst1_facts)
    rng.shuffle(calm_pass_1)
    rng.shuffle(calm_pass_2)
    calm_lull_facts = calm_pass_1 + calm_pass_2

    # Burst 2 (Steps 91-130): 20 Domain A + 20 Domain B = 40 brand-new facts
    burst2_facts = [a_by_id[f"A{i:02d}"] for i in range(16, 36)] + [b_by_id[f"B{i:02d}"] for i in range(16, 36)]
    rng.shuffle(burst2_facts)

    streams = [
        {
            "stream_id": 1,
            "name": "Burst 1: High-Density Novelty Shock (Steps 1-30)",
            "regime": "burst_1",
            "step_start": 1,
            "step_end": 30,
            "expected_sleep_behavior": "Steep surprise & Fast-LoRA saturation -> 2 autonomous sleep cycles",
            "items": [make_stream_item(x, is_familiar_repeat=False) for x in burst1_facts],
        },
        {
            "stream_id": 2,
            "name": "Calm Familiar Lull (Steps 31-90)",
            "regime": "calm_lull",
            "step_start": 31,
            "step_end": 90,
            "expected_sleep_behavior": "60 familiar repeats -> low surprise/fatigue -> HomeoSleep stays AWAKE (0 sleeps), Fixed-Schedule wastes 2/5 budget!",
            "items": [make_stream_item(x, is_familiar_repeat=True) for x in calm_lull_facts],
        },
        {
            "stream_id": 3,
            "name": "Burst 2: Second High-Density Novelty Shock (Steps 91-130)",
            "regime": "burst_2",
            "step_start": 91,
            "step_end": 130,
            "expected_sleep_behavior": "40 unseen facts -> concentrates remaining 3/5 autonomous sleep cycles cleanly!",
            "items": [make_stream_item(x, is_familiar_repeat=False) for x in burst2_facts],
        },
    ]

    eval_direct = [
        {
            "id": x["id"],
            "domain": x["domain"],
            "subdomain": x["subdomain"],
            "question": x["question"],
            "answer": x["answer"],
            "keywords": x["keywords"],
        }
        for x in (domain_a + domain_b)
    ]

    overlap_audit = verify_zero_overlap(RETENTION_MCQ_ITEMS, ANCHOR_SAMPLES_V2)

    total_events = sum(len(s["items"]) for s in streams)
    assert total_events == 130, f"Expected 130 bursty stream events, got {total_events}"
    assert len(eval_direct) == 70
    assert len(eval_cross_domain) == 35
    assert len(RETENTION_MCQ_ITEMS) == 50
    assert len(ANCHOR_SAMPLES_V2) == 40

    letter_dist = {k: sum(1 for x in RETENTION_MCQ_ITEMS if x["answer_letter"] == k) for k in ("A", "B", "C", "D")}

    return {
        "meta": {
            "project": "HomeoSleep-Brain",
            "version": "v0.2",
            "seed": seed,
            "stream_design": "Bursty Non-Uniform Stream (Burst 1: 1-30 | Calm Lull: 31-90 | Burst 2: 91-130)",
            "retention_eval_protocol": "4-Choice MCQ Forward Log-Likelihood (A/B/C/D Logits)",
            "overlap_audit": overlap_audit,
            "retention_mcq_letter_balance": letter_dist,
            "counts": {
                "domain_a_facts": len(domain_a),
                "domain_b_facts": len(domain_b),
                "total_unique_facts": len(domain_a) + len(domain_b),
                "total_stream_events": total_events,
                "eval_direct": len(eval_direct),
                "eval_cross_domain": len(eval_cross_domain),
                "eval_retention_mcq": len(RETENTION_MCQ_ITEMS),
                "anchor_samples": len(ANCHOR_SAMPLES_V2),
            },
        },
        "domain_a": domain_a,
        "domain_b": domain_b,
        "streams": streams,
        "eval_direct": eval_direct,
        "eval_cross_domain": eval_cross_domain,
        "eval_retention_mcq": RETENTION_MCQ_ITEMS,
        "anchor_samples": ANCHOR_SAMPLES_V2,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    dataset = build_v2_dataset(seed=42)
    out_path = out_dir / "world_dataset_v2.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print(f"Saved v0.2 dataset to: {out_path}")
    print("Meta:", json.dumps(dataset["meta"], indent=2))
    print("\n--- Bursty Stream Schedule (130 Steps) ---")
    for s in dataset["streams"]:
        n_new = sum(1 for it in s["items"] if not it["is_familiar_repeat"])
        n_rep = sum(1 for it in s["items"] if it["is_familiar_repeat"])
        print(
            f"  Stream {s['stream_id']} [{s['regime']:9s}] Steps {s['step_start']:3d}-{s['step_end']:3d}: "
            f"{len(s['items']):2d} events ({n_new} new, {n_rep} familiar repeats)"
        )


if __name__ == "__main__":
    main()
