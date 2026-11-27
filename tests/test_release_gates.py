#!/usr/bin/env python3
"""
HomeoSleep-Brain v1.0 Release Gate Tests:
1. Zero-Overlap Verification between NREM General Anchors (40) and Retention MCQ Test Set (50).
2. Bursty Non-Uniform Stream Geometry Verification (30 Burst 1 + 60 Calm Lull + 40 Burst 2 = 130).
3. Offline CPU-Only Dashboard Smoke Test (verifies `/api/overview` and `/` work without GPU or `.pt` weights).
4. Repository Privacy & Cleanliness Guard (0 hardcoded `/Users/` paths or personal IDs in tracked files).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def test_anchor_retention_zero_overlap() -> None:
    ds = json.loads((ROOT / "data" / "world_dataset_v2.json").read_text(encoding="utf-8"))
    anchors = ds["anchor_samples"]
    ret_mcq = ds["eval_retention_mcq"]

    assert len(anchors) == 40, f"Expected 40 anchor samples, got {len(anchors)}"
    assert len(ret_mcq) == 50, f"Expected 50 retention MCQ items, got {len(ret_mcq)}"

    anchor_q = {_norm(x["question"]) for x in anchors}
    ret_q = {_norm(x["question"]) for x in ret_mcq}
    assert anchor_q.isdisjoint(ret_q), f"Overlap detected between anchors and retention MCQ: {anchor_q & ret_q}"

    # Verify high Jaccard similarity near-duplicates are also absent
    for a in anchors:
        ta = set(_norm(a["question"]).split()) - {"what", "is", "the", "of", "a", "an", "in", "which", "how", "many"}
        for r in ret_mcq:
            tr = set(_norm(r["question"]).split()) - {"what", "is", "the", "of", "a", "an", "in", "which", "how", "many"}
            if ta and tr:
                jacc = len(ta & tr) / len(ta | tr)
                assert jacc < 0.65, f"Near-duplicate anchor/retention pair ({jacc:.2f}): {a['question']} vs {r['question']}"

    # Verify every retention MCQ has valid A/B/C/D options and valid answer_letter
    for item in ret_mcq:
        assert set(item["choices"].keys()) == {"A", "B", "C", "D"}
        assert item["answer_letter"] in {"A", "B", "C", "D"}


def test_bursty_stream_structure() -> None:
    ds = json.loads((ROOT / "data" / "world_dataset_v2.json").read_text(encoding="utf-8"))
    streams = ds["streams"]
    assert len(streams) == 3
    assert [(s["regime"], len(s["items"])) for s in streams] == [
        ("burst_1", 30),
        ("calm_lull", 60),
        ("burst_2", 40),
    ]
    assert sum(len(s["items"]) for s in streams) == 130


def test_offline_dashboard_no_gpu() -> None:
    from dashboard.app import app

    client = TestClient(app)
    resp = client.get("/api/overview")
    assert resp.status_code == 200
    payload = resp.json()

    assert "v1" in payload and "v2" in payload and "v3" in payload
    assert "ours_v3_meta_bad" in payload["v3"]["summary"]
    assert "control_static_bad" in payload["v3"]["summary"]
    assert len(payload["v3"]["meta_trajectory_ours"]["trajectory"]) >= 4
    assert len(payload["v3"]["dreams"]) >= 30

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "HomeoSleep-Brain" in html_resp.text
    assert "phiThetaChart" in html_resp.text


def test_no_private_paths_or_secrets() -> None:
    forbidden_patterns = [
        (r"/Users/[A-Za-z0-9._-]+/", "macOS absolute user path"),
        (r"/home/[A-Za-z0-9._-]+/", "Linux absolute user path"),
        (r"C:\\Users\\[A-Za-z0-9._-]+\\", "Windows absolute user path"),
        (r"colab\.research\.google\.com/drive/[A-Za-z0-9_-]{15,}", "private Colab drive URL"),
        (r"[A-Za-z0-9._%+-]+@gmail\.com", "personal email address"),
    ]
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "venv"}
    skip_exts = {".pt", ".pth", ".bin", ".safetensors", ".png", ".jpg", ".jpeg", ".pyc", ".log", ".gz"}

    offenders: list[tuple[str, str]] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() in skip_exts or path.name in (".DS_Store", "checkpoint_state.json"):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in forbidden_patterns:
            if re.search(pat, text):
                offenders.append((str(path.relative_to(ROOT)), desc))

    assert not offenders, f"Private paths/IDs leaked in repo files: {offenders}"
