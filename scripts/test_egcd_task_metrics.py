#!/usr/bin/env python3
"""Unit tests for MoA/DDI metrics (no GPU)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.egcd_task_metrics import (
    compute_rmr,
    compute_str,
    format_ddi_prompt,
    format_moa_prompt,
    select_ddi_pairs,
)


def test_rmr_detects_inhibit():
    text = "pde5a inhibits the activity of the pde6g which binds abcb1"
    names = ["pde5a", "pde6g", "abcb1"]
    r = compute_rmr(text, names)
    assert r["n_spans"] == 2
    assert r["rmr"] == 1.0
    assert r["n_with_relation"] == 2


def test_rmr_empty_without_verbs():
    text = "pde5a. pde6g. abcb1."
    r = compute_rmr(text, ["pde5a", "pde6g", "abcb1"])
    assert r["n_spans"] == 2
    assert r["rmr"] == 0.0


def test_str():
    g = ["cyp3a4", "pde5a", "abc"]
    s = compute_str(g, {"cyp3a4", "pde5a"}, {"cyp3a4", "abc"})
    assert s["n_shared"] == 1
    assert s["str"] == 1.0


def test_prompts():
    assert "mechanism of action" in format_moa_prompt("sildenafil").lower()
    assert "co-administration" in format_ddi_prompt("a", "b").lower()


def test_select_pairs():
    dt = {
        "d1": {"p1", "p2", "p3"},
        "d2": {"p2", "p4", "p5"},
        "d3": {"p9", "p10", "p11"},
    }
    pairs = select_ddi_pairs(dt, n_pairs=5, min_shared=1, seed=0)
    assert any(p["n_shared"] >= 1 for p in pairs)


if __name__ == "__main__":
    test_rmr_detects_inhibit()
    test_rmr_empty_without_verbs()
    test_str()
    test_prompts()
    test_select_pairs()
    print("OK")
