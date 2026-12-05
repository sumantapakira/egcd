#!/usr/bin/env python3
"""Unit tests for artifact cleanup / scoring (no GPU)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.egcd_artifact_mitigation import (
    artifact_score,
    has_abstract_artifact,
    pick_best_candidate,
    postprocess_artifacts,
)


def test_postprocess_strips_abstract():
    raw = "pde5a pathway. (ABSTRACT TRUNCATED AT pde6g). abcb1."
    clean = postprocess_artifacts(raw)
    assert "abstract" not in clean.lower()
    assert "pde5a" in clean.lower()


def test_artifact_score_orders():
    clean = "pde5a inhibits the pde6g complex."
    bad = "pde5a. (1). (2). (ABSTRACT TRUNCATED AT x)."
    assert artifact_score(clean) < artifact_score(bad)
    assert has_abstract_artifact(bad)
    assert not has_abstract_artifact(clean)


def test_pick_best_prefers_clean():
    rows = [
        {"text": "a", "artifact_score": 3.0, "n_unique": 4},
        {"text": "b", "artifact_score": 0.5, "n_unique": 3},
    ]
    best = pick_best_candidate(rows)
    assert best["text"] == "b"


if __name__ == "__main__":
    test_postprocess_strips_abstract()
    test_artifact_score_orders()
    test_pick_best_prefers_clean()
    print("OK")
