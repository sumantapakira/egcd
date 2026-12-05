#!/usr/bin/env python3
"""Unit tests for EGCDPeriodicProcessor (no HF model required)."""

from __future__ import annotations

import os
import sys

import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _REPO_ROOT)

from src.utils.egcd_periodic_processor import EGCDPeriodicProcessor
from src.utils.logits_processors import _TrieNode


def _build_toy_trie() -> _TrieNode:
    """
    Trie for entities:
      token path [10, 11] → "foo"
      token path [20]     → "bar"
    """
    root = _TrieNode()
    n10 = _TrieNode()
    n11 = _TrieNode()
    n11.is_terminal = True
    n11.terminal_name = "foo"
    n10.children[11] = n11
    root.children[10] = n10

    n20 = _TrieNode()
    n20.is_terminal = True
    n20.terminal_name = "bar"
    root.children[20] = n20
    return root


def _scores(vocab: int = 64) -> torch.FloatTensor:
    # Prefer invalid token 0; constraints must override.
    s = torch.zeros(1, vocab)
    s[0, 0] = 5.0
    return s


def _ids(prompt_len: int, generated: list) -> torch.LongTensor:
    prompt = [1] * prompt_len
    return torch.tensor([prompt + generated], dtype=torch.long)


def test_periodic_forces_multiple_slots():
    root = _build_toy_trie()
    prompt_len = 3
    proc = EGCDPeriodicProcessor(
        prompt_len=prompt_len,
        trie_root=root,
        vocab_size=64,
        n_entity_slots=2,
        free_slot_length=2,
        max_entity_tokens=4,
        ban_completed=True,
    )
    proc.reset()

    # Slot 1 start: must pick entity-start (10 or 20), not 0
    s = proc(_ids(prompt_len, []), _scores())
    assert s[0, 0].item() == float("-inf")
    assert s[0, 10].item() == 0.0 or s[0, 20].item() == 0.0

    # Continue "foo": after [10], only 11 valid
    s = proc(_ids(prompt_len, [10]), _scores())
    assert s[0, 11].item() == 0.0
    assert s[0, 0].item() == float("-inf")

    # "foo" complete → FREE for next token
    s = proc(_ids(prompt_len, [10, 11]), _scores())
    assert s[0, 0].item() == 5.0  # unconstrained
    assert len(proc.grounded_entities) == 1
    assert proc.grounded_entities[0][2] == "foo"

    # Still FREE (free_slot_length=2)
    s = proc(_ids(prompt_len, [10, 11, 5]), _scores())
    assert s[0, 0].item() == 5.0

    # After 2 free tokens, force ENTITY slot 2 — "foo" banned → only "bar" (20)
    s = proc(_ids(prompt_len, [10, 11, 5, 6]), _scores())
    assert s[0, 0].item() == float("-inf")
    assert s[0, 20].item() == 0.0
    assert s[0, 10].item() == float("-inf")

    # Complete "bar" in one token
    s = proc(_ids(prompt_len, [10, 11, 5, 6, 20]), _scores())
    assert len(proc.grounded_entities) == 2
    assert proc.grounded_entities[1][2] == "bar"
    assert proc.n_slots_completed == 2

    print("OK: test_periodic_forces_multiple_slots")


def test_soft_penalty_does_not_hard_ban():
    root = _build_toy_trie()
    proc = EGCDPeriodicProcessor(
        prompt_len=2,
        trie_root=root,
        vocab_size=64,
        n_entity_slots=1,
        free_slot_length=2,
        soft_penalty=5.0,
    )
    proc.reset()
    s = _scores()
    out = proc(_ids(2, []), s)
    # Disallowed token 0 is penalized, not −inf
    assert out[0, 0].item() == 5.0 - 5.0  # original 5.0 plus −λ
    assert out[0, 10].item() == 0.0  # allowed start unchanged (scores was 0)
    print("OK: test_soft_penalty_does_not_hard_ban")


def test_detector_recall_capped():
    sys.path.insert(0, _SCRIPT_DIR)
    from egcd_batch_eval import compute_detector_recall

    grounded = [(0, 1, "pde6h"), (5, 6, "pde6h")]  # multiplicity
    text = "pde6h to inhibit the pde6h complex"
    proteins = {"pde6h", "akt"}
    out = compute_detector_recall(text, grounded, proteins)
    assert out["r_d"] is not None
    assert 0.0 <= out["r_d"] <= 1.0
    assert out["n_constrained_unique"] == 1
    assert out["r_d"] == 1.0  # only pde6h detected, and it was constrained
    print("OK: test_detector_recall_capped", out)


if __name__ == "__main__":
    test_periodic_forces_multiple_slots()
    test_soft_penalty_does_not_hard_ban()
    test_detector_recall_capped()
    print("All unit tests passed.")
