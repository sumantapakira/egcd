#!/usr/bin/env python3
"""Test the sampler and the EGP metrics on the bundled PrimeKG slice.

No language model is loaded. Generation is a fixed string that names one
protein from the sampled drug and one name that is not in the slice.
"""

from __future__ import annotations

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _ROOT)

from egcd_batch_eval import compute_detector_recall, compute_egp
from primekg_drug_sampler import load_drug_targets, select_drugs_stratified

KG = os.path.join(_ROOT, "dataset", "primekg", "kg.csv")


def test_sample_and_score():
    assert os.path.isfile(KG), KG
    targets = load_drug_targets(KG, min_targets=3)
    assert len(targets) >= 8
    report = select_drugs_stratified(targets, n_drugs=8, seed=42, include_multi_word=False)
    assert len(report.drugs) == 8

    drug = next(d.drug for d in report.drugs if any(len(p) >= 3 for p in targets[d.drug]))
    protein = next(p for p in sorted(targets[drug]) if len(p) >= 3)
    text = f"{drug} inhibits {protein} and notinventedxyz."
    proteins = set().union(*targets.values())

    recall = compute_detector_recall(text, [(0, 1, protein)], proteins)
    assert recall["r_d"] == 1.0
    assert recall["n_constrained_unique"] == 1

    egp = compute_egp(text, targets[drug], proteins)
    assert protein in egp["kg_valid_entities"]
    assert egp["egp"] is not None and 0.0 < egp["egp"] <= 1.0
    print(f"OK: sampled {len(report.drugs)} drugs; {drug} / {protein}; EGP={egp['egp']}")


if __name__ == "__main__":
    test_sample_and_score()
