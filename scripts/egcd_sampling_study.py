#!/usr/bin/env python3
"""
EGCD under greedy vs sampling (temperature / top-p).

Usage:
  python scripts/egcd_sampling_study.py --n-drugs 20 --cpu \
      --output results/egcd_sampling_20.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _REPO_ROOT)

from primekg_drug_sampler import load_drug_targets, select_drugs_stratified  # noqa: E402
from egcd_batch_eval import (  # noqa: E402
    compute_egp,
    format_drug_prompt,
    generate_egcd_periodic,
    load_all_protein_names,
    load_drug_protein_edges,
)
from src.utils.egcd_processor import build_ontology_trie  # noqa: E402


def artifact(text: str) -> bool:
    t = (text or "").lower()
    return ("abstract" in t and "truncat" in t) or t.count("(") >= 2


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


CONFIGS = [
    {"name": "greedy", "do_sample": False, "temperature": 1.0, "top_p": 1.0},
    {"name": "temp0.7", "do_sample": True, "temperature": 0.7, "top_p": 1.0},
    {"name": "topp0.9", "do_sample": True, "temperature": 1.0, "top_p": 0.9},
    {"name": "temp0.7_topp0.9", "do_sample": True, "temperature": 0.7, "top_p": 0.9},
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--n-entity-slots", type=int, default=4)
    p.add_argument("--free-slot-length", type=int, default=6)
    p.add_argument("--output", default="results/egcd_sampling_20.json")
    args = p.parse_args()

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    samples = select_drugs_stratified(
        drug_targets, n_drugs=args.n_drugs, seed=args.seed
    ).drugs
    drugs = [s.drug if hasattr(s, "drug") else str(s) for s in samples]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.hf_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    # Seed for sampling reproducibility
    torch.manual_seed(args.seed)

    per_cfg = {c["name"]: [] for c in CONFIGS}
    t0 = time.time()
    for i, drug in enumerate(drugs, 1):
        known = drug_targets[drug]
        prompt = format_drug_prompt(drug)
        trie, _ = build_ontology_trie(sorted(known), tok)
        for cfg in CONFIGS:
            text, _, grounded = generate_egcd_periodic(
                model, tok, prompt, device, trie,
                max_new_tokens=args.max_new_tokens,
                n_entity_slots=args.n_entity_slots,
                free_slot_length=args.free_slot_length,
                do_sample=cfg["do_sample"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
            )
            egp = compute_egp(text, known, all_proteins)
            names = [n for (_, _, n) in grounded]
            per_cfg[cfg["name"]].append({
                "drug": drug,
                "egp": egp.get("egp"),
                "target_precision": egp.get("target_precision"),
                "n_unique": len(set(x.lower() for x in names)),
                "abs": 1.0 if artifact(text) else 0.0,
                "text": text[:160],
            })
        if i % 5 == 0 or i == 1:
            g = per_cfg["greedy"][-1]
            print(f"  [{i}/{len(drugs)}] {drug[:24]} greedy EGP={g['egp']} uniq={g['n_unique']}")

    table = []
    for cfg in CONFIGS:
        rows = per_cfg[cfg["name"]]
        table.append({
            "config": cfg,
            "n": len(rows),
            "egp_mean": mean([r["egp"] for r in rows if r["egp"] is not None]),
            "tgt_mean": mean([r["target_precision"] for r in rows if r["target_precision"] is not None]),
            "uniq_mean": mean([float(r["n_unique"]) for r in rows]),
            "abs_rate": mean([r["abs"] for r in rows]),
        })

    out = {
        "n_drugs": len(drugs),
        "seed": args.seed,
        "hf_model": args.hf_model,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": table,
        "examples": {k: v[:3] for k, v in per_cfg.items()},
    }
    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"{'Config':<20} {'EGP':>6} {'TgtP':>6} {'Uniq':>5} {'Abs%':>5}")
    for r in table:
        print(
            f"{r['config']['name']:<20} "
            f"{(r['egp_mean'] or float('nan')):6.3f} "
            f"{(r['tgt_mean'] or float('nan')):6.3f} "
            f"{(r['uniq_mean'] or float('nan')):5.2f} "
            f"{(r['abs_rate'] or float('nan')):5.2f}"
        )


if __name__ == "__main__":
    main()
