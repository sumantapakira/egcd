#!/usr/bin/env python3
"""
Ontology completeness robustness: drop random fraction of local neighbours,
rebuild trie, measure EGP / target precision degradation under EGCD.

Usage:
  python scripts/egcd_ontology_robustness.py --n-drugs 50 --cpu --overwrite \
      --output results/egcd_ontology_robust_50.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import List, Optional, Set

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


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def drop_frac(names: Set[str], frac: float, rng: random.Random) -> Set[str]:
    items = sorted(names)
    if frac <= 0 or len(items) <= 1:
        return set(items)
    k_drop = min(len(items) - 1, int(round(len(items) * frac)))
    if k_drop <= 0:
        return set(items)
    drop = set(rng.sample(items, k_drop))
    return set(items) - drop


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--drop-fracs", default="0,0.05,0.10,0.20")
    p.add_argument("--output", default="results/egcd_ontology_robust_50.jsonl")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    summary_path = out_path.replace(".jsonl", "_summary.json")
    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)

    fracs = [float(x) for x in args.drop_fracs.split(",") if x.strip()]
    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    drugs = [s.drug for s in select_drugs_stratified(
        drug_targets, n_drugs=args.n_drugs, seed=args.seed
    ).drugs]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.hf_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    rng = random.Random(args.seed)
    buckets = {f: [] for f in fracs}
    t0 = time.time()

    for i, drug in enumerate(drugs, 1):
        full = set(drug_targets[drug])
        prompt = format_drug_prompt(drug)
        rec = {"drug": drug, "n_full": len(full), "conditions": {}}
        for frac in fracs:
            kept = drop_frac(full, frac, rng)
            # Evaluate membership vs kept trie; target precision vs FULL neighbours
            # (realistic: KG incomplete but true targets still known)
            trie, _ = build_ontology_trie(sorted(kept), tok)
            text, _, grounded = generate_egcd_periodic(
                model, tok, prompt, device, trie,
                max_new_tokens=args.max_new_tokens,
                n_entity_slots=4,
                free_slot_length=6,
            )
            egp_kept = compute_egp(text, kept, all_proteins)
            egp_full = compute_egp(text, full, all_proteins)
            names = [n for (_, _, n) in grounded]
            row = {
                "drop_frac": frac,
                "n_kept": len(kept),
                "egp_vs_kept": egp_kept.get("egp"),
                "tgt_vs_full": egp_full.get("target_precision"),
                "n_unique": len(set(x.lower() for x in names)),
                "grounded": names,
                "text": text[:160],
            }
            rec["conditions"][str(frac)] = row
            buckets[frac].append(row)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == 1:
            e0 = rec["conditions"]["0.0"]["egp_vs_kept"] if "0.0" in rec["conditions"] else rec["conditions"]["0"]["egp_vs_kept"]
            # key may be "0" or "0.0"
            key0 = "0.0" if "0.0" in rec["conditions"] else ("0" if "0" in rec["conditions"] else list(rec["conditions"].keys())[0])
            print(f"  [{i}/{len(drugs)}] {drug[:24]:<24} EGP0={rec['conditions'][key0]['egp_vs_kept']}")

    summary = {
        "n_drugs": len(drugs),
        "hf_model": args.hf_model,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {},
    }
    for frac in fracs:
        rows = buckets[frac]
        summary["aggregate"][str(frac)] = {
            "egp_vs_kept": mean([r["egp_vs_kept"] for r in rows if r["egp_vs_kept"] is not None]),
            "tgt_vs_full": mean([r["tgt_vs_full"] for r in rows if r["tgt_vs_full"] is not None]),
            "uniq": mean([float(r["n_unique"]) for r in rows]),
            "mean_n_kept": mean([float(r["n_kept"]) for r in rows]),
        }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {summary_path}")
    for frac, block in summary["aggregate"].items():
        print(f"  drop={frac}: {block}")


if __name__ == "__main__":
    main()
