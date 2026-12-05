#!/usr/bin/env python3
"""
Evaluate EGCD artifact mitigations vs default K=4/free=6.

Strategies:
  default     — K=4, free=6, no cleanup
  cleanup     — default + postprocess_artifacts
  free4       — K=4, free=4 (ablation-motivated)
  rerank      — decode schedule grid; pick lowest artifact_score
  adaptive    — escalate K while score stays low

Usage:
  python scripts/egcd_artifact_mitigation_eval.py \
      --n-drugs 50 --cpu --overwrite \
      --output results/egcd_artifact_mitigation_50.jsonl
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
from src.utils.egcd_artifact_mitigation import (  # noqa: E402
    artifact_score,
    generate_egcd_adaptive,
    generate_egcd_rerank,
    has_abstract_artifact,
    postprocess_artifacts,
)


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--output", default="results/egcd_artifact_mitigation_50.jsonl")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    summary_path = out_path.replace(".jsonl", "_summary.json")
    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    samples = select_drugs_stratified(drug_targets, n_drugs=args.n_drugs, seed=args.seed).drugs
    drugs = [s.drug for s in samples]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    tok = AutoTokenizer.from_pretrained(args.hf_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    strategies = ("default", "cleanup", "free4", "rerank", "adaptive")
    buckets = {s: [] for s in strategies}
    t0 = time.time()

    for i, drug in enumerate(drugs, 1):
        known = drug_targets[drug]
        prompt = format_drug_prompt(drug)
        trie, _ = build_ontology_trie(sorted(known), tok)

        def _gen(n_entity_slots, free_slot_length, **_kw):
            return generate_egcd_periodic(
                model, tok, prompt, device, trie,
                max_new_tokens=args.max_new_tokens,
                n_entity_slots=n_entity_slots,
                free_slot_length=free_slot_length,
            )

        # default
        text_d, _, g_d = _gen(4, 6)
        # cleanup
        text_c = postprocess_artifacts(text_d)
        # free4
        text_f, _, g_f = _gen(4, 4)
        text_f = postprocess_artifacts(text_f)
        # rerank
        text_r, _, g_r, meta_r = generate_egcd_rerank(_gen, cleanup=True)
        # adaptive
        text_a, _, g_a, meta_a = generate_egcd_adaptive(_gen, cleanup=True)

        variants = {
            "default": (text_d, g_d, None),
            "cleanup": (text_c, g_d, None),
            "free4": (text_f, g_f, None),
            "rerank": (text_r, g_r, meta_r),
            "adaptive": (text_a, g_a, meta_a),
        }
        rec = {"drug": drug, "n_targets": len(known)}
        for name, (text, grounded, meta) in variants.items():
            names = [n for (_, _, n) in grounded]
            egp = compute_egp(text, known, all_proteins)
            row = {
                "text": text[:200],
                "egp": egp.get("egp"),
                "target_precision": egp.get("target_precision"),
                "n_unique": len(set(x.lower() for x in names)),
                "abs": 1.0 if has_abstract_artifact(text) else 0.0,
                "artifact_score": artifact_score(text),
                "meta": meta,
            }
            rec[name] = row
            buckets[name].append(row)

        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == 1:
            print(
                f"  [{i}/{len(drugs)}] {drug[:24]:<24} "
                f"defAbs={rec['default']['abs']} "
                f"rerankAbs={rec['rerank']['abs']} "
                f"adapAbs={rec['adaptive']['abs']} "
                f"sch={rec['rerank']['meta']['chosen_schedule']}"
            )

    summary = {
        "n_drugs": len(drugs),
        "hf_model": args.hf_model,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {},
    }
    for name, rows in buckets.items():
        summary["aggregate"][name] = {
            "egp_mean": mean([r["egp"] for r in rows if r["egp"] is not None]),
            "tgt_mean": mean([r["target_precision"] for r in rows if r["target_precision"] is not None]),
            "uniq_mean": mean([float(r["n_unique"]) for r in rows]),
            "abs_rate": mean([r["abs"] for r in rows]),
            "artifact_score_mean": mean([r["artifact_score"] for r in rows]),
            "clean_rate": mean([1.0 - r["abs"] for r in rows]),
        }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"Summary → {summary_path}")
    print(f"{'Strategy':<12} {'EGP':>6} {'TgtP':>6} {'Uniq':>5} {'Abs%':>5} {'Clean%':>6} {'ArtSc':>6}")
    for name in strategies:
        a = summary["aggregate"][name]
        print(
            f"{name:<12} "
            f"{(a['egp_mean'] or float('nan')):6.3f} "
            f"{(a['tgt_mean'] or float('nan')):6.3f} "
            f"{(a['uniq_mean'] or float('nan')):5.2f} "
            f"{(a['abs_rate'] or float('nan')):5.2f} "
            f"{(a['clean_rate'] or float('nan')):6.2f} "
            f"{(a['artifact_score_mean'] or float('nan')):6.2f}"
        )


if __name__ == "__main__":
    main()
