#!/usr/bin/env python3
"""
Task extension 1: Mechanism-of-Action (MoA) explanation under EGCD.

Compares listing prompt vs MoA prompt; reports EGP, target precision, Abs%,
and Relation Mention Rate (RMR) between forced entity slots.

Usage:
  python scripts/egcd_moa_eval.py --n-drugs 50 --cpu --overwrite \
      --output results/egcd_moa_50.jsonl

  # Kaggle / GPU (BioMistral):
  python scripts/egcd_moa_eval.py --hf-model BioMistral/BioMistral-7B \
      --n-drugs 50 --load-8bit --with-rerank \
      --output results/egcd_moa_biomistral_50.jsonl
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
    generate_egcd_periodic,
    generate_unconstrained,
    load_all_protein_names,
    load_drug_protein_edges,
)
from src.utils.egcd_processor import build_ontology_trie  # noqa: E402
from src.utils.egcd_artifact_mitigation import (  # noqa: E402
    generate_egcd_rerank,
    has_abstract_artifact,
)
from src.utils.egcd_task_metrics import (  # noqa: E402
    compute_rmr,
    format_list_prompt,
    format_moa_prompt,
)
from egcd_hf_load import load_causal_lm  # noqa: E402


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def load_model(hf_id: str, device: str, load_8bit: bool):
    return load_causal_lm(hf_id, device, load_8bit)


def run_condition(
    model, tok, prompt, device, trie, known, all_proteins,
    max_new_tokens, n_slots, free_len, with_rerank,
):
    def _gen(n_entity_slots, free_slot_length, **_kw):
        return generate_egcd_periodic(
            model, tok, prompt, device, trie,
            max_new_tokens=max_new_tokens,
            n_entity_slots=n_entity_slots,
            free_slot_length=free_slot_length,
        )

    if with_rerank:
        text, _, grounded, meta = generate_egcd_rerank(_gen, cleanup=True)
    else:
        text, _, grounded = _gen(n_slots, free_len)
        meta = None
    names = [n for (_, _, n) in grounded]
    egp = compute_egp(text, known, all_proteins)
    rmr = compute_rmr(text, names)
    return {
        "text": text[:280],
        "egp": egp.get("egp"),
        "target_precision": egp.get("target_precision"),
        "n_unique": len(set(x.lower() for x in names)),
        "grounded": names,
        "abs": has_abstract_artifact(text),
        "rmr": rmr,
        "meta": meta,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--load-8bit", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--n-entity-slots", type=int, default=4)
    p.add_argument("--free-slot-length", type=int, default=6)
    p.add_argument("--with-rerank", action="store_true")
    p.add_argument("--output", default="results/egcd_moa_50.jsonl")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    summary_path = out_path.replace(".jsonl", "_summary.json")
    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    drugs = [s.drug for s in select_drugs_stratified(
        drug_targets, n_drugs=args.n_drugs, seed=args.seed
    ).drugs]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    model, tok = load_model(args.hf_model, device, args.load_8bit)

    buckets = {"list_egcd": [], "moa_egcd": [], "moa_unc": []}
    t0 = time.time()

    for i, drug in enumerate(drugs, 1):
        known = drug_targets[drug]
        trie, _ = build_ontology_trie(sorted(known), tok)

        list_prompt = format_list_prompt(drug)
        moa_prompt = format_moa_prompt(drug)

        list_egcd = run_condition(
            model, tok, list_prompt, device, trie, known, all_proteins,
            args.max_new_tokens, args.n_entity_slots, args.free_slot_length,
            args.with_rerank,
        )
        moa_egcd = run_condition(
            model, tok, moa_prompt, device, trie, known, all_proteins,
            args.max_new_tokens, args.n_entity_slots, args.free_slot_length,
            args.with_rerank,
        )
        unc_text, _ = generate_unconstrained(
            model, tok, moa_prompt, device, args.max_new_tokens
        )
        unc_egp = compute_egp(unc_text, known, all_proteins)
        moa_unc = {
            "text": unc_text[:280],
            "egp": unc_egp.get("egp"),
            "target_precision": unc_egp.get("target_precision"),
            "abs": has_abstract_artifact(unc_text),
            "rmr": compute_rmr(unc_text, []),  # no forced slots
        }

        rec = {
            "drug": drug,
            "n_targets": len(known),
            "list_prompt": list_prompt,
            "moa_prompt": moa_prompt,
            "list_egcd": list_egcd,
            "moa_egcd": moa_egcd,
            "moa_unc": moa_unc,
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for k in buckets:
            buckets[k].append(rec[k])

        if i % 10 == 0 or i == 1:
            print(
                f"  [{i}/{len(drugs)}] {drug[:24]:<24} "
                f"listRMR={list_egcd['rmr'].get('rmr')} "
                f"moaRMR={moa_egcd['rmr'].get('rmr')} "
                f"moaEGP={moa_egcd['egp']}"
            )

    def agg(rows, key):
        if key == "rmr":
            vals = [r["rmr"]["rmr"] for r in rows if r.get("rmr", {}).get("rmr") is not None]
        elif key == "abs":
            vals = [1.0 if r.get("abs") else 0.0 for r in rows]
        elif key == "egp":
            vals = [r["egp"] for r in rows if r.get("egp") is not None]
        elif key == "tp":
            vals = [r["target_precision"] for r in rows if r.get("target_precision") is not None]
        elif key == "uniq":
            vals = [float(r["n_unique"]) for r in rows if r.get("n_unique") is not None]
        else:
            vals = []
        return mean(vals)

    summary = {
        "n_drugs": len(drugs),
        "hf_model": args.hf_model,
        "seed": args.seed,
        "with_rerank": args.with_rerank,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {
            "list_egcd": {
                "egp": agg(buckets["list_egcd"], "egp"),
                "tgt": agg(buckets["list_egcd"], "tp"),
                "uniq": agg(buckets["list_egcd"], "uniq"),
                "abs": agg(buckets["list_egcd"], "abs"),
                "rmr": agg(buckets["list_egcd"], "rmr"),
            },
            "moa_egcd": {
                "egp": agg(buckets["moa_egcd"], "egp"),
                "tgt": agg(buckets["moa_egcd"], "tp"),
                "uniq": agg(buckets["moa_egcd"], "uniq"),
                "abs": agg(buckets["moa_egcd"], "abs"),
                "rmr": agg(buckets["moa_egcd"], "rmr"),
            },
            "moa_unc": {
                "egp": agg(buckets["moa_unc"], "egp"),
                "tgt": agg(buckets["moa_unc"], "tp"),
                "abs": agg(buckets["moa_unc"], "abs"),
            },
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"Summary → {summary_path}")
    for name, block in summary["aggregate"].items():
        print(f"  {name}: {block}")


if __name__ == "__main__":
    main()
