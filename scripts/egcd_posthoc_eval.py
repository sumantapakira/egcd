#!/usr/bin/env python3
"""
Post-hoc grounding baseline vs EGCD on the same stratified drugs.

Applies dictionary filter/replace to unconstrained generations (reuses texts
from an existing JSONL when present; otherwise regenerates).

Usage:
  python scripts/egcd_posthoc_eval.py \
      --reuse results/egcd_baselines_50.jsonl \
      --n-drugs 50 --cpu --overwrite \
      --output results/egcd_posthoc_50.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set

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
    generate_unconstrained,
    load_all_protein_names,
    load_drug_protein_edges,
)
from src.utils.egcd_posthoc import posthoc_filter_text  # noqa: E402


def fluency_proxy(text: str) -> dict:
    t = (text or "").lower()
    return {
        "has_abstract_artifact": ("abstract" in t and "truncat" in t) or t.count("(") >= 2,
        "n_chars": len(text or ""),
    }


def load_reuse(path: str) -> Dict[str, dict]:
    by = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec or "unconstrained" not in rec:
                continue
            by[rec["drug"]] = rec
    return by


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
    p.add_argument("--reuse", default="results/egcd_baselines_50.jsonl")
    p.add_argument("--output", default="results/egcd_posthoc_50.jsonl")
    p.add_argument("--summary", default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    summary_path = args.summary or out_path.replace(".jsonl", "_summary.json")
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(_REPO_ROOT, summary_path)
    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)

    reuse_path = args.reuse if os.path.isabs(args.reuse) else os.path.join(_REPO_ROOT, args.reuse)
    reused = load_reuse(reuse_path) if os.path.isfile(reuse_path) else {}
    print(f"Reuse map: {len(reused)} drugs from {reuse_path}")

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    samples = select_drugs_stratified(
        drug_targets, n_drugs=args.n_drugs, seed=args.seed
    ).drugs
    drug_names = [s.drug if hasattr(s, "drug") else str(s) for s in samples]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    model = tok = None
    need_gen = [d for d in drug_names if d not in reused]
    if need_gen:
        print(f"Loading model for {len(need_gen)} missing drugs on {device} ...")
        tok = AutoTokenizer.from_pretrained(args.hf_model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
        model.eval()

    t0 = time.time()
    rows = []
    for i, drug in enumerate(drug_names, 1):
        known = drug_targets[drug]
        prompt = format_drug_prompt(drug)
        if drug in reused:
            raw = reused[drug]["unconstrained"].get("text") or ""
            egcd_block = reused[drug].get("egcd_local") or {}
        else:
            assert model is not None and tok is not None
            raw, _ = generate_unconstrained(
                model, tok, prompt, device, args.max_new_tokens
            )
            egcd_block = {}

        filt, meta_f = posthoc_filter_text(raw, known, all_proteins, mode="filter")
        repl, meta_r = posthoc_filter_text(raw, known, all_proteins, mode="replace")

        egp_raw = compute_egp(raw, known, all_proteins)
        egp_f = compute_egp(filt, known, all_proteins)
        egp_r = compute_egp(repl, known, all_proteins)
        egp_egcd = (egcd_block.get("egp") or {}) if egcd_block else {}

        rec = {
            "drug": drug,
            "n_targets": len(known),
            "prompt": prompt,
            "unconstrained": {
                "text": raw[:240],
                "egp": egp_raw,
                "fluency": fluency_proxy(raw),
            },
            "posthoc_filter": {
                "text": filt[:240],
                "egp": egp_f,
                "fluency": fluency_proxy(filt),
                "meta": meta_f,
            },
            "posthoc_replace": {
                "text": repl[:240],
                "egp": egp_r,
                "fluency": fluency_proxy(repl),
                "meta": meta_r,
            },
            "egcd_local": {
                "egp": egp_egcd,
                "n_unique_grounded": egcd_block.get("n_unique_grounded"),
                "text": (egcd_block.get("text") or "")[:240],
            },
        }
        rows.append(rec)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == 1:
            print(
                f"  [{i}/{len(drug_names)}] {drug[:28]:<28} "
                f"rawEGP={egp_raw.get('egp')} filt={egp_f.get('egp')} "
                f"egcd={egp_egcd.get('egp')}"
            )

    def collect(path_keys, metric):
        vals = []
        for r in rows:
            cur = r
            for k in path_keys:
                cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                continue
            if metric == "egp":
                v = (cur.get("egp") or {}).get("egp") if isinstance(cur, dict) else None
            elif metric == "tp":
                v = (cur.get("egp") or {}).get("target_precision") if isinstance(cur, dict) else None
            elif metric == "abs":
                v = 1.0 if (cur.get("fluency") or {}).get("has_abstract_artifact") else 0.0
            else:
                v = None
            if v is not None:
                vals.append(float(v))
        return vals

    summary = {
        "n_drugs": len(rows),
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "reuse": reuse_path,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {
            "unconstrained_egp": mean(collect(["unconstrained"], "egp")),
            "unconstrained_tgt": mean(collect(["unconstrained"], "tp")),
            "unconstrained_abs": mean(collect(["unconstrained"], "abs")),
            "posthoc_filter_egp": mean(collect(["posthoc_filter"], "egp")),
            "posthoc_filter_tgt": mean(collect(["posthoc_filter"], "tp")),
            "posthoc_filter_abs": mean(collect(["posthoc_filter"], "abs")),
            "posthoc_replace_egp": mean(collect(["posthoc_replace"], "egp")),
            "posthoc_replace_tgt": mean(collect(["posthoc_replace"], "tp")),
            "posthoc_replace_abs": mean(collect(["posthoc_replace"], "abs")),
            "egcd_local_egp": mean([
                float((r["egcd_local"].get("egp") or {}).get("egp"))
                for r in rows
                if (r["egcd_local"].get("egp") or {}).get("egp") is not None
            ]),
            "egcd_local_tgt": mean([
                float((r["egcd_local"].get("egp") or {}).get("target_precision"))
                for r in rows
                if (r["egcd_local"].get("egp") or {}).get("target_precision") is not None
            ]),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"Summary → {summary_path}")
    agg = summary["aggregate"]
    print(f"  Unc EGP={agg['unconstrained_egp']} Tgt={agg['unconstrained_tgt']} Abs={agg['unconstrained_abs']}")
    print(f"  Posthoc-filter EGP={agg['posthoc_filter_egp']} Tgt={agg['posthoc_filter_tgt']} Abs={agg['posthoc_filter_abs']}")
    print(f"  Posthoc-replace EGP={agg['posthoc_replace_egp']} Tgt={agg['posthoc_replace_tgt']}")
    print(f"  EGCD-local EGP={agg['egcd_local_egp']} Tgt={agg['egcd_local_tgt']}")


if __name__ == "__main__":
    main()
