#!/usr/bin/env python3
"""
Scale-ladder EGCD eval: larger LMs than BioGPT (347M).

Default ladder (CPU-friendly → heavy):
  gpt2-large   ~774M
  opt-1.3b     ~1.3B
  biomedlm     stanford-crfm/BioMedLM (~2.7B)
  biomistral   BioMistral-7B (optional; needs disk/GPU or patience on CPU)

Runs EGCD-local (+ unconstrained / Prefix-TCD) only — no CBS — for speed.
Use --models to select.

Usage:
  python scripts/egcd_scale_model_eval.py \
      --models gpt2-large --n-drugs 20 --cpu \
      --outdir results/scale_models

  # Optional 7B (slow on CPU; prefer CUDA):
  python scripts/egcd_scale_model_eval.py \
      --models biomistral --n-drugs 5 --outdir results/scale_models
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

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
    generate_prefix_tcd,
    generate_unconstrained,
    load_all_protein_names,
    load_drug_protein_edges,
)
from src.utils.egcd_processor import build_ontology_trie  # noqa: E402
from src.utils.egcd_artifact_mitigation import (  # noqa: E402
    generate_egcd_rerank,
    has_abstract_artifact,
)
from egcd_hf_load import load_causal_lm  # noqa: E402

SCALE_REGISTRY: Dict[str, str] = {
    "biogpt": "microsoft/biogpt",
    "gpt2": "gpt2",
    "gpt2-large": "gpt2-large",
    "opt-1.3b": "facebook/opt-1.3b",
    "biomedlm": "stanford-crfm/BioMedLM",
    "biomistral": "BioMistral/BioMistral-7B",
    "meditron": "epfl-llm/meditron-7b",
    "llama3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",
}


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def load_model(hf_id: str, device: str, load_8bit: bool):
    return load_causal_lm(hf_id, device, load_8bit)


def eval_model(
    name: str,
    hf_id: str,
    drugs: List[str],
    drug_targets,
    all_proteins,
    device: str,
    max_new_tokens: int,
    load_8bit: bool,
    with_rerank: bool,
) -> dict:
    print(f"\n{'='*60}\nMODEL {name} ← {hf_id}\n{'='*60}")
    try:
        model, tok = load_model(hf_id, device, load_8bit)
    except Exception as exc:
        print(f"SKIP {name}: load failed: {type(exc).__name__}: {exc}")
        return {"name": name, "hf_id": hf_id, "error": str(exc)}

    rows = []
    t0 = time.time()
    for i, drug in enumerate(drugs, 1):
        known = drug_targets[drug]
        prompt = format_drug_prompt(drug)
        trie, _ = build_ontology_trie(sorted(known), tok)

        unc, _ = generate_unconstrained(model, tok, prompt, device, max_new_tokens)
        tcd, _, _ = generate_prefix_tcd(
            model, tok, prompt, device, sorted(known), max_new_tokens
        )
        egcd, _, gnd = generate_egcd_periodic(
            model, tok, prompt, device, trie,
            max_new_tokens=max_new_tokens,
            n_entity_slots=4,
            free_slot_length=6,
        )
        rec = {
            "drug": drug,
            "unconstrained": {
                "egp": compute_egp(unc, known, all_proteins),
                "abs": has_abstract_artifact(unc),
                "text": unc[:160],
            },
            "prefix_tcd": {
                "egp": compute_egp(tcd, known, all_proteins),
                "abs": has_abstract_artifact(tcd),
                "text": tcd[:160],
            },
            "egcd_local": {
                "egp": compute_egp(egcd, known, all_proteins),
                "abs": has_abstract_artifact(egcd),
                "n_unique": len({n.lower() for (_, _, n) in gnd}),
                "text": egcd[:160],
            },
        }
        if with_rerank:
            def _gen(n_entity_slots, free_slot_length, **_kw):
                return generate_egcd_periodic(
                    model, tok, prompt, device, trie,
                    max_new_tokens=max_new_tokens,
                    n_entity_slots=n_entity_slots,
                    free_slot_length=free_slot_length,
                )
            text_r, _, g_r, meta = generate_egcd_rerank(_gen, cleanup=True)
            rec["egcd_rerank"] = {
                "egp": compute_egp(text_r, known, all_proteins),
                "abs": has_abstract_artifact(text_r),
                "n_unique": len({n.lower() for (_, _, n) in g_r}),
                "schedule": meta.get("chosen_schedule"),
                "text": text_r[:160],
            }
        rows.append(rec)
        if i % 5 == 0 or i == 1:
            e = rec["egcd_local"]["egp"].get("egp")
            print(f"  [{i}/{len(drugs)}] {drug[:24]:<24} EGP={e} Abs={rec['egcd_local']['abs']}")

    def agg(cond, key):
        vals = []
        for r in rows:
            block = r.get(cond) or {}
            if key == "egp":
                v = (block.get("egp") or {}).get("egp")
            elif key == "tp":
                v = (block.get("egp") or {}).get("target_precision")
            elif key == "abs":
                v = 1.0 if block.get("abs") else 0.0
            elif key == "uniq":
                v = block.get("n_unique")
            else:
                v = None
            if v is not None:
                vals.append(float(v))
        return mean(vals)

    summary = {
        "name": name,
        "hf_id": hf_id,
        "n_drugs": len(rows),
        "elapsed_sec": round(time.time() - t0, 1),
        "aggregate": {
            "unconstrained_egp": agg("unconstrained", "egp"),
            "unconstrained_abs": agg("unconstrained", "abs"),
            "prefix_tcd_egp": agg("prefix_tcd", "egp"),
            "prefix_tcd_tgt": agg("prefix_tcd", "tp"),
            "egcd_egp": agg("egcd_local", "egp"),
            "egcd_tgt": agg("egcd_local", "tp"),
            "egcd_uniq": agg("egcd_local", "uniq"),
            "egcd_abs": agg("egcd_local", "abs"),
        },
    }
    if with_rerank:
        summary["aggregate"]["egcd_rerank_egp"] = agg("egcd_rerank", "egp")
        summary["aggregate"]["egcd_rerank_tgt"] = agg("egcd_rerank", "tp")
        summary["aggregate"]["egcd_rerank_uniq"] = agg("egcd_rerank", "uniq")
        summary["aggregate"]["egcd_rerank_abs"] = agg("egcd_rerank", "abs")

    # free memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="gpt2-large",
                   help="Comma names from SCALE_REGISTRY")
    p.add_argument("--n-drugs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--load-8bit", action="store_true")
    p.add_argument("--with-rerank", action="store_true", default=True)
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--outdir", default="results/scale_models")
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    args = p.parse_args()
    with_rerank = args.with_rerank and not args.no_rerank

    outdir = args.outdir if os.path.isabs(args.outdir) else os.path.join(_REPO_ROOT, args.outdir)
    os.makedirs(outdir, exist_ok=True)

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)
    drugs = [s.drug for s in select_drugs_stratified(
        drug_targets, n_drugs=args.n_drugs, seed=args.seed
    ).drugs]

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    names = [x.strip() for x in args.models.split(",") if x.strip()]
    all_summaries = []

    for name in names:
        hf = SCALE_REGISTRY.get(name)
        if not hf:
            print(f"SKIP unknown model {name}")
            continue
        result = eval_model(
            name, hf, drugs, drug_targets, all_proteins,
            device, args.max_new_tokens, args.load_8bit, with_rerank,
        )
        if isinstance(result, dict) and "error" in result:
            all_summaries.append(result)
            continue
        summary, rows = result
        all_summaries.append(summary)
        with open(os.path.join(outdir, f"egcd_{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(outdir, f"egcd_{name}_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  Aggregate {name}: {summary['aggregate']}")

    master = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "n_drugs": args.n_drugs,
        "models": all_summaries,
    }
    with open(os.path.join(outdir, "scale_summary.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"\nWrote {outdir}/scale_summary.json")


if __name__ == "__main__":
    main()
