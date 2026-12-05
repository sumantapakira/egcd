#!/usr/bin/env python3
"""
Task extension 2: Drug–Drug Interaction (DDI) explanation under EGCD.

Builds union tries V = N(d1) ∪ N(d2) for drug pairs with shared targets.
Reports EGP (vs union), Shared Target Recall (STR), Abs%, RMR.

Usage:
  python scripts/egcd_ddi_eval.py --n-pairs 50 --cpu --overwrite \
      --output results/egcd_ddi_50.jsonl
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

from primekg_drug_sampler import load_drug_targets  # noqa: E402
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
    DEFAULT_DDI_PINNED,
    compute_rmr,
    compute_str,
    format_ddi_prompt,
    select_ddi_pairs,
)
from egcd_hf_load import load_causal_lm  # noqa: E402


def mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def load_model(hf_id: str, device: str, load_8bit: bool):
    return load_causal_lm(hf_id, device, load_8bit)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--primekg-path",
                   default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"))
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-pairs", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--load-8bit", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--n-entity-slots", type=int, default=4)
    p.add_argument("--free-slot-length", type=int, default=6)
    p.add_argument("--with-rerank", action="store_true")
    p.add_argument(
        "--trie-mode",
        choices=("union", "intersection"),
        default="union",
        help="union = V=N(d1)∪N(d2) (paper default); "
             "intersection = V=N(d1)∩N(d2) (relation-conditioned shared-target set). "
             "Intersection sets are small, so K is adaptively capped at |V|.",
    )
    p.add_argument("--min-shared", type=int, default=1)
    p.add_argument("--output", default="results/egcd_ddi_50.jsonl")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)
    summary_path = out_path.replace(".jsonl", "_summary.json")
    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)

    edges = load_drug_protein_edges(args.primekg_path)
    drug_targets = load_drug_targets(args.primekg_path, min_targets=3)
    all_proteins = load_all_protein_names(edges)

    pairs = select_ddi_pairs(
        drug_targets,
        n_pairs=args.n_pairs,
        min_shared=args.min_shared,
        seed=args.seed,
        pinned=DEFAULT_DDI_PINNED,
    )
    print(f"Selected {len(pairs)} DDI pairs "
          f"(pinned={sum(1 for x in pairs if x.get('pinned'))})")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    model, tok = load_model(args.hf_model, device, args.load_8bit)

    rows = []
    t0 = time.time()
    for i, pair in enumerate(pairs, 1):
        a, b = pair["drug_a"], pair["drug_b"]
        na, nb = drug_targets[a], drug_targets[b]
        if args.trie_mode == "intersection":
            vocab = sorted(na & nb)
        else:
            vocab = sorted(na | nb)
        if not vocab:
            # intersection can be empty for min_shared=0 pairs; skip
            continue
        trie, _ = build_ontology_trie(vocab, tok)
        # Adaptive K: cannot force more unique slots than |V|.  Intersection
        # (shared-target) sets are small (mean ≈ 2), so K=4 would abort/repeat.
        k_slots = max(1, min(args.n_entity_slots, len(vocab)))
        prompt = format_ddi_prompt(a, b)

        def _gen(n_entity_slots, free_slot_length, _vocab=vocab, _trie=trie, _prompt=prompt, **_kw):
            return generate_egcd_periodic(
                model, tok, _prompt, device, _trie,
                max_new_tokens=args.max_new_tokens,
                n_entity_slots=max(1, min(n_entity_slots, len(_vocab))),
                free_slot_length=free_slot_length,
            )

        if args.with_rerank:
            text, _, grounded, meta = generate_egcd_rerank(_gen, cleanup=True)
        else:
            text, _, grounded = _gen(k_slots, args.free_slot_length)
            meta = None

        names = [n for (_, _, n) in grounded]
        # EGP / target prec vs the trie vocabulary (union or intersection)
        egp = compute_egp(text, set(vocab), all_proteins)
        # Also precision w.r.t. shared targets only (clinical focus)
        str_m = compute_str(names, na, nb)
        rmr = compute_rmr(text, names)

        unc, _ = generate_unconstrained(model, tok, prompt, device, args.max_new_tokens)
        unc_egp = compute_egp(unc, set(vocab), all_proteins)
        # Unconstrained STR proxy: shared target strings appearing in free text
        unc_shared_hit = [s for s in pair["shared"] if s.lower() in unc.lower()]
        unc_str_val = (
            len(unc_shared_hit) / pair["n_shared"] if pair["n_shared"] else None
        )

        rec = {
            "drug_a": a,
            "drug_b": b,
            "n_shared": pair["n_shared"],
            "union_size": pair["union_size"],
            "trie_mode": args.trie_mode,
            "trie_size": len(vocab),
            "k_slots": k_slots,
            "shared": pair["shared"][:15],
            "pinned": pair.get("pinned", False),
            "prompt": prompt,
            "egcd": {
                "text": text[:280],
                "egp": egp.get("egp"),
                "target_precision": egp.get("target_precision"),
                "n_unique": len(set(x.lower() for x in names)),
                "grounded": names,
                "abs": has_abstract_artifact(text),
                "str": str_m,
                "rmr": rmr,
                "meta": meta,
            },
            "unconstrained": {
                "text": unc[:280],
                "egp": unc_egp.get("egp"),
                "target_precision": unc_egp.get("target_precision"),
                "abs": has_abstract_artifact(unc),
                "str_proxy": round(unc_str_val, 4) if unc_str_val is not None else None,
                "shared_mentioned": unc_shared_hit[:10],
            },
        }
        rows.append(rec)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if i % 10 == 0 or i == 1:
            print(
                f"  [{i}/{len(pairs)}] {a[:16]}+{b[:16]:<16} "
                f"shared={pair['n_shared']} "
                f"STR={str_m.get('str')} EGP={egp.get('egp')}"
            )

    egcd_rows = [r["egcd"] for r in rows]
    unc_rows = [r["unconstrained"] for r in rows]
    summary = {
        "n_pairs": len(rows),
        "hf_model": args.hf_model,
        "seed": args.seed,
        "trie_mode": args.trie_mode,
        "with_rerank": args.with_rerank,
        "elapsed_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {
            "egcd_egp": mean([r["egp"] for r in egcd_rows if r.get("egp") is not None]),
            "egcd_tgt": mean([r["target_precision"] for r in egcd_rows if r.get("target_precision") is not None]),
            "egcd_uniq": mean([float(r["n_unique"]) for r in egcd_rows]),
            "egcd_abs": mean([1.0 if r.get("abs") else 0.0 for r in egcd_rows]),
            "egcd_str": mean([r["str"]["str"] for r in egcd_rows if r.get("str", {}).get("str") is not None]),
            "egcd_rmr": mean([r["rmr"]["rmr"] for r in egcd_rows if r.get("rmr", {}).get("rmr") is not None]),
            "unc_egp": mean([r["egp"] for r in unc_rows if r.get("egp") is not None]),
            "unc_str_proxy": mean([r["str_proxy"] for r in unc_rows if r.get("str_proxy") is not None]),
            "mean_n_shared": mean([float(r["n_shared"]) for r in rows]),
            "mean_union_size": mean([float(r["union_size"]) for r in rows]),
            "mean_trie_size": mean([float(r["trie_size"]) for r in rows]),
            "mean_k_slots": mean([float(r["k_slots"]) for r in rows]),
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"Summary → {summary_path}")
    print(summary["aggregate"])


if __name__ == "__main__":
    main()
