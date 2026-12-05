#!/usr/bin/env python3
"""DrugBank-target ontology experiment (separate from full PrimeKG neighbourhoods).

PrimeKG drug–protein edges mix pharmacological targets with ADME proteins
(enzyme / carrier / transporter). This script builds a DrugBank-only target
graph from the same kg.csv:

    display_relation == "target"  AND  x_source == "DrugBank"

It (1) reports neighbourhood disagreement vs the PrimeKG 4-relation graph and
(2) rescores existing EGCD JSONL generations against DrugBank membership and
DrugBank target precision — a second ontology, same decoded text.

Decode-time DrugBank V (new generations) is:

    python scripts/egcd_batch_eval.py --ontology drugbank --stratified --n-drugs 500 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from primekg_drug_sampler import DRUG_PROTEIN_DISPLAY_RELS, load_drug_targets  # noqa: E402

CONDITIONS = (
    "unconstrained",
    "prefix_tcd",
    "dfa_first_entity",
    "egcd_local",
    "egcd_ontology",
    "beam",
    "constrained_beam",
)


def _mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 4) if xs else None


def _mentions(block: dict) -> List[str]:
    egp = block.get("egp") or {}
    out: List[str] = []
    for key in ("kg_valid_entities", "kg_invalid_entities"):
        for e in egp.get(key) or []:
            if e:
                out.append(str(e).strip().lower())
    for e in block.get("grounded_entities") or []:
        if e:
            out.append(str(e).strip().lower())
    # unique, stable
    seen = set()
    uniq = []
    for e in out:
        if e not in seen:
            seen.add(e)
            uniq.append(e)
    return uniq


def _scores(
    mentions: Iterable[str],
    v_ontology: Set[str],
    n_local: Set[str],
) -> Tuple[Optional[float], Optional[float], int, int, int]:
    ents = [m for m in mentions if m]
    if not ents:
        return None, None, 0, 0, 0
    n = len(ents)
    n_mem = sum(1 for e in ents if e in v_ontology)
    n_tgt = sum(1 for e in ents if e in n_local)
    return n_mem / n, n_tgt / n, n, n_mem, n_tgt


def graph_contrast(
    kg_path: str, min_targets: int
) -> Tuple[dict, Dict[str, Set[str]], Dict[str, Set[str]], Set[str]]:
    pk = load_drug_targets(kg_path, min_targets=min_targets)
    db = load_drug_targets(
        kg_path,
        min_targets=min_targets,
        display_rels={"target"},
        x_source="DrugBank",
    )
    v_db = set()
    for s in db.values():
        v_db |= s

    common = sorted(set(pk) & set(db))
    jaccards = []
    equal = 0
    db_subset = 0
    extra_adme = []
    for d in common:
        a, b = pk[d], db[d]
        union = a | b
        j = (len(a & b) / len(union)) if union else 1.0
        jaccards.append(j)
        if a == b:
            equal += 1
        if b <= a:
            db_subset += 1
        extra_adme.append(len(a - b))

    contrast = {
        "n_drugs_primekg_ge3": len(pk),
        "n_drugs_drugbank_target_ge3": len(db),
        "n_drugs_overlap": len(common),
        "n_proteins_drugbank_targets": len(v_db),
        "mean_jaccard_neighbourhood": _mean(jaccards),
        "frac_identical_neighbourhood": round(equal / len(common), 4) if common else None,
        "frac_drugbank_subset_of_primekg": round(db_subset / len(common), 4) if common else None,
        "mean_extra_primekg_adme_proteins": _mean([float(x) for x in extra_adme]),
    }
    return contrast, pk, db, v_db


def rescore_jsonl(
    jsonl_path: str,
    db: Dict[str, Set[str]],
    v_db: Set[str],
) -> dict:
    per_cond: Dict[str, List[dict]] = defaultdict(list)
    n_rows = 0
    n_with_db = 0
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_rows += 1
            drug = str(rec.get("drug") or "").strip().lower()
            if drug not in db:
                continue
            n_with_db += 1
            local = db[drug]
            for cond in CONDITIONS:
                block = rec.get(cond)
                if not isinstance(block, dict):
                    continue
                ments = _mentions(block)
                egp, tgt, n, n_mem, n_tgt = _scores(ments, v_db, local)
                grounded = [str(e).lower() for e in (block.get("grounded_entities") or [])]
                g_egp, g_tgt, g_n, _, _ = _scores(grounded, v_db, local) if grounded else (None, None, 0, 0, 0)
                per_cond[cond].append(
                    {
                        "drug": drug,
                        "egp_db": egp,
                        "tgt_db": tgt,
                        "n_mentions": n,
                        "slot_egp_db": g_egp,
                        "slot_tgt_db": g_tgt,
                        "n_slots": g_n,
                    }
                )

    aggregate = {}
    for cond, rows in per_cond.items():
        egps = [r["egp_db"] for r in rows if r["egp_db"] is not None]
        tgts = [r["tgt_db"] for r in rows if r["tgt_db"] is not None]
        s_egp = [r["slot_egp_db"] for r in rows if r["slot_egp_db"] is not None]
        s_tgt = [r["slot_tgt_db"] for r in rows if r["slot_tgt_db"] is not None]
        aggregate[cond] = {
            "n": len(rows),
            "egp_drugbank": _mean(egps),
            "target_precision_drugbank": _mean(tgts),
            "slot_egp_drugbank": _mean(s_egp),
            "slot_target_precision_drugbank": _mean(s_tgt),
            "mean_mentions": _mean([float(r["n_mentions"]) for r in rows]),
        }
    return {
        "source_jsonl": jsonl_path,
        "n_rows": n_rows,
        "n_drugs_with_drugbank_targets": n_with_db,
        "aggregate": aggregate,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="DrugBank-target ontology experiment")
    p.add_argument(
        "--primekg-path",
        default=os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv"),
    )
    p.add_argument(
        "--jsonl",
        default=os.path.join(_REPO_ROOT, "results", "egcd_baselines_500.jsonl"),
        help="Existing PrimeKG-decoded generations to rescore",
    )
    p.add_argument("--min-targets", type=int, default=3)
    p.add_argument(
        "--out",
        default=os.path.join(_REPO_ROOT, "results", "egcd_drugbank_500_summary.json"),
    )
    args = p.parse_args()

    contrast, _pk, db, v_db = graph_contrast(args.primekg_path, args.min_targets)
    print("=== DrugBank vs PrimeKG neighbourhoods ===")
    for k, v in contrast.items():
        print(f"  {k}: {v}")

    rescore = {"skipped": True}
    if args.jsonl and os.path.isfile(args.jsonl):
        print(f"\nRescoring {args.jsonl} ...")
        rescore = rescore_jsonl(args.jsonl, db, v_db)
        print(f"  rows={rescore['n_rows']}  with DrugBank V={rescore['n_drugs_with_drugbank_targets']}")
        for cond, agg in rescore["aggregate"].items():
            print(
                f"  {cond:20s}  EGP_DB={agg['egp_drugbank']}  "
                f"Tgt_DB={agg['target_precision_drugbank']}  "
                f"slotEGP={agg['slot_egp_drugbank']}  slotTgt={agg['slot_target_precision_drugbank']}"
            )
    else:
        print(f"JSONL not found: {args.jsonl} (graph contrast only)")

    payload = {
        "experiment": "drugbank_target_ontology",
        "definition": {
            "V": "proteins with PrimeKG display_relation=target and x_source=DrugBank",
            "note": "Rescore uses PrimeKG-decoded text; decode-time DrugBank V is --ontology drugbank",
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "graph_contrast": contrast,
        "rescore": rescore,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
