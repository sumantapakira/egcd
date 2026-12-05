#!/usr/bin/env python3
"""
Stratified drug sampling for PrimeKG TCD evaluation (Phase 1 — 500+ drug scale).

Strata (default quotas for n=500):
  low        : 3–10 protein targets     → 150 drugs
  medium     : 11–50 targets            → 200 drugs
  high       : 51+ targets              → 150 drugs
  multi_word : name contains space/comma  → 100 drugs (may overlap target strata)

Pinned clinically meaningful drugs are included first when present in PrimeKG.

Usage:
  python scripts/primekg_drug_sampler.py \\
      --primekg-path dataset/primekg/kg.csv --n-drugs 500 --seed 42 \\
      --out data/primekg_eval_drugs_500.json

  # From Python:
  from primekg_drug_sampler import load_drug_targets, select_drugs_stratified
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

DRUG_PROTEIN_DISPLAY_RELS = {"target", "enzyme", "carrier", "transporter"}

# Default stratum quotas (sum may exceed n_drugs; sampler caps per availability).
DEFAULT_QUOTAS: Dict[str, int] = {
    "low": 150,
    "medium": 200,
    "high": 150,
    "multi_word": 100,
}

# Always include when present (lowercase PrimeKG x_name).
DEFAULT_PINNED_DRUGS: Tuple[str, ...] = (
    "imatinib",
    "metformin",
    "aspirin",
    "sildenafil",
    "atorvastatin",
    "warfarin",
    "cannabidiol",
    "phenytoin",
    "lamotrigine",
    "ethanol",
    "fostamatinib",
    "artenimol",
)


@dataclass
class DrugSample:
    drug: str
    n_targets: int
    target_stratum: str  # low | medium | high
    multi_word: bool
    sampling_stratum: str  # primary stratum used for quota (multi_word if sampled via that quota)
    pinned: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SamplingReport:
    requested: int
    selected: int
    seed: int
    quotas: Dict[str, int]
    stratum_counts: Dict[str, int] = field(default_factory=dict)
    target_stratum_counts: Dict[str, int] = field(default_factory=dict)
    multi_word_count: int = 0
    pinned_included: List[str] = field(default_factory=list)
    pinned_missing: List[str] = field(default_factory=list)
    drugs: List[DrugSample] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["drugs"] = [s.to_dict() for s in self.drugs]
        return d


def load_drug_targets(
    kg_path: str,
    min_targets: int = 3,
    display_rels: Optional[Iterable[str]] = None,
    x_source: Optional[str] = None,
) -> Dict[str, Set[str]]:
    """Load drug → protein neighbour sets from PrimeKG kg.csv.

    Default uses all drug–protein display relations (target/enzyme/carrier/
    transporter).  Pass ``display_rels={"target"}`` and ``x_source="DrugBank"``
    for the DrugBank pharmacological-target ontology used as a second experiment.
    """
    df = pd.read_csv(kg_path, low_memory=False)
    rels = set(display_rels) if display_rels is not None else DRUG_PROTEIN_DISPLAY_RELS
    mask = (
        (df["x_type"] == "drug")
        & (df["y_type"] == "gene/protein")
        & (df["display_relation"].isin(rels))
    )
    if x_source:
        mask = mask & (df["x_source"].astype(str) == x_source)
    sub = df[mask]
    drug_targets: Dict[str, Set[str]] = defaultdict(set)
    for _, row in sub.iterrows():
        drug = str(row["x_name"]).strip().lower()
        protein = str(row["y_name"]).strip().lower()
        if len(drug) > 1:
            drug_targets[drug].add(protein)
    return {d: t for d, t in drug_targets.items() if len(t) >= min_targets}


def load_drug_targets_by_relation(
    kg_path: str,
    min_targets: int = 3,
    x_source: Optional[str] = None,
    also_return_ids: bool = False,
) -> Dict[str, Dict[str, Set[str]]]:
    """Load drug → {display_relation → protein set} from PrimeKG kg.csv.

    Unlike :func:`load_drug_targets` (which *unions* the four drug–protein
    display relations into one neighbourhood), this keeps every pharmacological
    role separate so a relation-conditioned candidate set

        C(drug, r) = {y : (drug, display_relation=r, y) in G}

    can be compiled into a trie.  Roles are the PrimeKG drug–protein relations
    ``target / enzyme / transporter / carrier``.

    Only drugs whose *total* neighbourhood (union over roles) has at least
    ``min_targets`` proteins are returned, so the drug set stays comparable to
    :func:`load_drug_targets`.

    Parameters
    ----------
    x_source
        Optional edge-source filter (e.g. ``"DrugBank"``) applied to ``x_source``.
    also_return_ids
        When True, additionally returns a provenance map
        ``drug → {(relation, protein) → {"y_id", "y_source", "x_source"}}``
        usable for the edge-certificate experiment.

    Returns
    -------
    dict
        ``{drug: {relation: {protein, ...}}}`` (and, if ``also_return_ids``,
        a second provenance dict).
    """
    df = pd.read_csv(kg_path, low_memory=False)
    mask = (
        (df["x_type"] == "drug")
        & (df["y_type"] == "gene/protein")
        & (df["display_relation"].isin(DRUG_PROTEIN_DISPLAY_RELS))
    )
    if x_source:
        mask = mask & (df["x_source"].astype(str) == x_source)
    sub = df[mask]

    roles: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    prov: Dict[str, Dict[Tuple[str, str], dict]] = defaultdict(dict)
    cols = ["x_name", "display_relation", "y_name"]
    if also_return_ids:
        cols += ["y_id", "y_source", "x_source"]
    for row in sub[cols].itertuples(index=False):
        drug = str(row[0]).strip().lower()
        rel = str(row[1]).strip().lower()
        protein = str(row[2]).strip().lower()
        if len(drug) <= 1:
            continue
        roles[drug][rel].add(protein)
        if also_return_ids:
            prov[drug][(rel, protein)] = {
                "y_id": str(row[3]),
                "y_source": str(row[4]),
                "x_source": str(row[5]),
            }

    result: Dict[str, Dict[str, Set[str]]] = {}
    for drug, rel_map in roles.items():
        total: Set[str] = set()
        for s in rel_map.values():
            total |= s
        if len(total) >= min_targets:
            result[drug] = {r: set(s) for r, s in rel_map.items()}

    if also_return_ids:
        prov = {d: prov[d] for d in result}
        return result, prov
    return result


def target_count_stratum(n_targets: int) -> str:
    if n_targets <= 10:
        return "low"
    if n_targets <= 50:
        return "medium"
    return "high"


def is_multi_word_name(drug: str) -> bool:
    return " " in drug or "," in drug


def _eligible(drug: str, min_name_len: int = 2) -> bool:
    return len(drug.strip()) >= min_name_len


def select_drugs_stratified(
    drug_targets: Dict[str, Set[str]],
    n_drugs: int = 500,
    seed: int = 42,
    quotas: Optional[Dict[str, int]] = None,
    pinned_drugs: Optional[Iterable[str]] = None,
    include_multi_word: bool = True,
    single_word_only: bool = False,
) -> SamplingReport:
    """
    Stratified random sample of drugs for evaluation.

    Parameters
    ----------
    single_word_only
        Legacy behaviour: exclude multi-word drug names entirely.
    include_multi_word
        When True, fill the multi_word quota stratum in addition to target-count strata.
    """
    rng = random.Random(seed)
    q = dict(quotas or DEFAULT_QUOTAS)
    pins = [p.lower() for p in (pinned_drugs if pinned_drugs is not None else DEFAULT_PINNED_DRUGS)]

    eligible = {
        d: t
        for d, t in drug_targets.items()
        if _eligible(d) and (not single_word_only or not is_multi_word_name(d))
    }

    buckets: Dict[str, List[str]] = {
        "low": [],
        "medium": [],
        "high": [],
        "multi_word": [],
    }
    for drug, targets in eligible.items():
        ts = target_count_stratum(len(targets))
        buckets[ts].append(drug)
        if include_multi_word and is_multi_word_name(drug):
            buckets["multi_word"].append(drug)

    for key in buckets:
        buckets[key].sort(key=lambda d: (-len(eligible[d]), d))

    selected: List[str] = []
    selected_set: Set[str] = set()
    samples: List[DrugSample] = []
    pinned_included: List[str] = []
    pinned_missing: List[str] = []

    def _add(drug: str, sampling_stratum: str, pinned: bool = False) -> None:
        if drug in selected_set or drug not in eligible:
            return
        targets = eligible[drug]
        samples.append(
            DrugSample(
                drug=drug,
                n_targets=len(targets),
                target_stratum=target_count_stratum(len(targets)),
                multi_word=is_multi_word_name(drug),
                sampling_stratum=sampling_stratum,
                pinned=pinned,
            )
        )
        selected.append(drug)
        selected_set.add(drug)

    # 1. Pinned drugs first (all pins for n≥100; capped for smaller runs)
    max_pinned = len(pins) if n_drugs >= 100 else min(len(pins), max(1, n_drugs // 5))
    for pin in pins[:max_pinned]:
        if pin in eligible:
            _add(pin, "pinned", pinned=True)
            pinned_included.append(pin)
    for pin in pins:
        if pin not in eligible and pin not in pinned_missing:
            pinned_missing.append(pin)

    # 2. Stratum quotas (scale quotas if n_drugs != 500)
    scale = n_drugs / max(sum(q.values()), 1) if n_drugs != 500 else 1.0
    stratum_order = ["multi_word", "low", "medium", "high"] if include_multi_word else ["low", "medium", "high"]

    for stratum in stratum_order:
        if stratum not in q:
            continue
        quota = max(0, int(round(q[stratum] * scale)))
        pool = [d for d in buckets.get(stratum, []) if d not in selected_set]
        rng.shuffle(pool)
        for drug in pool[:quota]:
            _add(drug, stratum)
            if len(selected) >= n_drugs:
                break
        if len(selected) >= n_drugs:
            break

    # 3. Fill remainder from any eligible drugs
    if len(selected) < n_drugs:
        remainder = [d for d in sorted(eligible.keys()) if d not in selected_set]
        rng.shuffle(remainder)
        for drug in remainder:
            _add(drug, "fill")
            if len(selected) >= n_drugs:
                break

    samples = samples[:n_drugs]
    selected = selected[:n_drugs]

    stratum_counts: Dict[str, int] = defaultdict(int)
    target_stratum_counts: Dict[str, int] = defaultdict(int)
    multi_word_count = 0
    for s in samples:
        stratum_counts[s.sampling_stratum] += 1
        target_stratum_counts[s.target_stratum] += 1
        if s.multi_word:
            multi_word_count += 1

    return SamplingReport(
        requested=n_drugs,
        selected=len(samples),
        seed=seed,
        quotas=q,
        stratum_counts=dict(stratum_counts),
        target_stratum_counts=dict(target_stratum_counts),
        multi_word_count=multi_word_count,
        pinned_included=pinned_included,
        pinned_missing=pinned_missing,
        drugs=samples,
    )


def select_drugs(
    drug_targets: Dict[str, Set[str]],
    n: int,
    seed: int = 42,
    stratified: bool = False,
    single_word_only: bool = False,
) -> List[str]:
    """
    Backwards-compatible drug list selector.

    stratified=False → legacy: top-N by target count among single-word drugs.
    stratified=True  → stratified sample of n drugs.
    """
    if stratified:
        report = select_drugs_stratified(
            drug_targets,
            n_drugs=n,
            seed=seed,
            single_word_only=single_word_only,
        )
        return [s.drug for s in report.drugs]

    candidates = [
        d
        for d in drug_targets
        if _eligible(d) and (not single_word_only or not is_multi_word_name(d))
    ]
    ranked = sorted(candidates, key=lambda d: (-len(drug_targets[d]), d))
    return ranked[:n]


def save_drug_list(report: SamplingReport, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2)


def load_drug_list(path: str) -> SamplingReport:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    drugs = [DrugSample(**d) for d in raw.pop("drugs", [])]
    return SamplingReport(drugs=drugs, **raw)


def main() -> None:
    repo_root = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
    default_kg = os.path.join(repo_root, "dataset", "primekg", "kg.csv")

    p = argparse.ArgumentParser(description="Stratified PrimeKG drug sampler for TCD eval")
    p.add_argument("--primekg-path", default=default_kg)
    p.add_argument("--n-drugs", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-targets", type=int, default=3)
    p.add_argument(
        "--ontology",
        choices=("primekg", "drugbank"),
        default="primekg",
        help="drugbank = pharmacological targets only (display_relation=target, x_source=DrugBank)",
    )
    p.add_argument(
        "--out",
        default="data/primekg_eval_drugs.json",
        help="Write JSON drug list + sampling metadata",
    )
    p.add_argument(
        "--single-word-only",
        action="store_true",
        help="Legacy mode: exclude multi-word drug names",
    )
    p.add_argument(
        "--no-multi-word-stratum",
        action="store_true",
        help="Do not allocate a separate multi_word quota stratum",
    )
    args = p.parse_args()

    if not os.path.isfile(args.primekg_path):
        print(f"ERROR: kg.csv not found at {args.primekg_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading drug targets from {args.primekg_path} ...")
    db_kwargs = {}
    if args.ontology == "drugbank":
        db_kwargs = dict(display_rels={"target"}, x_source="DrugBank")
        print("Ontology: DrugBank pharmacological targets only")
    drug_targets = load_drug_targets(
        args.primekg_path, min_targets=args.min_targets, **db_kwargs
    )
    print(f"  Eligible drugs (≥{args.min_targets} targets): {len(drug_targets):,}")

    report = select_drugs_stratified(
        drug_targets,
        n_drugs=args.n_drugs,
        seed=args.seed,
        single_word_only=args.single_word_only,
        include_multi_word=not args.no_multi_word_stratum,
    )

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(repo_root, out_path)
    save_drug_list(report, out_path)

    print(f"\nSelected {report.selected}/{report.requested} drugs (seed={report.seed})")
    print(f"  Sampling strata : {report.stratum_counts}")
    print(f"  Target strata   : {report.target_stratum_counts}")
    print(f"  Multi-word names: {report.multi_word_count}")
    print(f"  Pinned included : {report.pinned_included}")
    if report.pinned_missing:
        print(f"  Pinned missing  : {report.pinned_missing}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
