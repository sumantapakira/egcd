"""
Task-extension metrics and prompts for EGCD beyond target listing.

- MoA: mechanism-of-action explanation prompts + Relation Mention Rate (RMR)
- DDI: drug–drug interaction prompts + Shared Target Recall (STR)
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple


RELATION_VERBS: Tuple[str, ...] = (
    "inhibit", "inhibits", "inhibiting", "inhibition",
    "block", "blocks", "blocking", "blockade",
    "activate", "activates", "activating", "activation",
    "bind", "binds", "binding",
    "downregulate", "downregulates", "downregulating", "downregulation",
    "upregulate", "upregulates", "upregulating", "upregulation",
    "modulate", "modulates", "modulating",
    "antagonize", "antagonizes", "antagonist",
    "agonize", "agonizes", "agonist",
    "suppress", "suppresses", "suppressing",
    "stimulate", "stimulates", "stimulating",
    "target", "targets", "targeting",
    "metabolize", "metabolizes", "metabolized",
    "induce", "induces", "inducing",
    "mediate", "mediates", "mediating",
    "interact", "interacts", "interaction",
    "compete", "competes", "competitive",
)

_REL_RE = re.compile(
    r"\b(" + "|".join(re.escape(v) for v in RELATION_VERBS) + r")\b",
    re.IGNORECASE,
)


def format_moa_prompt(drug: str) -> str:
    return f"Explain the mechanism of action of {drug.title()}:"


def format_list_prompt(drug: str) -> str:
    """Original listing-style prompt (control)."""
    return f"Fact: {drug.title()} targets the protein"


def format_ddi_prompt(drug_a: str, drug_b: str) -> str:
    a, b = drug_a.title(), drug_b.title()
    return (
        f"Explain why co-administration of {a} and {b} "
        f"may require dose adjustment or monitoring:"
    )


def span_has_relation(text: str) -> bool:
    return bool(_REL_RE.search(text or ""))


def inter_slot_spans_from_names(
    text: str,
    entity_names: Sequence[str],
) -> List[str]:
    """
    Approximate FREE spans between successive grounded entity mentions
    by locating entity name strings in order (case-insensitive).
    """
    if not text or len(entity_names) < 2:
        return []
    low = text.lower()
    spans: List[str] = []
    cursor = 0
    positions: List[Tuple[int, int]] = []
    for name in entity_names:
        key = (name or "").lower().strip()
        if not key:
            continue
        idx = low.find(key, cursor)
        if idx < 0:
            # try without underscores
            key2 = key.replace("_", " ")
            idx = low.find(key2, cursor)
            if idx < 0:
                continue
            key = key2
        positions.append((idx, idx + len(key)))
        cursor = idx + len(key)
    for i in range(len(positions) - 1):
        a_end = positions[i][1]
        b_start = positions[i + 1][0]
        if b_start > a_end:
            spans.append(text[a_end:b_start])
        else:
            spans.append("")
    return spans


def compute_rmr(
    text: str,
    grounded_names: Sequence[str],
) -> dict:
    """
    Relation Mention Rate:
      RMR = (# inter-slot spans with a relation verb) / (# inter-slot spans)
    """
    spans = inter_slot_spans_from_names(text, grounded_names)
    if not spans:
        return {
            "rmr": None,
            "n_spans": 0,
            "n_with_relation": 0,
            "spans_preview": [],
        }
    hits = [span_has_relation(s) for s in spans]
    n_hit = sum(1 for h in hits if h)
    return {
        "rmr": round(n_hit / len(spans), 4),
        "n_spans": len(spans),
        "n_with_relation": n_hit,
        "spans_preview": [s.strip()[:80] for s in spans[:4]],
    }


def compute_str(
    grounded_names: Sequence[str],
    neighbours_a: Set[str],
    neighbours_b: Set[str],
) -> dict:
    """
    Shared Target Recall:
      STR = |E_grounded ∩ N(a) ∩ N(b)| / |N(a) ∩ N(b)|
    """
    na = {x.lower() for x in neighbours_a}
    nb = {x.lower() for x in neighbours_b}
    shared = na & nb
    g = {x.lower() for x in grounded_names if x}
    if not shared:
        return {
            "str": None,
            "n_shared": 0,
            "n_shared_grounded": 0,
            "shared_targets": [],
            "shared_grounded": [],
        }
    hit = g & shared
    return {
        "str": round(len(hit) / len(shared), 4),
        "n_shared": len(shared),
        "n_shared_grounded": len(hit),
        "shared_targets": sorted(shared)[:20],
        "shared_grounded": sorted(hit)[:20],
    }


def select_ddi_pairs(
    drug_targets: dict,
    n_pairs: int = 50,
    min_shared: int = 1,
    max_shared: int = 50,
    seed: int = 42,
    pinned: Optional[Sequence[Tuple[str, str]]] = None,
) -> List[dict]:
    """
    Sample drug pairs with |N(d1) ∩ N(d2)| in [min_shared, max_shared].
    Returns list of {drug_a, drug_b, shared, n_shared, union_size}.
    """
    import random

    rng = random.Random(seed)
    drugs = sorted(drug_targets.keys())
    # Prefer drugs with moderate neighbourhoods
    candidates = [d for d in drugs if 3 <= len(drug_targets[d]) <= 80]
    rng.shuffle(candidates)

    pairs: List[dict] = []
    seen: Set[Tuple[str, str]] = set()

    if pinned:
        for a, b in pinned:
            a, b = a.lower(), b.lower()
            if a not in drug_targets or b not in drug_targets:
                continue
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            shared = drug_targets[a] & drug_targets[b]
            if len(shared) < min_shared:
                continue
            seen.add(key)
            pairs.append({
                "drug_a": a,
                "drug_b": b,
                "shared": sorted(shared),
                "n_shared": len(shared),
                "union_size": len(drug_targets[a] | drug_targets[b]),
                "pinned": True,
            })

    # Greedy: for each drug, find a partner with shared targets
    for a in candidates:
        if len(pairs) >= n_pairs:
            break
        na = drug_targets[a]
        # sample partners
        partners = candidates[:]
        rng.shuffle(partners)
        for b in partners[:200]:
            if a == b:
                continue
            key = tuple(sorted((a, b)))
            if key in seen:
                continue
            shared = na & drug_targets[b]
            ns = len(shared)
            if ns < min_shared or ns > max_shared:
                continue
            seen.add(key)
            pairs.append({
                "drug_a": a,
                "drug_b": b,
                "shared": sorted(shared),
                "n_shared": ns,
                "union_size": len(na | drug_targets[b]),
                "pinned": False,
            })
            break

    return pairs[:n_pairs]


# Clinically recognizable DDI-ish pairs (used when present in PrimeKG)
DEFAULT_DDI_PINNED: Tuple[Tuple[str, str], ...] = (
    ("sildenafil", "ritonavir"),
    ("warfarin", "amiodarone"),
    ("simvastatin", "clarithromycin"),
    ("metformin", "contrast"),  # may be absent
    ("imatinib", "ketoconazole"),
    ("digoxin", "amiodarone"),
    ("clopidogrel", "omeprazole"),
)
