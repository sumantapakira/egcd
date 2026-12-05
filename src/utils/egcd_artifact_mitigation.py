"""
Artifact-aware EGCD: cleanup, scoring, and schedule adaptation / reranking.

Mitigations (compose as needed):
  1. postprocess_artifacts  — strip ABSTRACT-TRUNCATED / noisy parenthesis lists
  2. artifact_score       — higher = worse fluency
  3. generate_egcd_rerank — decode several (K, free) schedules; pick best score
  4. adaptive_K           — start short schedule; escalate K only if clean
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple


_ABSTRACT_RE = re.compile(
    r"\(?\s*ABSTRACT\s+TRUNCATED[^)]*\)?",
    re.IGNORECASE,
)
_ENUM_PAREN_RE = re.compile(r"\(\s*\d+\s*\)\.?")
_MULTI_PAREN_RE = re.compile(r"\([^)]{0,40}\)(?:\s*\([^)]{0,40}\)){1,}")


def postprocess_artifacts(text: str) -> str:
    """Deterministic cleanup that does not invent new entities."""
    if not text:
        return text
    out = _ABSTRACT_RE.sub("", text)
    out = _ENUM_PAREN_RE.sub("", out)
    # Collapse stacked short parentheticals that look like forced slot debris
    out = _MULTI_PAREN_RE.sub("", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([.,;:])", r"\1", out)
    out = re.sub(r"([.,;:]){2,}", r"\1", out)
    return out.strip(" .-")


def has_abstract_artifact(text: str) -> bool:
    t = (text or "").lower()
    return ("abstract" in t and "truncat" in t) or t.count("(") >= 2


def artifact_score(text: str) -> float:
    """
    Higher = worse. 0 ≈ clean short continuation.
    Components: ABSTRACT marker, parenthesis density, telegraphic enum debris.
    """
    if not text:
        return 5.0
    t = text.lower()
    score = 0.0
    if "abstract" in t and "truncat" in t:
        score += 3.0
    score += 0.5 * t.count("(")
    score += 0.3 * len(_ENUM_PAREN_RE.findall(text))
    # Many tiny segments separated by periods
    parts = [p.strip() for p in re.split(r"[.]", text) if p.strip()]
    short = sum(1 for p in parts if len(p) < 12)
    if len(parts) >= 3 and short >= 2:
        score += 1.0
    return score


@dataclass
class ScheduleCandidate:
    n_entity_slots: int
    free_slot_length: int
    label: str = ""

    def __post_init__(self) -> None:
        if not self.label:
            self.label = f"K{self.n_entity_slots}_free{self.free_slot_length}"


DEFAULT_SCHEDULES: Tuple[ScheduleCandidate, ...] = (
    ScheduleCandidate(2, 4),
    ScheduleCandidate(2, 6),
    ScheduleCandidate(4, 4),  # known lower Abs% than free=6 in ablations
    ScheduleCandidate(4, 6),  # paper default
    ScheduleCandidate(3, 4),
)


def pick_best_candidate(
    rows: Sequence[dict],
    prefer_unique: bool = True,
) -> dict:
    """
    rows: each has keys text, grounded (list), artifact_score, optionally egp/uniq
    Prefer: lowest artifact_score, then higher unique grounded, then longer text.
    """
    def key(r: dict):
        uniq = r.get("n_unique")
        if uniq is None:
            g = r.get("grounded") or []
            uniq = len({str(x).lower() for x in g})
        return (
            float(r.get("artifact_score", 99)),
            -float(uniq) if prefer_unique else 0.0,
            -len(r.get("text") or ""),
        )

    return min(rows, key=key)


def generate_egcd_rerank(
    generate_fn: Callable[..., Tuple[str, int, list]],
    schedules: Sequence[ScheduleCandidate] = DEFAULT_SCHEDULES,
    cleanup: bool = True,
    **gen_kwargs: Any,
) -> Tuple[str, int, list, dict]:
    """
    Call generate_fn(n_entity_slots=..., free_slot_length=..., **gen_kwargs)
    for each schedule; return best by artifact_score after optional cleanup.

    generate_fn must accept n_entity_slots and free_slot_length kwargs and
    return (text, prompt_len, grounded_entities).
    """
    cands = []
    prompt_len = 0
    for sch in schedules:
        text, prompt_len, grounded = generate_fn(
            n_entity_slots=sch.n_entity_slots,
            free_slot_length=sch.free_slot_length,
            **gen_kwargs,
        )
        cleaned = postprocess_artifacts(text) if cleanup else text
        names = [n for (_, _, n) in grounded] if grounded and isinstance(grounded[0], tuple) else list(grounded or [])
        cands.append({
            "schedule": sch.label,
            "n_entity_slots": sch.n_entity_slots,
            "free_slot_length": sch.free_slot_length,
            "text_raw": text,
            "text": cleaned,
            "grounded": grounded,
            "n_unique": len({str(n).lower() for n in names}),
            "artifact_score": artifact_score(cleaned),
            "has_artifact": has_abstract_artifact(cleaned),
        })
    best = pick_best_candidate(cands)
    meta = {
        "strategy": "rerank_schedules",
        "n_candidates": len(cands),
        "chosen_schedule": best["schedule"],
        "chosen_artifact_score": best["artifact_score"],
        "candidates": [
            {
                "schedule": c["schedule"],
                "artifact_score": c["artifact_score"],
                "n_unique": c["n_unique"],
                "has_artifact": c["has_artifact"],
            }
            for c in cands
        ],
    }
    return best["text"], prompt_len, best["grounded"], meta


def generate_egcd_adaptive(
    generate_fn: Callable[..., Tuple[str, int, list]],
    start: ScheduleCandidate = ScheduleCandidate(2, 4),
    escalate: Sequence[ScheduleCandidate] = (
        ScheduleCandidate(3, 4),
        ScheduleCandidate(4, 4),
        ScheduleCandidate(4, 6),
    ),
    max_artifact: float = 1.0,
    cleanup: bool = True,
    **gen_kwargs: Any,
) -> Tuple[str, int, list, dict]:
    """
    Generate with a short schedule first; escalate K/free only while
    artifact_score stays ≤ max_artifact and we want more unique entities.
    """
    chain = (start,) + tuple(escalate)
    history = []
    prompt_len = 0
    best = None
    for sch in chain:
        text, prompt_len, grounded = generate_fn(
            n_entity_slots=sch.n_entity_slots,
            free_slot_length=sch.free_slot_length,
            **gen_kwargs,
        )
        cleaned = postprocess_artifacts(text) if cleanup else text
        names = [n for (_, _, n) in grounded] if grounded and grounded and isinstance(grounded[0], tuple) else list(grounded or [])
        row = {
            "schedule": sch.label,
            "text": cleaned,
            "text_raw": text,
            "grounded": grounded,
            "n_unique": len({str(n).lower() for n in names}),
            "artifact_score": artifact_score(cleaned),
            "has_artifact": has_abstract_artifact(cleaned),
        }
        history.append(row)
        if best is None or row["artifact_score"] < best["artifact_score"] or (
            row["artifact_score"] == best["artifact_score"] and row["n_unique"] > best["n_unique"]
        ):
            best = row
        # Stop escalating if current is clean enough and has ≥2 entities
        if row["artifact_score"] <= max_artifact and row["n_unique"] >= 2:
            break
        # Stop if artifacts exploded
        if row["artifact_score"] >= 3.0 and best["artifact_score"] < row["artifact_score"]:
            break

    assert best is not None
    meta = {
        "strategy": "adaptive_escalate",
        "chosen_schedule": best["schedule"],
        "chosen_artifact_score": best["artifact_score"],
        "history": [
            {"schedule": h["schedule"], "artifact_score": h["artifact_score"], "n_unique": h["n_unique"]}
            for h in history
        ],
    }
    return best["text"], prompt_len, best["grounded"], meta
