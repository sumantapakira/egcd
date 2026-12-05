"""
Post-hoc entity grounding baseline: generate freely, then link/filter mentions
against an ontology (or drug-local neighbour set).

Unlike EGCD, this preserves unconstrained fluency but only corrects *detected*
mentions — missed spans stay ungrounded.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set, Tuple


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{1,}")


def _build_alias_map(names: Sequence[str]) -> dict:
    """Lowercase name → canonical name (prefer shortest original casing)."""
    m: dict = {}
    for n in names:
        key = n.lower()
        if key not in m or len(n) < len(m[key]):
            m[key] = n
    return m


def dictionary_mentions(text: str, ontology: Set[str]) -> List[str]:
    """Longest-first dictionary hits (lowercased)."""
    low = text.lower()
    hits = []
    # Sort longer first to prefer pdgfra over pdg
    for name in sorted(ontology, key=len, reverse=True):
        if not name or len(name) < 2:
            continue
        # word-ish boundary
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", re.I)
        if pat.search(low):
            hits.append(name.lower())
    return hits


def gene_like_tokens(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def posthoc_filter_text(
    text: str,
    allowed: Set[str],
    ontology: Set[str],
    mode: str = "filter",
    replacement: Optional[str] = None,
) -> Tuple[str, dict]:
    """
    mode:
      filter  — delete ontology/gene-like tokens not in allowed
      replace — replace OOV ontology hits with `replacement` (or first allowed)
    """
    allowed_l = {a.lower() for a in allowed}
    ont_l = {o.lower() for o in ontology}
    alias = _build_alias_map(list(allowed) + list(ontology))

    # Candidates: ontology dictionary hits ∪ gene-like tokens that look like proteins
    mentions = set(dictionary_mentions(text, ont_l | allowed_l))
    for tok in gene_like_tokens(text):
        if tok in ont_l or tok in allowed_l:
            mentions.add(tok)

    oov = sorted(m for m in mentions if m not in allowed_l)
    in_v = sorted(m for m in mentions if m in allowed_l)

    out = text
    n_ops = 0
    repl = replacement
    if repl is None and allowed:
        repl = sorted(allowed, key=len)[0]

    for m in sorted(oov, key=len, reverse=True):
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(m)}(?![A-Za-z0-9_])", re.I)
        if mode == "replace" and repl:
            out, n = pat.subn(repl, out)
        else:
            out, n = pat.subn("", out)
        n_ops += n

    # Collapse whitespace artifacts
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"\s+([.,;:])", r"\1", out)

    meta = {
        "mode": mode,
        "n_mentions": len(mentions),
        "n_in_allowed": len(in_v),
        "n_oov": len(oov),
        "n_edits": n_ops,
        "oov": oov[:20],
        "in_allowed": in_v[:20],
        "replacement": repl,
    }
    return out, meta


def generate_posthoc_grounded(
    model,
    tokenizer,
    prompt: str,
    device: str,
    allowed_names: Sequence[str],
    ontology_names: Sequence[str],
    max_new_tokens: int = 60,
    mode: str = "filter",
) -> Tuple[str, str, dict]:
    """Unconstrained generate then post-hoc ground. Returns (raw, grounded, meta)."""
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
    grounded, meta = posthoc_filter_text(
        raw,
        allowed=set(allowed_names),
        ontology=set(ontology_names),
        mode=mode,
    )
    meta["prompt_len"] = prompt_len
    return raw, grounded, meta
