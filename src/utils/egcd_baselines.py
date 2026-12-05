"""
External constrained-generation baselines for EGCD comparison.

Implemented now
---------------
1. Constrained Beam Search (CBS) — HF DisjunctiveConstraint / force_words_ids
   over the drug's local target names (must emit ≥1 ontology entity).
2. Beam search (unconstrained) — same beam width, no lexical constraints.
3. DFA / trie greedy — alias of EGCD-periodic with K=1 (Prefix-TCD equivalent)
   exposed under the DFA name for paper tables.

Scaffolded (documented stubs)
-----------------------------
NeuroLogic Decoding, GENRE, Grid Beam Search — require extra deps / seq2seq
architectures; hooks raise NotImplementedError with install guidance so the
paper checklist and API stay stable.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from transformers import LogitsProcessorList


def _tokenize_entity_ids(tokenizer, names: Sequence[str]) -> List[List[int]]:
    """Token-id sequences for entity names (with/without leading space)."""
    seqs: List[List[int]] = []
    seen = set()
    for name in names:
        for variant in (name, f" {name}"):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if not ids:
                continue
            key = tuple(ids)
            if key in seen:
                continue
            seen.add(key)
            seqs.append(list(ids))
    return seqs


def generate_beam(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 60,
    num_beams: int = 5,
) -> Tuple[str, int]:
    """Unconstrained beam search (control for CBS)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
    return text, prompt_len


def generate_constrained_beam(
    model,
    tokenizer,
    prompt: str,
    device: str,
    allowed_names: Sequence[str],
    max_new_tokens: int = 60,
    num_beams: int = 5,
) -> Tuple[str, int, dict]:
    """
    Constrained Beam Search: force at least one allowed entity into the output
    via HF disjunctive force_words_ids (trie over alternatives).

    This is the standard HF constrained-beam baseline (Hokamp & Liu / Post &
    Vilar style lexical constraints as implemented in Transformers).
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    force_seqs = _tokenize_entity_ids(tokenizer, allowed_names)
    meta = {
        "n_force_sequences": len(force_seqs),
        "num_beams": num_beams,
        "fallback": None,
    }
    if not force_seqs:
        text, _ = generate_beam(
            model, tokenizer, prompt, device, max_new_tokens, num_beams
        )
        meta["fallback"] = "empty_force_set→beam"
        return text, prompt_len, meta

    # Disjunctive: at least one of the entity token sequences must appear
    force_words_ids = [force_seqs]
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        num_beams=max(num_beams, 2),  # CBS requires beams ≥ 2
        do_sample=False,
        force_words_ids=force_words_ids,
        num_return_sequences=1,
        early_stopping=True,
        remove_invalid_values=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Transformers ≥4.5x is moving CBS to a custom_generate repo
    try:
        with torch.no_grad():
            out = model.generate(
                **inputs,
                custom_generate="transformers-community/constrained-beam-search",
                trust_remote_code=True,
                **gen_kwargs,
            )
        text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
        meta["backend"] = "custom_generate:constrained-beam-search"
    except Exception:
        try:
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
            text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
            meta["backend"] = "legacy_force_words_ids"
        except Exception as exc:
            text, _ = generate_beam(
                model, tokenizer, prompt, device, max_new_tokens, num_beams
            )
            meta["fallback"] = f"cbs_error→beam:{type(exc).__name__}:{exc}"
    return text, prompt_len, meta


def generate_dfa_first_entity(
    model,
    tokenizer,
    prompt: str,
    device: str,
    trie_root,
    max_new_tokens: int = 60,
) -> Tuple[str, int, List[Tuple[int, int, str]]]:
    """
    DFA/trie-constrained decoding for the first entity only (Prefix-TCD /
    single-slot EGCD).  Named explicitly as a DFA baseline in paper tables.
    """
    from src.utils.egcd_periodic_processor import EGCDPeriodicProcessor

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    processor = EGCDPeriodicProcessor(
        prompt_len=prompt_len,
        trie_root=trie_root,
        vocab_size=model.config.vocab_size,
        n_entity_slots=1,
        free_slot_length=max_new_tokens,
        max_entity_tokens=8,
        ban_completed=False,
        eos_token_id=tokenizer.eos_token_id,
        soft_penalty=None,
    )
    processor.reset()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([processor]),
        )
    text = tokenizer.decode(out[0, prompt_len:], skip_special_tokens=True)
    return text, prompt_len, processor.grounded_entities


# ── Stubs for paper roadmap / reviewer checklist ───────────────────────────

def generate_neurologic(*args, **kwargs):
    raise NotImplementedError(
        "NeuroLogic Decoding (Lu et al., 2021) is not vendored here. "
        "Recommended: compare via the authors' release "
        "(https://github.com/GXimingLu/neurologic_decoding) on the same "
        "prompts/ontology, or re-implement clause-level predicates over V."
    )


def generate_genre(*args, **kwargs):
    raise NotImplementedError(
        "GENRE (De Cao et al.) is an encoder–decoder entity linker, not a "
        "drop-in BioGPT decoder. Plan: run official GENRE on the same "
        "mentions and report entity linking precision as an upper-bound "
        "reference, not a decoding baseline."
    )


def generate_grid_beam(*args, **kwargs):
    raise NotImplementedError(
        "Grid Beam Search (Hokamp & Liu, 2017) is approximated here by HF "
        "Constrained Beam Search (generate_constrained_beam). Full GBS "
        "grids are optional if CBS numbers are reported."
    )


def generate_posthoc_filter(*args, **kwargs):
    """Thin wrapper; prefer scripts/egcd_posthoc_eval.py for batch metrics."""
    from src.utils.egcd_posthoc import generate_posthoc_grounded

    raw, grounded, meta = generate_posthoc_grounded(*args, mode="filter", **kwargs)
    return grounded, meta


BASELINE_REGISTRY = {
    "beam": generate_beam,
    "constrained_beam": generate_constrained_beam,
    "dfa_first_entity": generate_dfa_first_entity,
    "posthoc_filter": generate_posthoc_filter,
    "neurologic": generate_neurologic,
    "genre": generate_genre,
    "grid_beam": generate_grid_beam,
}
