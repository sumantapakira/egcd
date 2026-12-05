#!/usr/bin/env python3
"""
EGCD Batch Evaluation — Entity-Grounded Constrained Decoding at scale.

Evaluates EGCD against unconstrained / prefix-TCD baselines on stratified
PrimeKG drugs. Computes three key metrics:

  • EGP (Entity Grounding Precision) — fraction of emitted entities that are KG-valid
  • RSR (Relation Support Rate) — fraction of emitted triples KG-supported
  • CCS (Counterfactual Consistency Score) — entity/relation change under CED

Outputs JSONL (one record per drug) plus summary JSON with aggregates.

Usage:
  # Pilot (50 drugs, fast):
  python scripts/egcd_batch_eval.py \
      --primekg-path dataset/primekg/kg.csv \
      --n-drugs 50 --seed 42 \
      --output results/egcd_pilot_50.jsonl

  # Periodic EGCD (default mode) — clean n=50 pilot:
  python scripts/egcd_batch_eval.py \
      --primekg-path dataset/primekg/kg.csv \
      --n-drugs 50 --stratified --seed 42 --cpu \
      --egcd-mode periodic --n-entity-slots 4 --free-slot-length 6 \
      --overwrite --output results/egcd_periodic_50.jsonl

  # Full run (1000 drugs):
  python scripts/egcd_batch_eval.py \
      --primekg-path dataset/primekg/kg.csv \
      --n-drugs 1000 --stratified --seed 42 \
      --egcd-mode periodic --overwrite \
      --output results/egcd_batch_1000_periodic.jsonl

  # Resume interrupted run:
  python scripts/egcd_batch_eval.py \
      --primekg-path dataset/primekg/kg.csv \
      --drug-list data/primekg_eval_drugs_1000.json \
      --output results/egcd_batch_1000.jsonl --resume

  # Compare all conditions (unconstrained, prefix-TCD, EGCD):
  python scripts/egcd_batch_eval.py \
      --primekg-path dataset/primekg/kg.csv \
      --n-drugs 50 --seed 42 --all-conditions \
      --output results/egcd_comparison_50.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from primekg_drug_sampler import (  # noqa: E402
    DrugSample,
    SamplingReport,
    load_drug_list,
    load_drug_targets,
    save_drug_list,
    select_drugs_stratified,
)
from src.utils.logits_processors import (  # noqa: E402
    PrefixTCDProcessor,
    build_prefix_trie,
)
from src.utils.egcd_processor import (  # noqa: E402
    EGCDProcessor,
    build_ontology_trie,
)
from src.utils.egcd_periodic_processor import (  # noqa: E402
    EGCDPeriodicProcessor,
)
from src.utils.egcd_baselines import (  # noqa: E402
    generate_beam,
    generate_constrained_beam,
    generate_dfa_first_entity,
)
from src.utils.entity_boundary_detector import (  # noqa: E402
    build_connector_token_set,
)
from src.utils.bio_ner import (  # noqa: E402
    extract_gene_mentions,
    fuzzy_match_to_kg,
)
import re  # noqa: E402
from src.utils.relation_extractor import (  # noqa: E402
    RelationExtractor,
    RelationResult,
)

DRUG_PROTEIN_DISPLAY_RELS = {"target", "enzyme", "carrier", "transporter"}


# ─────────────────────────────────────────────────────────────
# Data loading (shared with primekg_batch_eval)
# ─────────────────────────────────────────────────────────────

def load_drug_protein_edges(
    kg_path: str,
    display_rels=None,
    x_source: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(kg_path, low_memory=False)
    rels = set(display_rels) if display_rels is not None else DRUG_PROTEIN_DISPLAY_RELS
    mask = (
        (df["x_type"] == "drug")
        & (df["y_type"] == "gene/protein")
        & (df["display_relation"].isin(rels))
    )
    if x_source:
        mask = mask & (df["x_source"].astype(str) == x_source)
    return df[mask].copy()


def load_all_protein_names(edges_df: pd.DataFrame) -> Set[str]:
    """All unique protein names in the KG (lowercased)."""
    return set(edges_df["y_name"].astype(str).str.strip().str.lower().unique())


def load_kg_edges_for_relation_extractor(
    edges_df: pd.DataFrame,
) -> List[Tuple[str, str, str]]:
    """Convert edge DataFrame to (source, relation, target) triples."""
    triples = []
    for _, row in edges_df.iterrows():
        src = str(row["x_name"]).strip().lower()
        rel = str(row["display_relation"]).strip().lower()
        tgt = str(row["y_name"]).strip().lower()
        triples.append((src, rel, tgt))
    return triples


def format_drug_prompt(drug: str) -> str:
    return f"Fact: {drug.title()} targets the protein"


# ─────────────────────────────────────────────────────────────
# Generation under different conditions
# ─────────────────────────────────────────────────────────────

def generate_unconstrained(
    model, tokenizer, prompt: str, device: str, max_new_tokens: int = 50,
) -> Tuple[str, int]:
    """Generate freely (no constraint). Returns (generated_text, prompt_len)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = out[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text, prompt_len


def generate_prefix_tcd(
    model, tokenizer, prompt: str, device: str,
    allowed_names: List[str], max_new_tokens: int = 50,
) -> Tuple[str, int, Optional[str]]:
    """Generate with prefix-TCD (first entity constrained). Returns (text, prompt_len, forced_name)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    processor = PrefixTCDProcessor(
        prompt_len=prompt_len,
        allowed_names=allowed_names,
        tokenizer=tokenizer,
        vocab_size=model.config.vocab_size,
        top1_only=False,
    )
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([processor]),
        )
    forced_name = processor.forced_name_at(out)
    generated_ids = out[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text, prompt_len, forced_name


def generate_egcd(
    model, tokenizer, prompt: str, device: str,
    trie_root, entity_start_tokens, connector_tokens: Set[int],
    max_new_tokens: int = 50, top_k_trigger: int = 10,
) -> Tuple[str, int, List[Tuple[int, int, str]]]:
    """Generate with trigger-based EGCD. Returns (text, prompt_len, grounded_entities)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    processor = EGCDProcessor(
        prompt_len=prompt_len,
        trie_root=trie_root,
        entity_start_tokens=entity_start_tokens,
        tokenizer=tokenizer,
        vocab_size=model.config.vocab_size,
        top_k_trigger=top_k_trigger,
        connector_tokens=connector_tokens,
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
    generated_ids = out[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    grounded = processor.grounded_entities
    return text, prompt_len, grounded


def generate_egcd_periodic(
    model, tokenizer, prompt: str, device: str,
    trie_root,
    max_new_tokens: int = 50,
    n_entity_slots: int = 4,
    free_slot_length: int = 8,
    max_entity_tokens: int = 8,
    ban_completed: bool = True,
    soft_penalty: Optional[float] = None,
    secondary_trie_root=None,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> Tuple[str, int, List[Tuple[int, int, str]]]:
    """Generate with forced-periodic EGCD. Returns (text, prompt_len, grounded_entities)."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    processor = EGCDPeriodicProcessor(
        prompt_len=prompt_len,
        trie_root=trie_root,
        vocab_size=model.config.vocab_size,
        n_entity_slots=n_entity_slots,
        free_slot_length=free_slot_length,
        max_entity_tokens=max_entity_tokens,
        ban_completed=ban_completed,
        eos_token_id=tokenizer.eos_token_id,
        soft_penalty=soft_penalty,
        secondary_trie_root=secondary_trie_root,
    )
    processor.reset()

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        logits_processor=LogitsProcessorList([processor]),
    )
    if do_sample:
        gen_kwargs.update(
            do_sample=True,
            temperature=max(float(temperature), 1e-5),
            top_p=float(top_p),
        )
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    generated_ids = out[0, prompt_len:]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    grounded = processor.grounded_entities
    return text, prompt_len, grounded


def _run_egcd(
    model, tokenizer, prompt: str, device: str,
    trie_root, entity_start_tokens, connector_tokens: Set[int],
    egcd_mode: str,
    max_new_tokens: int,
    top_k_trigger: int,
    n_entity_slots: int,
    free_slot_length: int,
    max_entity_tokens: int,
) -> Tuple[str, int, List[Tuple[int, int, str]]]:
    """Dispatch to trigger or periodic EGCD."""
    if egcd_mode == "periodic":
        return generate_egcd_periodic(
            model, tokenizer, prompt, device, trie_root,
            max_new_tokens=max_new_tokens,
            n_entity_slots=n_entity_slots,
            free_slot_length=free_slot_length,
            max_entity_tokens=max_entity_tokens,
            ban_completed=True,
        )
    return generate_egcd(
        model, tokenizer, prompt, device,
        trie_root, entity_start_tokens, connector_tokens,
        max_new_tokens=max_new_tokens,
        top_k_trigger=top_k_trigger,
    )


def compute_detector_recall(
    text: str,
    grounded: List[Tuple[int, int, str]],
    all_proteins: Set[str],
) -> dict:
    """
    R_D = |unique constrained ∩ unique detected| / |unique detected|.

    Always in [0, 1]. Multiplicity in grounded spans is ignored.
    """
    detected = set(_dictionary_scan_mentions(text, all_proteins))
    detected.update(_regex_gene_mentions(text))
    constrained = {name.lower() for (_, _, name) in grounded if name}
    if not detected:
        return {
            "n_entities_in_text": 0,
            "n_constrained_unique": len(constrained),
            "n_constrained_covered": 0,
            "r_d": None,
        }
    covered = constrained & detected
    r_d = len(covered) / len(detected)
    return {
        "n_entities_in_text": len(detected),
        "n_constrained_unique": len(constrained),
        "n_constrained_covered": len(covered),
        "r_d": round(min(r_d, 1.0), 4),
    }


def compute_theorem1_bound(
    grounded: List[Tuple[int, int, str]],
    text: str,
    all_proteins: Set[str],
    egp_value: Optional[float],
) -> dict:
    """
    Theorem 1 empirical quantities.

    K = |S| unique entities completed in ENTITY slots
    M = |F| unique detected mentions that were NOT slot-constrained
    bound = K / (K + M)   (worst-case lower bound; all of F invalid)
    egp_aligned = (K + |{f∈F : f∈V}|) / (K + M)   (Theorem 1(c))

    egp_aligned ≥ bound holds by construction.
    egp (NER pipeline) is reported separately and may differ slightly.
    """
    detected = set(_dictionary_scan_mentions(text, all_proteins))
    detected.update(m.lower() for m in _regex_gene_mentions(text))
    constrained = {name.lower() for (_, _, name) in grounded if name}

    K = len(constrained)
    free_only = detected - constrained
    M = len(free_only)
    valid_free = {f for f in free_only if f in all_proteins}
    denom = K + M
    bound = (K / denom) if denom > 0 else None
    egp_aligned = ((K + len(valid_free)) / denom) if denom > 0 else None

    egp_aligned_ge_bound = None
    if bound is not None and egp_aligned is not None:
        egp_aligned_ge_bound = egp_aligned + 1e-9 >= bound

    ner_egp_ge_bound = None
    if bound is not None and egp_value is not None:
        ner_egp_ge_bound = egp_value + 1e-9 >= bound

    return {
        "K": K,
        "M": M,
        "n_valid_free": len(valid_free),
        "bound": round(bound, 4) if bound is not None else None,
        "egp_aligned": round(egp_aligned, 4) if egp_aligned is not None else None,
        "egp_aligned_ge_bound": egp_aligned_ge_bound,
        "egp": egp_value,
        "egp_ge_bound": ner_egp_ge_bound,  # NER EGP vs bound (may disagree)
        "free_only_entities": sorted(free_only),
    }


# ─────────────────────────────────────────────────────────────
# Entity Grounding Precision (EGP)
# ─────────────────────────────────────────────────────────────

# Regex fallback: catches gene-like tokens when spaCy NER is unavailable.
_GENE_REGEX = re.compile(
    r"\b([A-Z][A-Z0-9]{2,}[A-Za-z0-9]*"   # AMPK, PDGFRA, CYP3A4
    r"|[A-Za-z]+-[A-Z0-9]+[A-Za-z0-9]*"    # c-KIT, p-AKT
    r"|[a-z]{2,}[0-9]+[a-z]*"              # cxcl12, kcnj11
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"       # ApoE, BclXL
    r"|[A-Z][a-z]{1,2}[0-9]*"              # Akt, Src, Raf, Bcl2
    r")\b"
)

_GENE_REGEX_EXCLUDE = {
    "the", "and", "for", "was", "are", "has", "its", "via", "with",
    "not", "but", "that", "this", "from", "also", "been", "were",
    "gist", "cml", "aml", "rna", "dna", "atp", "gtp", "fact",
}


def _regex_gene_mentions(text: str) -> List[str]:
    """Fallback regex-based gene/protein mention extraction."""
    matches = _GENE_REGEX.findall(text)
    filtered = []
    for m in matches:
        low = m.lower()
        if low in _GENE_REGEX_EXCLUDE:
            continue
        if len(low) < 3:
            continue
        filtered.append(low)
    return filtered


def _dictionary_scan_mentions(text: str, protein_set: Set[str]) -> List[str]:
    """
    Direct dictionary lookup: tokenize text and check each token/bigram
    against the known protein set. Strongest recall for KG entities.
    """
    words = re.findall(r"[A-Za-z0-9][\w/-]*", text)
    found = []
    for w in words:
        low = w.lower().strip()
        if low in protein_set and len(low) >= 3:
            found.append(low)
    # Also check bigrams (for multi-word entities like "zinc acetate")
    for i in range(len(words) - 1):
        bigram = f"{words[i]} {words[i+1]}".lower()
        if bigram in protein_set:
            found.append(bigram)
    return found


def compute_egp(
    generated_text: str,
    drug_targets: Set[str],
    all_proteins: Set[str],
    fuzzy_threshold: float = 80.0,
) -> dict:
    """
    Compute Entity Grounding Precision for a generated text.

    Uses spaCy NER when available; falls back to regex-based detection.
    When no entities are detected at all, EGP = None (not 1.0) to avoid
    inflating results with trivial cases.

    Returns dict with:
        mentions: list of detected mentions
        resolved: list of (mention, resolved_symbol) pairs
        kg_valid: list of resolved symbols that are in PrimeKG
        kg_invalid: list of resolved symbols NOT in PrimeKG (hallucinated)
        correct_targets: list of resolved symbols that are targets of query drug
        egp: precision (kg_valid / total resolved), or None if no entities found
        target_precision: correct_targets / total resolved
    """
    # Layer 1: spaCy NER
    mentions = extract_gene_mentions(generated_text)
    detection_method = "ner"

    # Layer 2: regex fallback
    if not mentions:
        mentions = _regex_gene_mentions(generated_text)
        detection_method = "regex"

    # Layer 3: direct dictionary scan against KG (highest recall)
    dict_mentions = _dictionary_scan_mentions(generated_text, all_proteins)
    if dict_mentions:
        combined = set(mentions) | set(dict_mentions)
        mentions = sorted(combined)
        if detection_method != "ner":
            detection_method = "regex+dict"

    resolved = []
    kg_valid = []
    kg_invalid = []
    correct_targets = []

    protein_list = sorted(all_proteins)
    for mention in mentions:
        # Direct check first (exact match to KG)
        if mention.lower() in all_proteins:
            symbol = mention.lower()
            resolved.append((mention, symbol))
            kg_valid.append(symbol)
            if symbol in drug_targets:
                correct_targets.append(symbol)
            continue

        # Fuzzy match
        symbol = fuzzy_match_to_kg(mention, protein_list, threshold=int(fuzzy_threshold))
        if symbol is None:
            kg_invalid.append(mention)
            resolved.append((mention, None))
            continue
        resolved.append((mention, symbol))
        if symbol in all_proteins:
            kg_valid.append(symbol)
            if symbol in drug_targets:
                correct_targets.append(symbol)
        else:
            kg_invalid.append(mention)

    n_resolved = len(resolved)
    # EGP: valid / (valid + invalid). None if nothing detected.
    n_total_checked = len(kg_valid) + len(kg_invalid)
    if n_total_checked == 0:
        egp = None
    else:
        egp = round(len(kg_valid) / n_total_checked, 4)

    target_prec = (
        round(len(correct_targets) / n_total_checked, 4)
        if n_total_checked > 0 else 0.0
    )

    return {
        "n_mentions": len(mentions),
        "n_resolved": n_resolved,
        "n_kg_valid": len(kg_valid),
        "n_kg_invalid": len(kg_invalid),
        "n_correct_targets": len(correct_targets),
        "egp": egp,
        "target_precision": target_prec,
        "kg_valid_entities": list(set(kg_valid)),
        "kg_invalid_entities": list(set(kg_invalid)),
        "detection_method": detection_method,
    }


def _clean_rsr(rsr_result: RelationResult) -> dict:
    """Fix RSR: 0 triples → support_rate=None (not 1.0)."""
    d = rsr_result.to_dict()
    if d["total_triples"] == 0:
        d["support_rate"] = None
        d["unsupported_rate"] = None
    return d


# ─────────────────────────────────────────────────────────────
# Per-drug evaluation
# ─────────────────────────────────────────────────────────────

def evaluate_one_drug(
    drug: str,
    sample_meta: Optional[dict],
    known_targets: Set[str],
    all_proteins: Set[str],
    edges_df: pd.DataFrame,
    relation_extractor: RelationExtractor,
    model,
    tokenizer,
    device: str,
    trie_root,
    entity_start_tokens,
    connector_tokens: Set[int],
    max_new_tokens: int = 50,
    top_k_trigger: int = 10,
    all_conditions: bool = True,
    run_counterfactual: bool = False,
    rng: Optional[random.Random] = None,
    egcd_mode: str = "periodic",
    n_entity_slots: int = 4,
    free_slot_length: int = 8,
    max_entity_tokens: int = 8,
    extra_baselines: Optional[List[str]] = None,
    num_beams: int = 5,
) -> dict:
    """Evaluate one drug under all decoding conditions."""

    prompt = format_drug_prompt(drug)
    allowed_names = sorted(known_targets)

    record: dict = {
        "drug": drug,
        "prompt": prompt,
        "n_targets": len(known_targets),
        "sample": sample_meta or {},
        "egcd_mode": egcd_mode,
        "egcd_schedule": {
            "n_entity_slots": n_entity_slots,
            "free_slot_length": free_slot_length,
            "max_entity_tokens": max_entity_tokens,
        } if egcd_mode == "periodic" else None,
    }

    # ── Condition 1: Unconstrained ──
    text_unconstrained, _ = generate_unconstrained(
        model, tokenizer, prompt, device, max_new_tokens
    )
    egp_unconstrained = compute_egp(
        text_unconstrained, known_targets, all_proteins
    )
    rsr_unconstrained = relation_extractor.evaluate_text(
        f"{drug} {text_unconstrained}"
    )
    record["unconstrained"] = {
        "text": text_unconstrained[:200],
        "egp": egp_unconstrained,
        "rsr": _clean_rsr(rsr_unconstrained),
    }

    # ── Condition 2: Prefix-TCD (Paper 1) ──
    if all_conditions:
        text_prefix, _, forced_name = generate_prefix_tcd(
            model, tokenizer, prompt, device, allowed_names, max_new_tokens
        )
        egp_prefix = compute_egp(text_prefix, known_targets, all_proteins)
        rsr_prefix = relation_extractor.evaluate_text(f"{drug} {text_prefix}")
        record["prefix_tcd"] = {
            "text": text_prefix[:200],
            "forced_entity": forced_name,
            "egp": egp_prefix,
            "rsr": _clean_rsr(rsr_prefix),
        }

    # ── External constrained baselines (optional) ──
    extra = set(extra_baselines or [])
    local_trie_root, local_entity_starts = build_ontology_trie(
        allowed_names, tokenizer
    )
    if "beam" in extra:
        text_beam, _ = generate_beam(
            model, tokenizer, prompt, device, max_new_tokens, num_beams
        )
        record["beam"] = {
            "text": text_beam[:200],
            "num_beams": num_beams,
            "egp": compute_egp(text_beam, known_targets, all_proteins),
        }
    if "cbs" in extra or "constrained_beam" in extra:
        text_cbs, _, cbs_meta = generate_constrained_beam(
            model, tokenizer, prompt, device, allowed_names,
            max_new_tokens=max_new_tokens, num_beams=num_beams,
        )
        record["constrained_beam"] = {
            "text": text_cbs[:200],
            "meta": cbs_meta,
            "egp": compute_egp(text_cbs, known_targets, all_proteins),
        }
    if "dfa" in extra or "dfa_first_entity" in extra:
        text_dfa, _, grounded_dfa = generate_dfa_first_entity(
            model, tokenizer, prompt, device, local_trie_root, max_new_tokens
        )
        dfa_names = [n for (_, _, n) in grounded_dfa]
        record["dfa_first_entity"] = {
            "text": text_dfa[:200],
            "grounded_entities": dfa_names,
            "n_grounded_entities": len(grounded_dfa),
            "egp": compute_egp(text_dfa, known_targets, all_proteins),
        }

    # ── Condition 3: EGCD-local (drug-neighbor trie — main setting) ──
    text_egcd_local, _, grounded_local = _run_egcd(
        model, tokenizer, prompt, device,
        local_trie_root, local_entity_starts, connector_tokens,
        egcd_mode=egcd_mode,
        max_new_tokens=max_new_tokens,
        top_k_trigger=top_k_trigger,
        n_entity_slots=n_entity_slots,
        free_slot_length=free_slot_length,
        max_entity_tokens=max_entity_tokens,
    )
    egp_local = compute_egp(text_egcd_local, known_targets, all_proteins)
    rsr_local = relation_extractor.evaluate_text(f"{drug} {text_egcd_local}")
    grounded_names = [name for (_, _, name) in grounded_local]
    record["egcd_local"] = {
        "text": text_egcd_local[:200],
        "n_grounded_entities": len(grounded_local),
        "n_unique_grounded": len(set(n.lower() for n in grounded_names)),
        "grounded_entities": grounded_names,
        "egp": egp_local,
        "rsr": _clean_rsr(rsr_local),
    }

    # ── Condition 4: EGCD-ontology (full KG trie) ──
    text_egcd_onto, _, grounded_onto = _run_egcd(
        model, tokenizer, prompt, device,
        trie_root, entity_start_tokens, connector_tokens,
        egcd_mode=egcd_mode,
        max_new_tokens=max_new_tokens,
        top_k_trigger=top_k_trigger,
        n_entity_slots=n_entity_slots,
        free_slot_length=free_slot_length,
        max_entity_tokens=max_entity_tokens,
    )
    egp_onto = compute_egp(text_egcd_onto, known_targets, all_proteins)
    onto_names = [name for (_, _, name) in grounded_onto]
    record["egcd_ontology"] = {
        "text": text_egcd_onto[:200],
        "n_grounded_entities": len(grounded_onto),
        "n_unique_grounded": len(set(n.lower() for n in onto_names)),
        "grounded_entities": onto_names,
        "egp": egp_onto,
    }

    # ── Detector recall R_D (unique, capped at 1) ──
    record["detector_recall"] = compute_detector_recall(
        text_egcd_local, grounded_local, all_proteins
    )

    # ── Theorem 1: EGP ≥ K/(K+M) ──
    record["theorem1"] = compute_theorem1_bound(
        grounded_local,
        text_egcd_local,
        all_proteins,
        egp_local.get("egp"),
    )

    # ── Condition 5: CCS (same EGCD mode + local trie, only e* removed) ──
    if run_counterfactual and rng and len(known_targets) >= 2:
        ref_protein = rng.choice(sorted(known_targets))
        ced_targets = known_targets - {ref_protein}
        ced_names = sorted(ced_targets)

        ced_trie_root, ced_entity_starts = build_ontology_trie(ced_names, tokenizer)
        text_egcd_ced, _, grounded_ced = _run_egcd(
            model, tokenizer, prompt, device,
            ced_trie_root, ced_entity_starts, connector_tokens,
            egcd_mode=egcd_mode,
            max_new_tokens=max_new_tokens,
            top_k_trigger=top_k_trigger,
            n_entity_slots=n_entity_slots,
            free_slot_length=free_slot_length,
            max_entity_tokens=max_entity_tokens,
        )
        entities_full = set(name.lower() for (_, _, name) in grounded_local)
        entities_ced = set(name.lower() for (_, _, name) in grounded_ced)
        union = entities_full | entities_ced
        sym_diff = entities_full ^ entities_ced
        jaccard_dist = len(sym_diff) / len(union) if union else 0.0

        ref_l = ref_protein.lower()
        ref_in_full = ref_l in entities_full
        ref_in_ced = ref_l in entities_ced

        record["counterfactual"] = {
            "ced_reference": ref_protein,
            "ref_was_in_full": ref_in_full,
            "ref_absent_in_ced": ref_in_full and not ref_in_ced,
            "text_ced": text_egcd_ced[:200],
            "entities_full": sorted(entities_full),
            "entities_ced": sorted(entities_ced),
            "jaccard_distance": round(jaccard_dist, 4),
            "n_changed": len(sym_diff),
        }

    return record


# ─────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────

def load_completed_drugs(jsonl_path: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.isfile(jsonl_path):
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["drug"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_summary(records: List[dict], args, elapsed_sec: float) -> dict:
    """Aggregate results across all evaluated drugs."""
    n = len(records)
    if n == 0:
        return {"n": 0, "elapsed_sec": elapsed_sec}

    def avg_field(condition: str, field_path: List[str]) -> Optional[float]:
        vals = []
        for r in records:
            cond = r.get(condition)
            if cond is None:
                continue
            cur = cond
            try:
                for k in field_path:
                    cur = cur[k]
                if cur is None:
                    continue
                vals.append(float(cur))
            except (KeyError, TypeError, ValueError):
                continue
        return round(sum(vals) / len(vals), 4) if vals else None

    summary = {
        "n_drugs": n,
        "elapsed_sec": round(elapsed_sec, 1),
        "hf_model": args.hf_model,
        "max_new_tokens": args.max_new_tokens,
        "top_k_trigger": args.top_k_trigger,
        "egcd_mode": getattr(args, "egcd_mode", "periodic"),
        "n_entity_slots": getattr(args, "n_entity_slots", None),
        "free_slot_length": getattr(args, "free_slot_length", None),
        "max_entity_tokens": getattr(args, "max_entity_tokens", None),
        "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {},
    }

    agg = summary["aggregate"]

    # EGP across conditions
    agg["unconstrained_egp_mean"] = avg_field("unconstrained", ["egp", "egp"])
    agg["unconstrained_target_precision_mean"] = avg_field(
        "unconstrained", ["egp", "target_precision"]
    )
    agg["unconstrained_rsr_mean"] = avg_field(
        "unconstrained", ["rsr", "support_rate"]
    )

    if args.all_conditions:
        agg["prefix_tcd_egp_mean"] = avg_field("prefix_tcd", ["egp", "egp"])
        agg["prefix_tcd_target_precision_mean"] = avg_field(
            "prefix_tcd", ["egp", "target_precision"]
        )
        agg["prefix_tcd_rsr_mean"] = avg_field(
            "prefix_tcd", ["rsr", "support_rate"]
        )

    agg["egcd_local_egp_mean"] = avg_field("egcd_local", ["egp", "egp"])
    agg["egcd_local_target_precision_mean"] = avg_field(
        "egcd_local", ["egp", "target_precision"]
    )
    agg["egcd_local_rsr_mean"] = avg_field("egcd_local", ["rsr", "support_rate"])
    agg["egcd_local_avg_grounded_entities"] = avg_field(
        "egcd_local", ["n_grounded_entities"]
    )
    agg["egcd_local_avg_unique_grounded"] = avg_field(
        "egcd_local", ["n_unique_grounded"]
    )
    agg["egcd_ontology_egp_mean"] = avg_field("egcd_ontology", ["egp", "egp"])
    agg["egcd_ontology_target_precision_mean"] = avg_field(
        "egcd_ontology", ["egp", "target_precision"]
    )
    agg["egcd_ontology_avg_grounded_entities"] = avg_field(
        "egcd_ontology", ["n_grounded_entities"]
    )

    # External baselines (if present)
    for cond in ("beam", "constrained_beam", "dfa_first_entity"):
        if any(r.get(cond) for r in records):
            agg[f"{cond}_egp_mean"] = avg_field(cond, ["egp", "egp"])
            agg[f"{cond}_target_precision_mean"] = avg_field(
                cond, ["egp", "target_precision"]
            )

    # Detector recall R_D (unique, ≤1)
    agg["detector_recall_r_d_mean"] = avg_field("detector_recall", ["r_d"])

    # Theorem 1 bound: EGP ≥ K/(K+M)
    agg["theorem1_K_mean"] = avg_field("theorem1", ["K"])
    agg["theorem1_M_mean"] = avg_field("theorem1", ["M"])
    agg["theorem1_bound_mean"] = avg_field("theorem1", ["bound"])
    agg["theorem1_egp_aligned_mean"] = avg_field("theorem1", ["egp_aligned"])
    t1_rows = [r for r in records if r.get("theorem1")]
    if t1_rows:
        checked = [
            r for r in t1_rows
            if r["theorem1"].get("egp_aligned_ge_bound") is not None
        ]
        if checked:
            n_ok = sum(1 for r in checked if r["theorem1"]["egp_aligned_ge_bound"])
            agg["theorem1_egp_aligned_ge_bound_rate"] = round(n_ok / len(checked), 4)
            agg["theorem1_n_checked"] = len(checked)

    if args.counterfactual:
        agg["ccs_jaccard_distance_mean"] = avg_field(
            "counterfactual", ["jaccard_distance"]
        )
        cf_records = [r for r in records if r.get("counterfactual")]
        if cf_records:
            n_ref_in_full = sum(
                1 for r in cf_records if r["counterfactual"]["ref_was_in_full"]
            )
            n_ref_disappeared = sum(
                1 for r in cf_records if r["counterfactual"]["ref_absent_in_ced"]
            )
            agg["ccs_ref_in_full_rate"] = round(n_ref_in_full / len(cf_records), 4)
            agg["ccs_ref_disappeared_rate"] = (
                round(n_ref_disappeared / n_ref_in_full, 4) if n_ref_in_full > 0 else None
            )
            # Conditional Jaccard: only when deleted protein appeared in full output
            cond_jacc = [
                r["counterfactual"]["jaccard_distance"]
                for r in cf_records
                if r["counterfactual"]["ref_was_in_full"]
            ]
            agg["ccs_jaccard_distance_given_ref_in_full"] = (
                round(sum(cond_jacc) / len(cond_jacc), 4) if cond_jacc else None
            )

    # Per-stratum breakdown
    by_stratum: Dict[str, List[dict]] = {}
    for r in records:
        stratum = (r.get("sample") or {}).get("target_stratum", "unknown")
        by_stratum.setdefault(stratum, []).append(r)

    summary["by_target_stratum"] = {}
    for stratum, rows in sorted(by_stratum.items()):
        m = len(rows)
        local_egp = [
            r["egcd_local"]["egp"]["egp"] for r in rows
            if r.get("egcd_local", {}).get("egp", {}).get("egp") is not None
        ]
        local_tp = [
            r["egcd_local"]["egp"]["target_precision"] for r in rows
            if r.get("egcd_local", {}).get("egp", {}).get("target_precision") is not None
        ]
        summary["by_target_stratum"][stratum] = {
            "n": m,
            "egcd_local_egp_mean": round(sum(local_egp) / len(local_egp), 4) if local_egp else None,
            "egcd_local_target_prec_mean": round(sum(local_tp) / len(local_tp), 4) if local_tp else None,
        }

    return summary


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run(args) -> None:
    kg_path = args.primekg_path
    if not kg_path or not os.path.isfile(kg_path):
        print(f"ERROR: kg.csv not found at {kg_path}", file=sys.stderr)
        sys.exit(1)

    if not os.path.isabs(args.output):
        args.output = os.path.join(_REPO_ROOT, args.output)

    db_kwargs: dict = {}
    ontology = getattr(args, "ontology", "primekg")
    if ontology == "drugbank":
        db_kwargs = dict(display_rels={"target"}, x_source="DrugBank")
        print(
            "Ontology: DrugBank pharmacological targets only "
            "(filter kg.csv: display_relation=target, x_source=DrugBank). "
            "There is no separate DrugBank file; PrimeKG already stores those edges."
        )
        print(f"Reading {kg_path} (full CSV, then filter) ...")
    else:
        print(f"Loading PrimeKG drug–protein edges from {kg_path} ...")

    try:
        import rapidfuzz  # noqa: F401
    except ImportError:
        print(
            "WARNING: rapidfuzz is not installed in this Python. "
            "Install with: python -m pip install rapidfuzz\n"
            "Falling back to slower difflib matching (EGP still computed).",
            file=sys.stderr,
        )
    edges_df = load_drug_protein_edges(kg_path, **db_kwargs)
    drug_targets = load_drug_targets(kg_path, min_targets=args.min_targets, **db_kwargs)
    all_proteins = load_all_protein_names(edges_df)
    print(f"  Drugs with ≥{args.min_targets} targets: {len(drug_targets):,}")
    print(f"  Unique proteins in KG: {len(all_proteins):,}")

    # Build relation extractor
    print("Building relation extractor ...")
    kg_triples = load_kg_edges_for_relation_extractor(edges_df)
    relation_extractor = RelationExtractor(
        kg_edges=kg_triples,
        entity_names=all_proteins | set(
            edges_df["x_name"].astype(str).str.strip().str.lower().unique()
        ),
        max_hops=3,
    )

    # Drug sampling
    sampling_report: Optional[SamplingReport] = None
    drug_samples: List[DrugSample] = []

    if args.drug_list:
        list_path = (
            args.drug_list
            if os.path.isabs(args.drug_list)
            else os.path.join(_REPO_ROOT, args.drug_list)
        )
        sampling_report = load_drug_list(list_path)
        drug_samples = sampling_report.drugs
        print(f"Loaded {len(drug_samples)} drugs from {list_path}")
    elif args.stratified or args.n_drugs > 10:
        sampling_report = select_drugs_stratified(
            drug_targets,
            n_drugs=args.n_drugs,
            seed=args.seed,
        )
        drug_samples = sampling_report.drugs
        if args.save_drug_list:
            list_path = args.save_drug_list
            if not os.path.isabs(list_path):
                list_path = os.path.join(_REPO_ROOT, list_path)
            save_drug_list(sampling_report, list_path)
            print(f"Saved drug list → {list_path}")
        print(f"Stratified sample: {sampling_report.selected} drugs")
    else:
        names = sorted(drug_targets.keys())[:args.n_drugs]
        drug_samples = [
            DrugSample(
                drug=d,
                n_targets=len(drug_targets[d]),
                target_stratum="pilot",
                multi_word=" " in d,
                sampling_stratum="top_n",
            )
            for d in names
        ]

    # Overwrite / resume
    if args.overwrite and args.resume:
        print("ERROR: --overwrite and --resume are mutually exclusive", file=sys.stderr)
        sys.exit(1)
    if args.overwrite and os.path.isfile(args.output):
        os.remove(args.output)
        print(f"Overwrite: removed existing {args.output}")

    completed = load_completed_drugs(args.output) if args.resume else set()
    if completed:
        print(f"Resume: skipping {len(completed)} drugs already in {args.output}")

    pending = [s for s in drug_samples if s.drug not in completed]
    if not pending:
        print("Nothing to evaluate (all drugs complete).")
        return

    print(
        f"EGCD mode: {args.egcd_mode}"
        + (
            f" (slots={args.n_entity_slots}, free={args.free_slot_length}, "
            f"max_ent={args.max_entity_tokens})"
            if args.egcd_mode == "periodic"
            else f" (top_k_trigger={args.top_k_trigger})"
        )
    )

    # Load model
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    # Build EGCD ontology trie from ALL proteins in PrimeKG
    print(f"Building ontology trie from {len(all_proteins):,} proteins ...")
    trie_root, entity_start_tokens = build_ontology_trie(
        entity_names=all_proteins,
        tokenizer=tokenizer,
    )
    print(f"  Entity-start tokens: {len(entity_start_tokens)}")

    # Build connector token set for entity boundary detection
    connector_tokens = build_connector_token_set(tokenizer)
    print(f"  Connector tokens: {len(connector_tokens)}")

    rng = random.Random(args.seed)
    t0 = time.time()
    n_done = 0

    for sample in pending:
        drug = sample.drug
        if drug not in drug_targets:
            if not args.quiet:
                print(f"  SKIP {drug}: not in drug_targets")
            continue

        known = drug_targets[drug]
        meta = sample.to_dict()

        try:
            record = evaluate_one_drug(
                drug=drug,
                sample_meta=meta,
                known_targets=known,
                all_proteins=all_proteins,
                edges_df=edges_df,
                relation_extractor=relation_extractor,
                model=model,
                tokenizer=tokenizer,
                device=device,
                trie_root=trie_root,
                entity_start_tokens=entity_start_tokens,
                connector_tokens=connector_tokens,
                max_new_tokens=args.max_new_tokens,
                top_k_trigger=args.top_k_trigger,
                all_conditions=args.all_conditions,
                run_counterfactual=args.counterfactual,
                rng=rng,
                egcd_mode=args.egcd_mode,
                n_entity_slots=args.n_entity_slots,
                free_slot_length=args.free_slot_length,
                max_entity_tokens=args.max_entity_tokens,
                extra_baselines=args.extra_baselines,
                num_beams=args.num_beams,
            )
            record["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
            append_jsonl(args.output, record)
            n_done += 1

            if not args.quiet and (
                n_done == 1 or n_done % args.progress_every == 0 or n_done == len(pending)
            ):
                local_egp = record.get("egcd_local", {}).get("egp", {}).get("egp", "—")
                local_tp = record.get("egcd_local", {}).get("egp", {}).get("target_precision", "—")
                n_grounded = record.get("egcd_local", {}).get("n_grounded_entities", 0)
                n_unique = record.get("egcd_local", {}).get("n_unique_grounded", 0)
                r_d = record.get("detector_recall", {}).get("r_d", "—")
                print(
                    f"  [{n_done}/{len(pending)}] {drug:<28} "
                    f"targets={len(known):>4}  "
                    f"EGP(local)={local_egp}  "
                    f"TgtPrec={local_tp}  "
                    f"grounded={n_grounded}(u={n_unique})  "
                    f"R_D={r_d}"
                )
        except Exception as exc:
            err_rec = {
                "drug": drug,
                "error": str(exc),
                "sample": meta,
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(args.output, err_rec)
            if not args.quiet:
                print(f"  ERROR {drug}: {exc}", file=sys.stderr)

    elapsed = time.time() - t0

    # Reload for summary (prefer newest record per drug; skip legacy schema)
    all_records: List[dict] = []
    by_drug: Dict[str, dict] = {}
    if os.path.isfile(args.output):
        with open(args.output, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "error" in rec:
                    continue
                # Prefer records that include egcd_local (current schema)
                prev = by_drug.get(rec["drug"])
                if prev is None or "egcd_local" in rec:
                    by_drug[rec["drug"]] = rec
    all_records = list(by_drug.values())

    summary_path = args.summary or args.output.replace(".jsonl", "_summary.json")
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(_REPO_ROOT, summary_path)

    summary = build_summary(all_records, args, elapsed)
    summary["output_jsonl"] = args.output
    summary["newly_evaluated"] = n_done
    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print results
    print(f"\n{'='*70}")
    print(f"EGCD Evaluation Complete: {n_done} drugs in {elapsed:.1f}s")
    print(f"Mode: {args.egcd_mode}")
    print(f"{'='*70}")
    print(f"Output → {args.output}")
    print(f"Summary → {summary_path}")

    agg = summary.get("aggregate", {})

    def _fmt(val, width=8):
        """Format a value for table display, handling None."""
        if val is None:
            return "—".rjust(width)
        if isinstance(val, float):
            return f"{val:.4f}".rjust(width)
        return str(val).rjust(width)

    local_label = f"EGCD-local-{args.egcd_mode}"
    onto_label = f"EGCD-onto-{args.egcd_mode}"

    print(f"\n  {'Condition':<24} {'EGP':>8} {'Tgt Prec':>9} {'Grounded':>9} {'RSR':>8}")
    print(f"  {'-'*24} {'-'*8} {'-'*9} {'-'*9} {'-'*8}")
    print(
        f"  {'Unconstrained':<24} "
        f"{_fmt(agg.get('unconstrained_egp_mean'))} "
        f"{_fmt(agg.get('unconstrained_target_precision_mean'), 9)} "
        f"{'—':>9} "
        f"{_fmt(agg.get('unconstrained_rsr_mean'))}"
    )
    if args.all_conditions:
        print(
            f"  {'Prefix-TCD':<24} "
            f"{_fmt(agg.get('prefix_tcd_egp_mean'))} "
            f"{_fmt(agg.get('prefix_tcd_target_precision_mean'), 9)} "
            f"{'1.0':>9} "
            f"{_fmt(agg.get('prefix_tcd_rsr_mean'))}"
        )
    print(
        f"  {local_label:<24} "
        f"{_fmt(agg.get('egcd_local_egp_mean'))} "
        f"{_fmt(agg.get('egcd_local_target_precision_mean'), 9)} "
        f"{_fmt(agg.get('egcd_local_avg_grounded_entities'), 9)} "
        f"{_fmt(agg.get('egcd_local_rsr_mean'))}"
    )
    print(
        f"  {onto_label:<24} "
        f"{_fmt(agg.get('egcd_ontology_egp_mean'))} "
        f"{_fmt(agg.get('egcd_ontology_target_precision_mean'), 9)} "
        f"{_fmt(agg.get('egcd_ontology_avg_grounded_entities'), 9)} "
        f"{'—':>8}"
    )
    for cond, label in (
        ("beam", "Beam"),
        ("constrained_beam", "Constr. Beam"),
        ("dfa_first_entity", "DFA-first"),
    ):
        if agg.get(f"{cond}_egp_mean") is not None:
            print(
                f"  {label:<24} "
                f"{_fmt(agg.get(f'{cond}_egp_mean'))} "
                f"{_fmt(agg.get(f'{cond}_target_precision_mean'), 9)} "
                f"{'—':>9} "
                f"{'—':>8}"
            )

    r_d = agg.get('detector_recall_r_d_mean')
    if r_d is not None:
        print(f"\n  Detector recall R_D (mean): {r_d}")
    if agg.get("egcd_local_avg_unique_grounded") is not None:
        print(f"  Avg unique grounded (local): {agg['egcd_local_avg_unique_grounded']}")
    if agg.get("theorem1_bound_mean") is not None:
        print(
            f"  Theorem 1: mean K={agg.get('theorem1_K_mean')}  "
            f"M={agg.get('theorem1_M_mean')}  "
            f"bound={agg.get('theorem1_bound_mean')}  "
            f"EGP_aligned={agg.get('theorem1_egp_aligned_mean')}  "
            f"aligned≥bound={agg.get('theorem1_egp_aligned_ge_bound_rate')}"
        )

    if agg.get("ccs_jaccard_distance_mean") is not None:
        print(f"  CCS Jaccard distance (mean): {agg['ccs_jaccard_distance_mean']}")
        if agg.get("ccs_jaccard_distance_given_ref_in_full") is not None:
            print(
                f"  CCS Jaccard | ref in full: "
                f"{agg['ccs_jaccard_distance_given_ref_in_full']}"
            )
        if agg.get("ccs_ref_in_full_rate") is not None:
            print(f"  CCS ref protein in full output: {agg['ccs_ref_in_full_rate']}")
        if agg.get("ccs_ref_disappeared_rate") is not None:
            print(f"  CCS ref protein disappeared after CED: {agg['ccs_ref_disappeared_rate']}")

    print()


def main() -> None:
    default_kg = os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv")
    p = argparse.ArgumentParser(
        description="EGCD Batch Evaluation — Entity-Grounded Constrained Decoding",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--primekg-path", default=default_kg)
    p.add_argument(
        "--ontology",
        choices=("primekg", "drugbank"),
        default="primekg",
        help="primekg = all drug–protein relations; drugbank = DrugBank "
        "pharmacological targets only (display_relation=target, x_source=DrugBank)",
    )
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=50)
    p.add_argument("--min-targets", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    p.add_argument("--max-new-tokens", type=int, default=50,
                   help="Max tokens to generate per drug")
    p.add_argument("--top-k-trigger", type=int, default=10,
                   help="Top-k logits to check for entity-start overlap (trigger mode)")

    egcd = p.add_argument_group("EGCD schedule")
    egcd.add_argument(
        "--egcd-mode",
        choices=("periodic", "trigger"),
        default="periodic",
        help="periodic = forced entity slots (default); trigger = top-k heuristic",
    )
    egcd.add_argument("--n-entity-slots", type=int, default=4,
                      help="K forced entity slots (periodic mode)")
    egcd.add_argument("--free-slot-length", type=int, default=6,
                      help="Unconstrained tokens between entity slots (paper default K=4, free=6)")
    egcd.add_argument("--max-entity-tokens", type=int, default=8,
                      help="Safety cap on tokens per entity slot")

    samp = p.add_argument_group("drug sampling")
    samp.add_argument("--stratified", action="store_true")
    samp.add_argument("--drug-list", default=None)
    samp.add_argument("--save-drug-list", default=None)

    out = p.add_argument_group("output")
    out.add_argument("--output", default="results/egcd_batch_eval.jsonl")
    out.add_argument("--summary", default=None)
    out.add_argument("--resume", action="store_true")
    out.add_argument("--overwrite", action="store_true",
                     help="Delete existing output JSONL before writing (clean run)")
    out.add_argument("--quiet", action="store_true")
    out.add_argument("--progress-every", type=int, default=10)

    mode = p.add_argument_group("evaluation mode")
    mode.add_argument("--all-conditions", action="store_true",
                      help="Also run unconstrained + prefix-TCD for comparison")
    mode.add_argument("--counterfactual", action="store_true",
                      help="Run CCS (counterfactual consistency) — slower")
    mode.add_argument(
        "--extra-baselines",
        default="",
        help="Comma list: beam,cbs,dfa (external constrained-decoding baselines)",
    )
    mode.add_argument("--num-beams", type=int, default=5,
                      help="Beam width for beam / constrained-beam baselines")

    args = p.parse_args()
    # Default: always run all conditions for comparison
    if not args.all_conditions:
        args.all_conditions = True
    args.extra_baselines = [
        x.strip() for x in args.extra_baselines.split(",") if x.strip()
    ]

    run(args)


if __name__ == "__main__":
    main()
