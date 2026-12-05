#!/usr/bin/env python3
"""One BioGPT generation with the periodic decoder.

Loads microsoft/biogpt (the Hugging Face cache, or a download on first run).
The trie is the drug's neighbours in dataset/primekg/kg.csv. No new numbers
are written; the script prints the continuation and the EGP of that one string.

  python3 scripts/run_biogpt_example.py
  python3 scripts/run_biogpt_example.py --drug sildenafil --max-new-tokens 32
"""

from __future__ import annotations

import argparse
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _ROOT)

from egcd_batch_eval import (
    compute_egp,
    format_drug_prompt,
    generate_egcd_periodic,
    load_all_protein_names,
    load_drug_protein_edges,
)
from egcd_hf_load import load_causal_lm
from primekg_drug_sampler import load_drug_targets
from src.utils.egcd_processor import build_ontology_trie

KG = os.path.join(_ROOT, "dataset", "primekg", "kg.csv")
HF_ID = "microsoft/biogpt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--drug", default="imatinib")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--n-entity-slots", type=int, default=4)
    p.add_argument("--free-slot-length", type=int, default=6)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    drug = args.drug.strip().lower()
    targets = load_drug_targets(KG, min_targets=1)
    if drug not in targets:
        raise SystemExit(f"{drug} is not in {KG}")
    names = sorted(targets[drug])
    edges = load_drug_protein_edges(KG)
    all_proteins = load_all_protein_names(edges)

    print(f"Loading {HF_ID} on {args.device} ...", flush=True)
    model, tokenizer = load_causal_lm(HF_ID, args.device, load_8bit=False)
    trie, _ = build_ontology_trie(names, tokenizer)
    prompt = format_drug_prompt(drug)
    print(f"Prompt: {prompt}", flush=True)
    print(f"Local trie: {len(names)} neighbours; K={args.n_entity_slots} free={args.free_slot_length}", flush=True)

    text, _, grounded = generate_egcd_periodic(
        model,
        tokenizer,
        prompt,
        args.device,
        trie,
        max_new_tokens=args.max_new_tokens,
        n_entity_slots=args.n_entity_slots,
        free_slot_length=args.free_slot_length,
        max_entity_tokens=8,
        ban_completed=True,
    )
    egp = compute_egp(text, targets[drug], all_proteins)
    print("Continuation:", text)
    print("Grounded slots:", [name for _, _, name in grounded])
    print(f"EGP={egp['egp']}  target_precision={egp['target_precision']}")


if __name__ == "__main__":
    main()
