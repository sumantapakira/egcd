#!/usr/bin/env python3
"""
Fluency proxies for EGCD JSONL outputs: Abs% + BioGPT NLL/perplexity.

Usage:
  python scripts/egcd_fluency_eval.py \
      --input results/egcd_periodic_1000.jsonl \
      --baselines results/egcd_baselines_50.jsonl \
      --n-max 200 --cpu \
      --output results/egcd_fluency_1000.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))


COND_KEYS = (
    ("unconstrained", "unconstrained"),
    ("prefix_tcd", "prefix_tcd"),
    ("egcd_local", "egcd_local"),
    ("egcd_ontology", "egcd_ontology"),
    ("beam", "beam"),
    ("constrained_beam", "constrained_beam"),
)


def has_abstract_artifact(text: str) -> bool:
    t = (text or "").lower()
    return ("abstract" in t and "truncat" in t) or t.count("(") >= 2


def load_rows(path: str, n_max: Optional[int] = None) -> List[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec:
                continue
            rows.append(rec)
            if n_max and len(rows) >= n_max:
                break
    return rows


def continuation_nll(
    model, tokenizer, prompt: str, continuation: str, device: str
) -> Optional[float]:
    """Mean token NLL of continuation given prompt (teacher forcing)."""
    if not continuation or not continuation.strip():
        return None
    full = (prompt or "") + continuation
    enc_full = tokenizer(full, return_tensors="pt")
    enc_prompt = tokenizer(prompt or "", return_tensors="pt")
    input_ids = enc_full["input_ids"].to(device)
    prompt_len = enc_prompt["input_ids"].shape[1]
    if input_ids.shape[1] <= prompt_len + 1:
        return None
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
    # HF loss is mean over non-ignored tokens
    loss = float(out.loss.item())
    if math.isnan(loss) or math.isinf(loss):
        return None
    return loss


def aggregate_condition(vals: Dict[str, List[float]]) -> dict:
    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    nlls = vals.get("nll") or []
    ppls = [math.exp(min(x, 20)) for x in nlls]  # cap for display
    return {
        "n": vals.get("n", 0),
        "abs_rate": mean(vals.get("abs") or []),
        "mean_chars": mean(vals.get("chars") or []),
        "mean_nll": mean(nlls),
        "mean_ppl": round(sum(ppls) / len(ppls), 2) if ppls else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/egcd_periodic_1000.jsonl")
    p.add_argument("--baselines", default=None,
                   help="Optional baselines JSONL for CBS/beam texts")
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-max", type=int, default=200,
                   help="Max drugs for PPL (full Abs% uses all rows)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--output", default="results/egcd_fluency.json")
    args = p.parse_args()

    in_path = args.input if os.path.isabs(args.input) else os.path.join(_REPO_ROOT, args.input)
    out_path = args.output if os.path.isabs(args.output) else os.path.join(_REPO_ROOT, args.output)

    all_rows = load_rows(in_path)
    print(f"Loaded {len(all_rows)} rows from {in_path}")

    # Abs% / length on full file (no model)
    abs_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in all_rows:
        prompt = rec.get("prompt") or f"Fact: {rec['drug'].title()} targets the protein"
        for label, key in COND_KEYS:
            block = rec.get(key)
            if not isinstance(block, dict):
                continue
            text = block.get("text") or ""
            abs_stats[label]["n"] = abs_stats[label].get("n", 0) + 1  # type: ignore
            abs_stats[label]["abs"].append(1.0 if has_abstract_artifact(text) else 0.0)
            abs_stats[label]["chars"].append(float(len(text)))

    if args.baselines:
        bpath = args.baselines if os.path.isabs(args.baselines) else os.path.join(_REPO_ROOT, args.baselines)
        if os.path.isfile(bpath):
            for rec in load_rows(bpath):
                for label, key in (("beam", "beam"), ("constrained_beam", "constrained_beam")):
                    block = rec.get(key)
                    if not isinstance(block, dict):
                        continue
                    text = block.get("text") or ""
                    abs_stats[label]["n"] = abs_stats[label].get("n", 0) + 1  # type: ignore
                    abs_stats[label]["abs"].append(1.0 if has_abstract_artifact(text) else 0.0)
                    abs_stats[label]["chars"].append(float(len(text)))

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} for NLL (n_max={args.n_max}) ...")
    tok = AutoTokenizer.from_pretrained(args.hf_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    ppl_rows = all_rows[: args.n_max]
    nll_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for i, rec in enumerate(ppl_rows, 1):
        prompt = rec.get("prompt") or f"Fact: {rec['drug'].title()} targets the protein"
        for label, key in COND_KEYS:
            block = rec.get(key)
            if not isinstance(block, dict):
                continue
            text = block.get("text") or ""
            nll = continuation_nll(model, tok, prompt, text, device)
            if nll is not None:
                nll_stats[label]["nll"].append(nll)
        if i % 25 == 0:
            print(f"  [{i}/{len(ppl_rows)}] scored")

    # Merge Abs (full) + NLL (subset)
    results = {}
    labels = sorted(set(list(abs_stats.keys()) + list(nll_stats.keys())))
    for label in labels:
        merged = {
            "n_abs": abs_stats[label].get("n", 0) if isinstance(abs_stats[label].get("n"), int)
            else len(abs_stats[label].get("abs") or []),
            "abs_rate": round(
                sum(abs_stats[label].get("abs") or [0]) / max(len(abs_stats[label].get("abs") or [1]), 1),
                4,
            ) if abs_stats[label].get("abs") else None,
            "mean_chars": round(
                sum(abs_stats[label].get("chars") or [0]) / max(len(abs_stats[label].get("chars") or [1]), 1),
                1,
            ) if abs_stats[label].get("chars") else None,
            "n_nll": len(nll_stats[label].get("nll") or []),
            "mean_nll": round(
                sum(nll_stats[label]["nll"]) / len(nll_stats[label]["nll"]), 4
            ) if nll_stats[label].get("nll") else None,
            "mean_ppl": round(
                sum(math.exp(min(x, 20)) for x in nll_stats[label]["nll"])
                / len(nll_stats[label]["nll"]),
                2,
            ) if nll_stats[label].get("nll") else None,
        }
        # fix n_abs
        merged["n_abs"] = len(abs_stats[label].get("abs") or [])
        results[label] = merged

    summary = {
        "input": in_path,
        "baselines": args.baselines,
        "hf_model": args.hf_model,
        "device": device,
        "n_rows_abs": len(all_rows),
        "n_rows_nll": len(ppl_rows),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {out_path}")
    print(f"{'Condition':<22} {'Abs%':>6} {'Chars':>7} {'NLL':>7} {'PPL':>8} {'nNLL':>5}")
    for label, r in results.items():
        print(
            f"{label:<22} "
            f"{(r['abs_rate'] if r['abs_rate'] is not None else float('nan')):6.3f} "
            f"{(r['mean_chars'] if r['mean_chars'] is not None else float('nan')):7.1f} "
            f"{(r['mean_nll'] if r['mean_nll'] is not None else float('nan')):7.3f} "
            f"{(r['mean_ppl'] if r['mean_ppl'] is not None else float('nan')):8.1f} "
            f"{r['n_nll']:5d}"
        )


if __name__ == "__main__":
    main()
