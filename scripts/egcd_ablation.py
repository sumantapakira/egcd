#!/usr/bin/env python3
"""
Week 7–8 EGCD ablations — schedule, trie mode, soft vs hard.

Runs a compact grid (default --preset paper) on a stratified drug sample:

  1. Schedule: K ∈ {1,2,4} × free ∈ {4,6,8}  (local + hard)
  2. Trie mode: local | ontology | hybrid      (default K=4, free=6, hard)
  3. Soft mask: hard | λ=5 | λ=10             (default K=4, free=6, local)

Metrics per config: EGP, target precision, unique grounded, Theorem-1 bound,
fluency proxies (ABSTRACT artifact rate, mean length).

Usage:
  # Paper preset, n=50 (recommended):
  python scripts/egcd_ablation.py \
      --primekg-path dataset/primekg/kg.csv \
      --n-drugs 50 --stratified --seed 42 --cpu \
      --preset paper --overwrite \
      --output results/egcd_ablation_50.jsonl

  # Extended Priority-3 grid (ontology size, length, entity cap, prompts):
  python scripts/egcd_ablation.py \
      --n-drugs 50 --preset extended --cpu --overwrite \
      --output results/egcd_ablation_extended_50.jsonl

  # Quick smoke (3 drugs, tiny grid):
  python scripts/egcd_ablation.py \
      --n-drugs 3 --preset smoke --cpu --overwrite \
      --output results/egcd_ablation_smoke.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, ".."))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from primekg_drug_sampler import (  # noqa: E402
    DrugSample,
    load_drug_list,
    load_drug_targets,
    select_drugs_stratified,
)
from egcd_batch_eval import (  # noqa: E402
    compute_egp,
    compute_theorem1_bound,
    format_drug_prompt,
    generate_egcd_periodic,
    load_all_protein_names,
    load_drug_protein_edges,
)
from src.utils.egcd_processor import build_ontology_trie  # noqa: E402


@dataclass(frozen=True)
class AblationConfig:
    name: str
    sweep: str  # schedule | trie_mode | soft | ontology_size | length | prompt | entity_cap
    n_entity_slots: int
    free_slot_length: int
    max_entity_tokens: int
    trie_mode: str  # local | ontology | hybrid
    soft_penalty: Optional[float]  # None = hard
    # Extended ablations (optional; defaults keep paper preset unchanged)
    ontology_frac: Optional[float] = None  # subsample full ontology
    max_new_tokens: Optional[int] = None   # override generation length
    prompt_style: str = "default"          # default | short | clinical


def paper_configs(
    max_entity_tokens: int = 8,
    default_k: int = 4,
    default_free: int = 6,
) -> List[AblationConfig]:
    cfgs: List[AblationConfig] = []

    # 1) Schedule sweep (local + hard)
    for k in (1, 2, 4):
        for free in (4, 6, 8):
            cfgs.append(
                AblationConfig(
                    name=f"sched_K{k}_free{free}",
                    sweep="schedule",
                    n_entity_slots=k,
                    free_slot_length=free,
                    max_entity_tokens=max_entity_tokens,
                    trie_mode="local",
                    soft_penalty=None,
                )
            )

    # 2) Trie mode (default schedule, hard)
    for mode in ("local", "ontology", "hybrid"):
        cfgs.append(
            AblationConfig(
                name=f"trie_{mode}",
                sweep="trie_mode",
                n_entity_slots=default_k,
                free_slot_length=default_free,
                max_entity_tokens=max_entity_tokens,
                trie_mode=mode,
                soft_penalty=None,
            )
        )

    # 3) Soft vs hard (default schedule, local)
    # λ=5/10 often fails to force gene symbols (BioGPT prefers class terms);
    # λ=100 is near-hard and usually completes slots.
    for lam, tag in ((None, "hard"), (5.0, "soft5"), (10.0, "soft10"), (100.0, "soft100")):
        cfgs.append(
            AblationConfig(
                name=f"mask_{tag}",
                sweep="soft",
                n_entity_slots=default_k,
                free_slot_length=default_free,
                max_entity_tokens=max_entity_tokens,
                trie_mode="local",
                soft_penalty=lam,
            )
        )

    # Deduplicate by name (local/default appears in all three sweeps — keep all
    # with distinct names already).
    return cfgs


def extended_configs(max_entity_tokens: int = 8) -> List[AblationConfig]:
    """Priority-3 ablations beyond the paper schedule/trie/soft grid."""
    cfgs: List[AblationConfig] = []
    k, free = 4, 6

    # Ontology size (random subsample of full protein set)
    for frac in (0.25, 0.5, 1.0):
        cfgs.append(
            AblationConfig(
                name=f"onto_frac{int(frac*100)}",
                sweep="ontology_size",
                n_entity_slots=k,
                free_slot_length=free,
                max_entity_tokens=max_entity_tokens,
                trie_mode="ontology",
                soft_penalty=None,
                ontology_frac=frac,
            )
        )

    # Longer / shorter generations
    for mnt in (40, 60, 100):
        cfgs.append(
            AblationConfig(
                name=f"len_{mnt}",
                sweep="length",
                n_entity_slots=k,
                free_slot_length=free,
                max_entity_tokens=max_entity_tokens,
                trie_mode="local",
                soft_penalty=None,
                max_new_tokens=mnt,
            )
        )

    # Max entity token cap (proxy for trie-depth / multi-piece names)
    for cap in (2, 4, 8):
        cfgs.append(
            AblationConfig(
                name=f"entcap_{cap}",
                sweep="entity_cap",
                n_entity_slots=k,
                free_slot_length=free,
                max_entity_tokens=cap,
                trie_mode="local",
                soft_penalty=None,
            )
        )

    # Prompt templates
    for style in ("default", "short", "clinical"):
        cfgs.append(
            AblationConfig(
                name=f"prompt_{style}",
                sweep="prompt",
                n_entity_slots=k,
                free_slot_length=free,
                max_entity_tokens=max_entity_tokens,
                trie_mode="local",
                soft_penalty=None,
                prompt_style=style,
            )
        )
    return cfgs


def smoke_configs(max_entity_tokens: int = 8) -> List[AblationConfig]:
    return [
        AblationConfig("sched_K1_free6", "schedule", 1, 6, max_entity_tokens, "local", None),
        AblationConfig("sched_K4_free6", "schedule", 4, 6, max_entity_tokens, "local", None),
        AblationConfig("trie_ontology", "trie_mode", 4, 6, max_entity_tokens, "ontology", None),
        AblationConfig("trie_hybrid", "trie_mode", 4, 6, max_entity_tokens, "hybrid", None),
        AblationConfig("mask_soft5", "soft", 4, 6, max_entity_tokens, "local", 5.0),
    ]


def format_prompt(drug: str, style: str) -> str:
    name = drug.title()
    if style == "short":
        return f"{name} targets"
    if style == "clinical":
        return (
            f"In a clinical knowledge-graph setting, the drug {name} "
            f"is known to interact with the protein"
        )
    return format_drug_prompt(drug)


def fluency_proxy(text: str) -> dict:
    low = text.lower()
    return {
        "n_chars": len(text),
        "n_tokens_approx": len(text.split()),
        "has_abstract_artifact": ("abstract truncated" in low) or ("abstract" in low and "truncat" in low),
        "has_paren_list_style": text.count("(") >= 2 and text.count(")") >= 2,
    }


def mean(vals: List[float]) -> Optional[float]:
    return round(sum(vals) / len(vals), 4) if vals else None


def evaluate_config_on_drug(
    cfg: AblationConfig,
    drug: str,
    known_targets: Set[str],
    all_proteins: Set[str],
    ontology_trie,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int,
    ontology_tries_by_frac: Optional[Dict[float, object]] = None,
) -> dict:
    prompt = format_prompt(drug, cfg.prompt_style)
    local_names = sorted(known_targets)
    mnt = cfg.max_new_tokens if cfg.max_new_tokens is not None else max_new_tokens

    local_trie, _ = build_ontology_trie(local_names, tokenizer)

    if cfg.trie_mode == "local":
        primary, secondary = local_trie, None
    elif cfg.trie_mode == "ontology":
        if cfg.ontology_frac is not None and ontology_tries_by_frac is not None:
            primary = ontology_tries_by_frac[cfg.ontology_frac]
        else:
            primary = ontology_trie
        secondary = None
    elif cfg.trie_mode == "hybrid":
        primary, secondary = local_trie, ontology_trie
    else:
        raise ValueError(f"Unknown trie_mode: {cfg.trie_mode}")

    text, _, grounded = generate_egcd_periodic(
        model, tokenizer, prompt, device, primary,
        max_new_tokens=mnt,
        n_entity_slots=cfg.n_entity_slots,
        free_slot_length=cfg.free_slot_length,
        max_entity_tokens=cfg.max_entity_tokens,
        ban_completed=True,
        soft_penalty=cfg.soft_penalty,
        secondary_trie_root=secondary,
    )
    egp = compute_egp(text, known_targets, all_proteins)
    t1 = compute_theorem1_bound(grounded, text, all_proteins, egp.get("egp"))
    names = [n for (_, _, n) in grounded]
    return {
        "drug": drug,
        "config": asdict(cfg),
        "text": text[:240],
        "n_grounded": len(grounded),
        "n_unique_grounded": len(set(n.lower() for n in names)),
        "grounded_entities": names,
        "egp": egp.get("egp"),
        "target_precision": egp.get("target_precision"),
        "theorem1": t1,
        "fluency": fluency_proxy(text),
    }


def aggregate_config(rows: List[dict]) -> dict:
    def _vals(key):
        return [r[key] for r in rows if r.get(key) is not None]

    egps = _vals("egp")
    tps = _vals("target_precision")
    gnd = _vals("n_grounded")
    uniq = _vals("n_unique_grounded")
    bounds = [r["theorem1"]["bound"] for r in rows if r.get("theorem1", {}).get("bound") is not None]
    aligned = [
        r["theorem1"]["egp_aligned"]
        for r in rows if r.get("theorem1", {}).get("egp_aligned") is not None
    ]
    arts = [1.0 if r["fluency"]["has_abstract_artifact"] else 0.0 for r in rows]
    lens = [float(r["fluency"]["n_chars"]) for r in rows]

    return {
        "n": len(rows),
        "egp_mean": mean(egps),
        "target_precision_mean": mean(tps),
        "grounded_mean": mean([float(x) for x in gnd]),
        "unique_grounded_mean": mean([float(x) for x in uniq]),
        "theorem1_bound_mean": mean(bounds),
        "theorem1_egp_aligned_mean": mean(aligned),
        "abstract_artifact_rate": mean(arts),
        "mean_n_chars": mean(lens),
    }


def run(args) -> None:
    kg_path = args.primekg_path
    if not os.path.isfile(kg_path):
        print(f"ERROR: kg not found: {kg_path}", file=sys.stderr)
        sys.exit(1)

    out_path = args.output
    if not os.path.isabs(out_path):
        out_path = os.path.join(_REPO_ROOT, out_path)
    summary_path = args.summary or out_path.replace(".jsonl", "_summary.json")
    if not os.path.isabs(summary_path):
        summary_path = os.path.join(_REPO_ROOT, summary_path)

    if args.overwrite and os.path.isfile(out_path):
        os.remove(out_path)
        print(f"Overwrite: removed {out_path}")

    print(f"Loading PrimeKG from {kg_path} ...")
    edges_df = load_drug_protein_edges(kg_path)
    drug_targets = load_drug_targets(kg_path, min_targets=args.min_targets)
    all_proteins = load_all_protein_names(edges_df)

    if args.drug_list:
        list_path = args.drug_list if os.path.isabs(args.drug_list) else os.path.join(_REPO_ROOT, args.drug_list)
        samples = load_drug_list(list_path).drugs[: args.n_drugs]
        print(f"Loaded {len(samples)} drugs from {list_path}")
    else:
        report = select_drugs_stratified(drug_targets, n_drugs=args.n_drugs, seed=args.seed)
        samples = report.drugs
        print(f"Stratified sample: {len(samples)} drugs")

    if args.preset == "paper":
        configs = paper_configs(max_entity_tokens=args.max_entity_tokens)
    elif args.preset == "extended":
        configs = extended_configs(max_entity_tokens=args.max_entity_tokens)
    else:
        configs = smoke_configs(max_entity_tokens=args.max_entity_tokens)

    # Optional filters
    if args.sweeps:
        keep = set(args.sweeps.split(","))
        configs = [c for c in configs if c.sweep in keep]

    print(f"Configs: {len(configs)}  (preset={args.preset})")
    for c in configs:
        print(f"  - {c.name}: K={c.n_entity_slots} free={c.free_slot_length} "
              f"trie={c.trie_mode} soft={c.soft_penalty}")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Loading {args.hf_model} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.hf_model).to(device)
    model.eval()

    print(f"Building ontology trie ({len(all_proteins)} proteins) ...")
    ontology_trie, _ = build_ontology_trie(all_proteins, tokenizer)

    # Prebuild subsampled ontology tries if needed
    ontology_tries_by_frac: Dict[float, object] = {}
    fracs = sorted({c.ontology_frac for c in configs if c.ontology_frac is not None})
    if fracs:
        import random as _random
        rng_ont = _random.Random(args.seed)
        proteins_sorted = sorted(all_proteins)
        for frac in fracs:
            if frac >= 1.0:
                ontology_tries_by_frac[frac] = ontology_trie
                continue
            k = max(1, int(len(proteins_sorted) * frac))
            subset = set(rng_ont.sample(proteins_sorted, k))
            print(f"  Ontology subsample frac={frac}: {len(subset)} proteins")
            ontology_tries_by_frac[frac], _ = build_ontology_trie(subset, tokenizer)

    # Resume: skip completed (config_name, drug) pairs
    done: Set[Tuple[str, str]] = set()
    if args.resume and os.path.isfile(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                done.add((rec["config"]["name"], rec["drug"]))
        print(f"Resume: {len(done)} records already done")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    t0 = time.time()
    n_written = 0

    for ci, cfg in enumerate(configs, 1):
        print(f"\n[{ci}/{len(configs)}] {cfg.name}")
        for si, sample in enumerate(samples, 1):
            drug = sample.drug if isinstance(sample, DrugSample) else sample["drug"]
            if (cfg.name, drug) in done:
                continue
            if drug not in drug_targets:
                continue
            try:
                rec = evaluate_config_on_drug(
                    cfg=cfg,
                    drug=drug,
                    known_targets=drug_targets[drug],
                    all_proteins=all_proteins,
                    ontology_trie=ontology_trie,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    ontology_tries_by_frac=ontology_tries_by_frac,
                )
                rec["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
                if si == 1 or si % args.progress_every == 0 or si == len(samples):
                    print(
                        f"  [{si}/{len(samples)}] {drug[:28]:<28} "
                        f"EGP={rec['egp']} Tgt={rec['target_precision']} "
                        f"uniq={rec['n_unique_grounded']} "
                        f"abs={'Y' if rec['fluency']['has_abstract_artifact'] else 'n'}"
                    )
            except Exception as exc:
                err = {
                    "drug": drug,
                    "config": asdict(cfg),
                    "error": str(exc),
                    "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(err, ensure_ascii=False) + "\n")
                print(f"  ERROR {drug}: {exc}", file=sys.stderr)

    elapsed = time.time() - t0

    # Aggregate from full file
    by_cfg: Dict[str, List[dict]] = {}
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec:
                continue
            by_cfg.setdefault(rec["config"]["name"], []).append(rec)

    table = []
    for cfg in configs:
        rows = by_cfg.get(cfg.name, [])
        agg = aggregate_config(rows)
        table.append({"config": asdict(cfg), **agg})

    summary = {
        "n_drugs": len(samples),
        "n_configs": len(configs),
        "n_records_written": n_written,
        "elapsed_sec": round(elapsed, 1),
        "preset": args.preset,
        "hf_model": args.hf_model,
        "seed": args.seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "output_jsonl": out_path,
        "results": table,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print tables by sweep
    print(f"\n{'='*78}")
    print(f"EGCD Ablation Complete: {n_written} new records in {elapsed:.1f}s")
    print(f"Summary → {summary_path}")
    print(f"{'='*78}")

    headers = (
        f"{'Config':<22} {'EGP':>6} {'TgtP':>6} {'Uniq':>5} "
        f"{'Bound':>6} {'Abs%':>5} {'Chars':>6}"
    )
    for sweep in (
        "schedule", "trie_mode", "soft",
        "ontology_size", "length", "entity_cap", "prompt",
    ):
        rows = [r for r in table if r["config"]["sweep"] == sweep]
        if not rows:
            continue
        print(f"\n--- {sweep} ---")
        print(headers)
        print("-" * len(headers))
        for r in rows:
            print(
                f"{r['config']['name']:<22} "
                f"{(r['egp_mean'] if r['egp_mean'] is not None else float('nan')):6.3f} "
                f"{(r['target_precision_mean'] if r['target_precision_mean'] is not None else float('nan')):6.3f} "
                f"{(r['unique_grounded_mean'] if r['unique_grounded_mean'] is not None else float('nan')):5.2f} "
                f"{(r['theorem1_bound_mean'] if r['theorem1_bound_mean'] is not None else float('nan')):6.3f} "
                f"{(r['abstract_artifact_rate'] if r['abstract_artifact_rate'] is not None else float('nan')):5.2f} "
                f"{(r['mean_n_chars'] if r['mean_n_chars'] is not None else float('nan')):6.0f}"
            )
    print()


def main() -> None:
    default_kg = os.path.join(_REPO_ROOT, "dataset", "primekg", "kg.csv")
    p = argparse.ArgumentParser(description="EGCD Week 7–8 ablations")
    p.add_argument("--primekg-path", default=default_kg)
    p.add_argument("--hf-model", default="microsoft/biogpt")
    p.add_argument("--n-drugs", type=int, default=50)
    p.add_argument("--min-targets", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=60)
    p.add_argument("--max-entity-tokens", type=int, default=8)
    p.add_argument("--preset", choices=("paper", "smoke", "extended"), default="paper")
    p.add_argument(
        "--sweeps",
        default=None,
        help="Comma subset of sweeps (default: all in preset)",
    )
    p.add_argument("--stratified", action="store_true", default=True)
    p.add_argument("--drug-list", default=None)
    p.add_argument("--output", default="results/egcd_ablation.jsonl")
    p.add_argument("--summary", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--progress-every", type=int, default=10)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
