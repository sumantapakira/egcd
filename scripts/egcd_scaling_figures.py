#!/usr/bin/env python3
"""
Scaling figures from existing results (no new generation):
  (a) EGP vs K from ablation summary
  (b) EGP vs local neighbourhood size from n=1000 JSONL
  (c) Cohen's d for EGCD vs Prefix-TCD / unconstrained

Usage:
  python scripts/egcd_scaling_figures.py \
      --ablation results/egcd_ablation_50_summary.json \
      --main results/egcd_periodic_1000.jsonl \
      --outdir results/figures
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def cohens_d_paired(a: List[float], b: List[float]) -> Optional[float]:
    """Paired Cohen's d = mean(diff) / std(diff)."""
    if len(a) != len(b) or not a:
        return None
    diffs = [x - y for x, y in zip(a, b)]
    m = mean(diffs)
    if len(diffs) < 2:
        return None
    var = sum((d - m) ** 2 for d in diffs) / (len(diffs) - 1)
    sd = math.sqrt(var)
    if sd < 1e-12:
        return 0.0
    return round(m / sd, 4)


def load_ablation_egp_by_k(path: str) -> Dict[int, float]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    by_k: Dict[int, List[float]] = defaultdict(list)
    for row in data.get("results", []):
        cfg = row.get("config") or {}
        if cfg.get("sweep") != "schedule":
            continue
        k = cfg.get("n_entity_slots")
        egp = row.get("egp_mean")
        if k is not None and egp is not None:
            by_k[int(k)].append(float(egp))
    return {k: round(mean(vs), 4) for k, vs in sorted(by_k.items())}


def neighbourhood_bins(path: str) -> List[dict]:
    bins = [
        ("3-5", 3, 5),
        ("6-10", 6, 10),
        ("11-30", 11, 30),
        ("31-100", 31, 100),
        ("101+", 101, 10**9),
    ]
    bucket: Dict[str, List[float]] = {b[0]: [] for b in bins}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "egcd_local" not in rec:
                continue
            n = rec.get("n_targets") or len(rec.get("known_targets") or [])
            egp = (rec["egcd_local"].get("egp") or {}).get("egp")
            if egp is None or not n:
                continue
            for name, lo, hi in bins:
                if lo <= int(n) <= hi:
                    bucket[name].append(float(egp))
                    break
    out = []
    for name, lo, hi in bins:
        xs = bucket[name]
        out.append({
            "bin": name,
            "n": len(xs),
            "egp_mean": round(mean(xs), 4) if xs else None,
        })
    return out


def paired_metrics(path: str) -> dict:
    egcd_egp, tcd_egp, unc_egp = [], [], []
    egcd_tp, tcd_tp = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "egcd_local" not in rec or "prefix_tcd" not in rec:
                continue
            e = (rec["egcd_local"].get("egp") or {}).get("egp")
            t = (rec["prefix_tcd"].get("egp") or {}).get("egp")
            u = (rec.get("unconstrained") or {}).get("egp") or {}
            u = u.get("egp") if isinstance(u, dict) else None
            if e is not None and t is not None:
                egcd_egp.append(float(e))
                tcd_egp.append(float(t))
            if e is not None and u is not None:
                unc_egp.append(float(u))
                # align lengths carefully
            et = (rec["egcd_local"].get("egp") or {}).get("target_precision")
            tt = (rec["prefix_tcd"].get("egp") or {}).get("target_precision")
            if et is not None and tt is not None:
                egcd_tp.append(float(et))
                tcd_tp.append(float(tt))

    # rebuild unc paired properly
    egcd_u, unc_u = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            e = (rec.get("egcd_local") or {}).get("egp") or {}
            u = (rec.get("unconstrained") or {}).get("egp") or {}
            if e.get("egp") is not None and u.get("egp") is not None:
                egcd_u.append(float(e["egp"]))
                unc_u.append(float(u["egp"]))

    return {
        "egcd_minus_prefix_tcd_egp_d": cohens_d_paired(egcd_egp, tcd_egp),
        "egcd_minus_unc_egp_d": cohens_d_paired(egcd_u, unc_u),
        "egcd_minus_prefix_tcd_tgt_d": cohens_d_paired(egcd_tp, tcd_tp),
        "n_egp_vs_tcd": len(egcd_egp),
        "n_egp_vs_unc": len(egcd_u),
    }


def try_plot(outdir: str, egp_by_k: dict, neigh: list) -> List[str]:
    paths = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return paths

    # EGP vs K
    if egp_by_k:
        xs = list(egp_by_k.keys())
        ys = [egp_by_k[k] for k in xs]
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.plot(xs, ys, marker="o")
        ax.set_xlabel("Entity slots $K$")
        ax.set_ylabel("Mean EGP")
        ax.set_title("EGP vs schedule $K$ (ablation)")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3)
        p = os.path.join(outdir, "fig_egp_vs_k.pdf")
        fig.tight_layout()
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)

    # neighbourhood
    labels = [r["bin"] for r in neigh if r["egp_mean"] is not None]
    vals = [r["egp_mean"] for r in neigh if r["egp_mean"] is not None]
    if labels:
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        ax.bar(labels, vals, color="#4C72B0")
        ax.set_xlabel("Local neighbourhood size $|N(d)|$")
        ax.set_ylabel("Mean EGCD EGP")
        ax.set_ylim(0.9, 1.01)
        ax.set_title("EGP vs drug neighbourhood size ($n{=}1000$)")
        fig.tight_layout()
        p = os.path.join(outdir, "fig_egp_vs_neighbourhood.pdf")
        fig.savefig(p)
        plt.close(fig)
        paths.append(p)
    return paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ablation", default="results/egcd_ablation_50_summary.json")
    p.add_argument("--main", default="results/egcd_periodic_1000.jsonl")
    p.add_argument("--outdir", default="results/figures")
    p.add_argument("--stats-out", default="results/egcd_effect_sizes_1000.json")
    args = p.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    abl = args.ablation if os.path.isabs(args.ablation) else os.path.join(repo, args.ablation)
    main_p = args.main if os.path.isabs(args.main) else os.path.join(repo, args.main)
    outdir = args.outdir if os.path.isabs(args.outdir) else os.path.join(repo, args.outdir)
    stats_out = args.stats_out if os.path.isabs(args.stats_out) else os.path.join(repo, args.stats_out)
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(repo, "scripts", "figures"), exist_ok=True)

    egp_by_k = load_ablation_egp_by_k(abl) if os.path.isfile(abl) else {}
    neigh = neighbourhood_bins(main_p) if os.path.isfile(main_p) else []
    effects = paired_metrics(main_p) if os.path.isfile(main_p) else {}

    summary = {
        "egp_by_k": egp_by_k,
        "egp_by_neighbourhood": neigh,
        "effect_sizes": effects,
    }
    with open(stats_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    paths = try_plot(outdir, egp_by_k, neigh)
    # copy into scripts/figures for paper includes
    import shutil
    for dest_rel in ("scripts/figures", "paper/iclr2027/figures"):
        dest = os.path.join(repo, dest_rel)
        os.makedirs(dest, exist_ok=True)
        for pth in paths:
            shutil.copy(pth, os.path.join(dest, os.path.basename(pth)))

    print(json.dumps(summary, indent=2))
    print("Figures:", paths)
    print("Wrote", stats_out)


if __name__ == "__main__":
    main()
