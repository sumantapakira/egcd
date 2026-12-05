#!/usr/bin/env python3
"""
Generate EGCD paper figures from saved result JSONs.

Figures:
  1. fig_egp_bar.pdf/.png       — EGP by condition (n=1000)
  2. fig_tgtprec_bar.pdf/.png   — Target precision by condition
  3. fig_ablation_schedule.pdf  — Uniq grounded vs K (schedule)
  4. fig_ablation_soft.pdf      — Soft-mask collapse
  5. fig_theorem1.pdf           — Bound vs EGP_aligned (scatter, n=1000)

Usage:
  python scripts/egcd_make_figures.py \
      --main results/egcd_periodic_1000_summary.json \
      --ablation results/egcd_ablation_50_summary.json \
      --theorem1 results/egcd_theorem1_1000.json \
      --outdir results/figures
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def save(fig, outdir: str, name: str):
    for ext in ("pdf", "png"):
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path)
        print(f"  → {path}")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_main_bars(main: dict, outdir: str, plt):
    agg = main["aggregate"]
    conditions = [
        ("Unconstrained", agg["unconstrained_egp_mean"], agg["unconstrained_target_precision_mean"]),
        ("Prefix-TCD", agg["prefix_tcd_egp_mean"], agg["prefix_tcd_target_precision_mean"]),
        ("EGCD-local", agg["egcd_local_egp_mean"], agg["egcd_local_target_precision_mean"]),
        ("EGCD-ontology", agg["egcd_ontology_egp_mean"], agg["egcd_ontology_target_precision_mean"]),
    ]
    labels = [c[0] for c in conditions]
    egp = [c[1] for c in conditions]
    tgt = [c[2] for c in conditions]
    x = range(len(labels))
    colors = ["#7a7a7a", "#4c78a8", "#f58518", "#54a24b"]

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x, egp, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Entity Grounding Precision")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"EGP on n={main['n_drugs']} PrimeKG drugs")
    for i, v in enumerate(egp):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    save(fig, outdir, "fig_egp_bar")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x, tgt, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Target Precision")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Target precision on n={main['n_drugs']} PrimeKG drugs")
    for i, v in enumerate(tgt):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    save(fig, outdir, "fig_tgtprec_bar")

    # Grounded entities
    gnd = [
        0.0,
        1.0,
        agg.get("egcd_local_avg_unique_grounded") or agg.get("egcd_local_avg_grounded_entities"),
        agg.get("egcd_ontology_avg_grounded_entities"),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(x, gnd, color=colors, edgecolor="black", linewidth=0.4)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Unique grounded entities")
    ax.set_title("Multi-entity grounding")
    for i, v in enumerate(gnd):
        ax.text(i, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    save(fig, outdir, "fig_grounded_bar")


def fig_schedule(ablation: dict, outdir: str, plt):
    rows = [
        r for r in ablation["results"]
        if r["config"]["sweep"] == "schedule" and r["config"]["trie_mode"] == "local"
    ]
    # Group by K, pick free=6 when available else first
    by_k = {}
    for r in rows:
        k = r["config"]["n_entity_slots"]
        free = r["config"]["free_slot_length"]
        by_k.setdefault(k, []).append((free, r))

    # Plot EGP and Abs% vs free for K=4; and uniq vs K at free=6
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))

    # Left: uniq vs K (free=6)
    ks, uniqs, egps = [], [], []
    for k in sorted(by_k):
        match = [r for free, r in by_k[k] if free == 6]
        if not match:
            match = [by_k[k][0][1]]
        r = match[0]
        ks.append(k)
        uniqs.append(r["unique_grounded_mean"])
        egps.append(r["egp_mean"])
    axes[0].plot(ks, uniqs, "o-", color="#f58518", label="Unique grounded")
    axes[0].plot(ks, egps, "s--", color="#4c78a8", label="EGP")
    axes[0].set_xlabel("K (entity slots)")
    axes[0].set_ylabel("Score")
    axes[0].set_xticks(ks)
    axes[0].set_ylim(0, 4.2)
    axes[0].set_title("Schedule: free=6")
    axes[0].legend(frameon=False, fontsize=9)

    # Right: Abs% vs free for K=4
    k4 = sorted(by_k.get(4, []), key=lambda x: x[0])
    frees = [f for f, _ in k4]
    abs_rates = [r["abstract_artifact_rate"] for _, r in k4]
    egp4 = [r["egp_mean"] for _, r in k4]
    axes[1].bar([str(f) for f in frees], abs_rates, color="#e45756", label="Abs%")
    ax2 = axes[1].twinx()
    ax2.plot([str(f) for f in frees], egp4, "o-", color="#4c78a8", label="EGP")
    axes[1].set_xlabel("free slot length")
    axes[1].set_ylabel("ABSTRACT artifact rate")
    ax2.set_ylabel("EGP")
    ax2.set_ylim(0.8, 1.05)
    axes[1].set_title("K=4: fluency vs free length")
    save(fig, outdir, "fig_ablation_schedule")


def fig_soft(ablation: dict, outdir: str, plt):
    rows = [r for r in ablation["results"] if r["config"]["sweep"] == "soft"]
    labels, uniqs, egps = [], [], []
    for r in rows:
        pen = r["config"]["soft_penalty"]
        labels.append("hard" if pen is None else f"λ={int(pen)}")
        uniqs.append(r["unique_grounded_mean"] or 0)
        egps.append(r["egp_mean"] or 0)
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    w = 0.35
    ax.bar([i - w / 2 for i in x], egps, width=w, color="#4c78a8", label="EGP",
           edgecolor="black", linewidth=0.3)
    ax.bar([i + w / 2 for i in x], [u / 4 for u in uniqs], width=w, color="#f58518",
           label="Uniq/4", edgecolor="black", linewidth=0.3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score (uniq scaled by /4)")
    # Title above axes; legend directly under title (outside data area).
    ax.text(
        0.5, 1.22, "Soft mask ablation (local, K=4, free=6)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=12,
    )
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        borderaxespad=0.0,
        ncol=2,
        handlelength=1.0,
        columnspacing=0.9,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.78, bottom=0.12)
    save(fig, outdir, "fig_ablation_soft")


def fig_theorem1(t1: dict, outdir: str, plt):
    drugs = t1.get("per_drug") or []
    bounds = [d["bound"] for d in drugs if d.get("bound") is not None]
    aligned = [d["egp_aligned"] for d in drugs if d.get("egp_aligned") is not None]
    # paired
    pairs = [
        (d["bound"], d["egp_aligned"])
        for d in drugs
        if d.get("bound") is not None and d.get("egp_aligned") is not None
    ]
    if not pairs:
        print("  (skip theorem1 figure: no pairs)")
        return
    b, a = zip(*pairs)
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.scatter(b, a, s=12, alpha=0.35, c="#4c78a8", edgecolors="none")
    ax.plot([0, 1], [0, 1], "--", color="#333", linewidth=1, label="EGP = bound")
    ax.set_xlabel(r"Theorem 1 bound $K/(K+M)$")
    ax.set_ylabel(r"EGP$_{\mathrm{aligned}}$")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_aspect("equal")
    ax.set_title(f"Theorem 1 check (n={len(pairs)})")
    ax.legend(frameon=False, loc="lower right")
    th = t1.get("theorem") or {}
    ax.text(
        0.05, 0.95,
        f"aligned≥bound: {th.get('egp_aligned_ge_bound_rate')}\n"
        f"mean bound: {th.get('bound_mean')}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="#ccc"),
    )
    save(fig, outdir, "fig_theorem1")


def fig_cross_model(scale: dict, outdir: str, plt):
    """Grouped bars: EGP / TgtPrec / Abs% across 7B--8B models."""
    import numpy as np

    label_map = {
        "biomistral": "BioMistral-7B",
        "meditron": "Meditron-7B",
        "llama3-8b": "Llama-3-8B",
    }
    models = []
    for m in scale.get("models", []):
        if m["name"] in label_map:
            models.append((label_map[m["name"]], m["aggregate"]))
    if not models:
        print("  (skip cross-model fig: no scale models)")
        return

    names = [n for n, _ in models]
    x = np.arange(len(names))
    width = 0.2
    colors = {
        "unc": "#9e9e9e",
        "tcd": "#4c78a8",
        "egcd": "#f58518",
        "rerank": "#54a24b",
    }

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7))

    def _title_and_legend(ax, title: str, ncol: int = 2):
        """Title above axes; legend directly under title (outside data area)."""
        ax.text(
            0.5, 1.30, title,
            transform=ax.transAxes, ha="center", va="bottom", fontsize=11,
        )
        ax.legend(
            frameon=False,
            fontsize=7.5,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.02),
            borderaxespad=0.0,
            ncol=ncol,
            handlelength=1.0,
            columnspacing=0.7,
            handletextpad=0.4,
        )

    # (a) EGP
    ax = axes[0]
    series = [
        ("Unc.", "unconstrained_egp", colors["unc"]),
        ("Prefix-TCD", "prefix_tcd_egp", colors["tcd"]),
        ("EGCD", "egcd_egp", colors["egcd"]),
        ("+rerank", "egcd_rerank_egp", colors["rerank"]),
    ]
    for i, (lab, key, col) in enumerate(series):
        vals = [a.get(key) for _, a in models]
        ax.bar(x + (i - 1.5) * width, vals, width, label=lab, color=col,
               edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("EGP")
    ax.set_ylim(0, 1.05)
    _title_and_legend(ax, "(a) Entity Grounding Precision", ncol=2)

    # (b) Target precision (constrained conditions only)
    ax = axes[1]
    series = [
        ("Prefix-TCD", "prefix_tcd_tgt", colors["tcd"]),
        ("EGCD", "egcd_tgt", colors["egcd"]),
        ("+rerank", "egcd_rerank_tgt", colors["rerank"]),
    ]
    for i, (lab, key, col) in enumerate(series):
        vals = [a.get(key) for _, a in models]
        ax.bar(x + (i - 1) * width, vals, width, label=lab, color=col,
               edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Target precision")
    ax.set_ylim(0, 1.05)
    _title_and_legend(ax, "(b) Target precision", ncol=3)

    # (c) Abs% — include BioGPT EGCD reference as dashed line annotation
    ax = axes[2]
    series = [
        ("EGCD", "egcd_abs", colors["egcd"]),
        ("+rerank", "egcd_rerank_abs", colors["rerank"]),
    ]
    for i, (lab, key, col) in enumerate(series):
        vals = [a.get(key, 0.0) for _, a in models]
        ax.bar(x + (i - 0.5) * width, vals, width, label=lab, color=col,
               edgecolor="black", linewidth=0.3)
    ax.axhline(0.75, color="#c44e52", linestyle="--", linewidth=1.0, label="BioGPT EGCD")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylabel("Abs%")
    ax.set_ylim(0, 0.85)
    _title_and_legend(ax, "(c) Artifact rate (Abs%)", ncol=2)

    fig.suptitle(
        f"Cross-model listing transfer (n={scale.get('n_drugs', 100)}, seed 42)",
        y=0.98, fontsize=12,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.72, bottom=0.18, wspace=0.28)
    save(fig, outdir, "fig_cross_model")


def fig_task_models(outdir: str, plt, repo: str):
    """MoA EGP and DDI STR across BioGPT / BioMistral / Llama-3."""
    import numpy as np

    def _load(path):
        p = os.path.join(repo, path)
        if not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    moa_rows = [
        ("BioGPT", _load("results/egcd_moa_500_summary.json"), "moa_egcd", "moa_unc"),
        ("BioMistral", _load("results/egcd_moa_biomistral_50_summary.json"), "moa_egcd", "moa_unc"),
        ("Llama-3", _load("results/egcd_moa_llama3_50_summary.json"), "moa_egcd", "moa_unc"),
    ]
    ddi_rows = [
        ("BioGPT", _load("results/egcd_ddi_500_summary.json")),
        ("BioMistral", _load("results/egcd_ddi_biomistral_50_summary.json")),
        ("Llama-3", _load("results/egcd_ddi_llama3_50_summary.json")),
    ]
    if any(m is None for _, m, *_ in moa_rows) or any(d is None for _, d in ddi_rows):
        print("  (skip task-model fig: missing MoA/DDI summaries)")
        return

    names = [n for n, *_ in moa_rows]
    x = np.arange(len(names))
    width = 0.32

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))

    ax = axes[0]
    egcd = [m["aggregate"]["moa_egcd"]["egp"] for _, m, *_ in moa_rows]
    unc = [m["aggregate"]["moa_unc"]["egp"] for _, m, *_ in moa_rows]
    ax.bar(x - width / 2, unc, width, label="MoA unc.", color="#9e9e9e",
           edgecolor="black", linewidth=0.3)
    ax.bar(x + width / 2, egcd, width, label="MoA EGCD", color="#f58518",
           edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("EGP")
    ax.set_ylim(0, 1.05)
    # Manual title + legend stack: title on top, legend directly under it,
    # both above the axes frame (outside the data area).
    ax.text(
        0.5, 1.28, "(a) MoA Entity Grounding Precision",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=11,
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        borderaxespad=0.0,
        ncol=2,
        handlelength=1.0,
        columnspacing=0.9,
    )
    for i, v in enumerate(egcd):
        ax.text(i + width / 2, v - 0.06, f"{v:.2f}", ha="center", va="top",
                fontsize=8, color="white", fontweight="bold")

    ax = axes[1]
    str_egcd = [d["aggregate"]["egcd_str"] for _, d in ddi_rows]
    str_unc = [d["aggregate"]["unc_str_proxy"] for _, d in ddi_rows]

    ax.bar(x - width / 2, str_unc, width, label="DDI unc.", color="#9e9e9e",
           edgecolor="black", linewidth=0.3)
    ax.bar(x + width / 2, str_egcd, width, label="DDI EGCD", color="#54a24b",
           edgecolor="black", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Shared Target Recall")
    ax.set_ylim(0, 0.55)
    ax.text(
        0.5, 1.28, "(b) DDI Shared Target Recall",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=11,
    )
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        borderaxespad=0.0,
        ncol=2,
        handlelength=1.0,
        columnspacing=0.9,
    )
    for i, v in enumerate(str_egcd):
        ax.text(i + width / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)

    fig.suptitle("Task transfer across models (MoA / DDI)", y=0.98, fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.14, wspace=0.28)
    save(fig, outdir, "fig_task_models")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--main", default="results/egcd_periodic_1000_summary.json")
    p.add_argument("--ablation", default="results/egcd_ablation_50_summary.json")
    p.add_argument("--theorem1", default="results/egcd_theorem1_1000.json")
    p.add_argument("--scale", default="results/scale_summary_merged.json")
    p.add_argument("--outdir", default="results/figures")
    args = p.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    def resolve(path):
        return path if os.path.isabs(path) else os.path.join(repo, path)

    outdir = resolve(args.outdir)
    os.makedirs(outdir, exist_ok=True)
    plt = _setup_mpl()

    print("Generating figures ...")
    with open(resolve(args.main), encoding="utf-8") as f:
        main_sum = json.load(f)
    fig_main_bars(main_sum, outdir, plt)

    if os.path.isfile(resolve(args.ablation)):
        with open(resolve(args.ablation), encoding="utf-8") as f:
            abl = json.load(f)
        fig_schedule(abl, outdir, plt)
        fig_soft(abl, outdir, plt)
    else:
        print(f"  (skip ablation figs: missing {args.ablation})")

    if os.path.isfile(resolve(args.theorem1)):
        with open(resolve(args.theorem1), encoding="utf-8") as f:
            t1 = json.load(f)
        fig_theorem1(t1, outdir, plt)
    else:
        print(f"  (skip theorem1 fig: missing {args.theorem1})")

    if os.path.isfile(resolve(args.scale)):
        with open(resolve(args.scale), encoding="utf-8") as f:
            scale = json.load(f)
        fig_cross_model(scale, outdir, plt)
    else:
        print(f"  (skip cross-model fig: missing {args.scale})")

    fig_task_models(outdir, plt, repo)

    # Copy PDFs next to the paper includes (scripts/figures and ICLR tree).
    import shutil
    for dest in (
        os.path.join(repo, "scripts", "figures"),
        os.path.join(repo, "paper", "iclr2027", "figures"),
    ):
        os.makedirs(dest, exist_ok=True)
        for name in os.listdir(outdir):
            if name.endswith(".pdf"):
                shutil.copy2(os.path.join(outdir, name), os.path.join(dest, name))
        print(f"  copied PDFs → {dest}")

    print(f"Done → {outdir}")


if __name__ == "__main__":
    main()
