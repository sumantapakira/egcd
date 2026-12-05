#!/usr/bin/env python3
"""
Bootstrap CIs and paired significance tests for EGCD JSONL results.

Usage:
  python scripts/egcd_stats.py \
      --input results/egcd_periodic_1000.jsonl \
      --output results/egcd_stats_1000.json \
      --n-bootstrap 5000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple


def load_rows(path: str) -> List[dict]:
    by: Dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if "error" in rec or "egcd_local" not in rec:
                continue
            by[rec["drug"]] = rec
    return list(by.values())


def get_metric(rec: dict, condition: str, path: List[str]) -> Optional[float]:
    cur = rec.get(condition)
    if cur is None:
        return None
    try:
        for k in path:
            cur = cur[k]
        if cur is None:
            return None
        return float(cur)
    except (KeyError, TypeError, ValueError):
        return None


def bootstrap_ci(
    vals: List[float], n_boot: int, seed: int, alpha: float = 0.05
) -> dict:
    if not vals:
        return {"n": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return {
        "n": n,
        "mean": round(sum(vals) / n, 4),
        "std": round(_std(vals), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "ci_level": 1 - alpha,
        "n_bootstrap": n_boot,
    }


def _std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def paired_diffs(
    rows: List[dict],
    cond_a: str,
    cond_b: str,
    path: List[str],
) -> List[float]:
    diffs = []
    for r in rows:
        a = get_metric(r, cond_a, path)
        b = get_metric(r, cond_b, path)
        if a is None or b is None:
            continue
        diffs.append(a - b)
    return diffs


def paired_t_test(diffs: List[float]) -> dict:
    """Two-sided paired t-test (H0: mean diff = 0)."""
    n = len(diffs)
    if n < 2:
        return {"n": n, "t": None, "p_approx": None, "mean_diff": None}
    mean_d = sum(diffs) / n
    sd = _std(diffs)
    if sd < 1e-12:
        return {
            "n": n,
            "t": float("inf") if abs(mean_d) > 0 else 0.0,
            "p_approx": 0.0 if abs(mean_d) > 0 else 1.0,
            "mean_diff": round(mean_d, 4),
        }
    t = mean_d / (sd / math.sqrt(n))
    # Normal approximation for large n (n=1000); fine for reporting
    # p ≈ 2 * (1 - Φ(|t|))
    p = 2.0 * (1.0 - _norm_cdf(abs(t)))
    return {
        "n": n,
        "t": round(t, 4),
        "p_approx": float(f"{p:.4e}"),
        "mean_diff": round(mean_d, 4),
        "note": "two-sided; normal approx to t for large n",
    }


def wilcoxon_signed_rank(diffs: List[float]) -> dict:
    """
    Approximate Wilcoxon signed-rank (two-sided) via normal approx.
    Zeros dropped; ties get average ranks.
    """
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n < 10:
        return {"n": n, "z": None, "p_approx": None, "note": "n too small"}
    abs_sorted = sorted(enumerate(nz), key=lambda iv: abs(iv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs(abs_sorted[j][1]) == abs(abs_sorted[i][1]):
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[abs_sorted[k][0]] = avg_rank
        i = j
    w_pos = sum(ranks[i] for i, d in enumerate(nz) if d > 0)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_pos - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    return {
        "n": n,
        "W_plus": round(w_pos, 2),
        "z": round(z, 4),
        "p_approx": float(f"{p:.4e}"),
        "note": "two-sided Wilcoxon signed-rank, normal approx",
    }


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/egcd_periodic_1000.jsonl")
    p.add_argument("--output", default="results/egcd_stats_1000.json")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    in_path = args.input if os.path.isabs(args.input) else os.path.join(repo, args.input)
    out_path = args.output if os.path.isabs(args.output) else os.path.join(repo, args.output)

    rows = load_rows(in_path)
    print(f"Loaded {len(rows)} drugs from {in_path}")

    metrics = {
        "egp": ["egp", "egp"],
        "target_precision": ["egp", "target_precision"],
        "n_unique_grounded": ["n_unique_grounded"],
    }
    conditions = ["unconstrained", "prefix_tcd", "egcd_local", "egcd_ontology"]

    report: dict = {
        "n_drugs": len(rows),
        "input": in_path,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap": {},
        "paired_tests": {},
    }

    for cond in conditions:
        report["bootstrap"][cond] = {}
        for mname, path in metrics.items():
            if mname == "n_unique_grounded" and cond not in ("egcd_local", "egcd_ontology"):
                continue
            vals = []
            for r in rows:
                if mname == "n_unique_grounded":
                    v = r.get(cond, {}).get("n_unique_grounded")
                    if v is not None:
                        vals.append(float(v))
                else:
                    v = get_metric(r, cond, path)
                    if v is not None:
                        vals.append(v)
            report["bootstrap"][cond][mname] = bootstrap_ci(
                vals, args.n_bootstrap, args.seed
            )

    # Paired: EGCD-local vs Prefix-TCD / unconstrained
    for other in ("prefix_tcd", "unconstrained"):
        key = f"egcd_local_minus_{other}"
        report["paired_tests"][key] = {}
        for mname, path in (("egp", ["egp", "egp"]),
                            ("target_precision", ["egp", "target_precision"])):
            diffs = paired_diffs(rows, "egcd_local", other, path)
            report["paired_tests"][key][mname] = {
                "bootstrap_ci_on_diff": bootstrap_ci(diffs, args.n_bootstrap, args.seed),
                "paired_t": paired_t_test(diffs),
                "wilcoxon": wilcoxon_signed_rank(diffs),
            }
        # unique grounded vs prefix (prefix ≈ 1)
        diffs_u = []
        for r in rows:
            a = r.get("egcd_local", {}).get("n_unique_grounded")
            if a is None:
                continue
            b = 1.0 if other == "prefix_tcd" else 0.0
            diffs_u.append(float(a) - b)
        report["paired_tests"][key]["n_unique_grounded"] = {
            "bootstrap_ci_on_diff": bootstrap_ci(diffs_u, args.n_bootstrap, args.seed),
            "paired_t": paired_t_test(diffs_u),
            "wilcoxon": wilcoxon_signed_rank(diffs_u),
        }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Wrote {out_path}")
    print("\nBootstrap 95% CI (EGP):")
    for cond in conditions:
        b = report["bootstrap"].get(cond, {}).get("egp")
        if b and b["mean"] is not None:
            print(f"  {cond:<16} {b['mean']:.4f}  [{b['ci_low']:.4f}, {b['ci_high']:.4f}]")
    print("\nPaired EGCD-local − Prefix-TCD (EGP):")
    pt = report["paired_tests"]["egcd_local_minus_prefix_tcd"]["egp"]
    print(f"  meanΔ={pt['paired_t']['mean_diff']}  t={pt['paired_t']['t']}  "
          f"p≈{pt['paired_t']['p_approx']}  Wilcoxon p≈{pt['wilcoxon']['p_approx']}")


if __name__ == "__main__":
    main()
