#!/usr/bin/env python3
"""Check the printed paper numbers against the logged result files.

Each check is (log value, printed value, decimal places). A percent printed
as an integer, such as Abs% = 41, is compared with round(rate * 100).

  python3 scripts/validate_paper.py
"""

from __future__ import annotations

import json
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(_ROOT, "results")

_failures = []


def load(name: str) -> dict:
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def check(label: str, got, printed, digits: int) -> None:
    if got is None:
        _failures.append(f"{label}: log value is missing")
        print(f"FAIL  {label}: missing")
        return
    tol = 0.5 * (10 ** (-digits)) + 1e-9
    ok = abs(float(got) - float(printed)) <= tol
    mark = "ok  " if ok else "FAIL"
    print(f"{mark}  {label}: log {got}  paper {printed}")
    if not ok:
        _failures.append(f"{label}: log {got} vs paper {printed}")


def check_pct(label: str, rate, printed_percent: int) -> None:
    got = round(float(rate) * 100)
    ok = got == int(printed_percent)
    mark = "ok  " if ok else "FAIL"
    print(f"{mark}  {label}: log {rate} -> {got}%  paper {printed_percent}%")
    if not ok:
        _failures.append(f"{label}: {got}% vs paper {printed_percent}%")


def ablation_row(summary: dict, name: str) -> dict:
    for row in summary["results"]:
        if row["config"]["name"] == name:
            return row
    raise KeyError(name)


def main() -> None:
    main_sum = load("egcd_periodic_500_summary.json")["aggregate"]
    print("Table main (n=500)")
    check("unconstrained EGP", main_sum["unconstrained_egp_mean"], 0.695, 3)
    check("unconstrained target precision", main_sum["unconstrained_target_precision_mean"], 0.022, 3)
    check("Prefix-TCD EGP", main_sum["prefix_tcd_egp_mean"], 0.916, 3)
    check("Prefix-TCD target precision", main_sum["prefix_tcd_target_precision_mean"], 0.857, 3)
    check("EGCD-local EGP", main_sum["egcd_local_egp_mean"], 0.983, 3)
    check("EGCD-local target precision", main_sum["egcd_local_target_precision_mean"], 0.887, 3)
    check("EGCD-local unique", main_sum["egcd_local_avg_unique_grounded"], 3.81, 2)
    check("EGCD-ontology EGP", main_sum["egcd_ontology_egp_mean"], 0.946, 3)
    check("EGCD-ontology target precision", main_sum["egcd_ontology_target_precision_mean"], 0.005, 3)
    check("EGCD-ontology unique", main_sum["egcd_ontology_avg_grounded_entities"], 3.89, 2)
    check("bound K/(K+M)", main_sum["theorem1_bound_mean"], 0.774, 3)
    check("mean K", main_sum["theorem1_K_mean"], 3.81, 2)
    check("mean M", main_sum["theorem1_M_mean"], 1.35, 2)
    check("aligned >= bound rate", main_sum["theorem1_egp_aligned_ge_bound_rate"], 1.0, 2)

    stats = load("egcd_stats_500.json")
    b = stats["bootstrap"]
    print("\nBootstrap intervals")
    check("unconstrained EGP CI low", b["unconstrained"]["egp"]["ci_low"], 0.640, 3)
    check("unconstrained EGP CI high", b["unconstrained"]["egp"]["ci_high"], 0.749, 3)
    check("Prefix-TCD EGP CI low", b["prefix_tcd"]["egp"]["ci_low"], 0.899, 3)
    check("Prefix-TCD EGP CI high", b["prefix_tcd"]["egp"]["ci_high"], 0.932, 3)
    check("EGCD-local EGP CI low", b["egcd_local"]["egp"]["ci_low"], 0.976, 3)
    check("EGCD-local EGP CI high", b["egcd_local"]["egp"]["ci_high"], 0.989, 3)
    check("unique CI low", b["egcd_local"]["n_unique_grounded"]["ci_low"], 3.77, 2)
    check("unique CI high", b["egcd_local"]["n_unique_grounded"]["ci_high"], 3.84, 2)
    paired = stats["paired_tests"]["egcd_local_minus_prefix_tcd"]["egp"]
    check("EGP delta", paired["paired_t"]["mean_diff"], 0.067, 3)
    check("paired t", paired["paired_t"]["t"], 8.11, 2)
    check("delta CI low", paired["bootstrap_ci_on_diff"]["ci_low"], 0.051, 3)
    check("delta CI high", paired["bootstrap_ci_on_diff"]["ci_high"], 0.083, 3)
    check("paired n", paired["paired_t"]["n"], 497, 0)
    tgt = stats["paired_tests"]["egcd_local_minus_prefix_tcd"]["target_precision"]["paired_t"]
    check("target-precision delta", tgt["mean_diff"], 0.030, 3)
    check("target-precision t", tgt["t"], 2.31, 2)

    ccs = load("egcd_periodic_500_ccs_summary.json")["aggregate"]
    print("\nCCS")
    check("Jaccard | ref in full", ccs["ccs_jaccard_distance_given_ref_in_full"], 0.384, 3)
    check("ref in full rate", ccs["ccs_ref_in_full_rate"], 0.486, 3)
    check("disappearance rate", ccs["ccs_ref_disappeared_rate"], 1.0, 3)

    base = load("egcd_baselines_500_summary.json")["aggregate"]
    print("\nBaselines")
    check("beam EGP", base["beam_egp_mean"], 0.879, 3)
    check("beam target precision", base["beam_target_precision_mean"], 0.019, 3)
    check("constrained beam EGP", base["constrained_beam_egp_mean"], 0.822, 3)
    check("constrained beam target precision", base["constrained_beam_target_precision_mean"], 0.436, 3)
    check("DFA-first EGP", base["dfa_first_entity_egp_mean"], 0.916, 3)

    post = load("egcd_posthoc_500_summary.json")["aggregate"]
    print("\nPost-hoc")
    check("filter EGP", post["posthoc_filter_egp"], 0.690, 3)
    check("replace target precision", post["posthoc_replace_tgt"], 0.034, 3)
    check("unconstrained Abs", post["unconstrained_abs"], 0.02, 2)

    art = load("egcd_artifact_mitigation_500_summary.json")["aggregate"]
    print("\nArtifact mitigation")
    for key, label, egp, tgt, uniq, abs_rate in (
        ("default", "default", 0.982, 0.886, 3.81, 0.71),
        ("cleanup", "cleanup", 0.981, 0.935, 3.81, 0.20),
        ("free4", "free=4", 0.989, 0.941, 3.84, 0.16),
        ("rerank", "rerank", 0.977, 0.945, 3.53, 0.00),
        ("adaptive", "adaptive", 0.984, 0.956, 2.00, 0.00),
    ):
        row = art[key]
        check(f"{label} EGP", row["egp_mean"], egp, 3)
        check(f"{label} target precision", row["tgt_mean"], tgt, 3)
        check(f"{label} unique", row["uniq_mean"], uniq, 2)
        check(f"{label} Abs", row["abs_rate"], abs_rate, 2)

    sched = load("egcd_ablation_500_summary.json")
    print("\nSchedule ablation")
    for name, egp, tgt, uniq, pct in (
        ("sched_K1_free6", 0.916, 0.857, 1.00, 0),
        ("sched_K2_free4", 0.984, 0.954, 2.00, 0),
        ("sched_K2_free6", 0.971, 0.929, 2.00, 0),
        ("sched_K2_free8", 0.962, 0.887, 2.00, 10),
        ("sched_K4_free4", 0.989, 0.935, 3.84, 12),
        ("sched_K4_free6", 0.982, 0.886, 3.81, 41),
        ("sched_K4_free8", 0.939, 0.838, 3.79, 51),
    ):
        row = ablation_row(sched, name)
        check(f"{name} EGP", row["egp_mean"], egp, 3)
        check(f"{name} target precision", row["target_precision_mean"], tgt, 3)
        check(f"{name} unique", row["unique_grounded_mean"], uniq, 2)
        check_pct(f"{name} Abs", row["abstract_artifact_rate"], pct)

    ext = load("egcd_ablation_extended_500_summary.json")
    print("\nExtended ablation")
    for name, egp, tgt, uniq, pct in (
        ("onto_frac25", 0.977, 0.004, 3.98, 39),
        ("onto_frac50", 0.959, 0.003, 3.89, 29),
        ("onto_frac100", 0.946, 0.005, 3.89, 37),
        ("len_40", 0.982, 0.887, 3.81, 41),
        ("entcap_2", 0.838, 0.408, 0.45, 14),
        ("prompt_short", 0.980, 0.832, 3.85, 30),
        ("prompt_clinical", 0.975, 0.867, 3.76, 39),
    ):
        row = ablation_row(ext, name)
        check(f"{name} EGP", row["egp_mean"], egp, 3)
        check(f"{name} target precision", row["target_precision_mean"], tgt, 3)
        check(f"{name} unique", row["unique_grounded_mean"], uniq, 2)
        check_pct(f"{name} Abs", row["abstract_artifact_rate"], pct)

    sampling = {r["config"]["name"]: r for r in load("egcd_sampling_500.json")["results"]}
    print("\nSampling")
    for name, egp, tgt, uniq, abs_rate in (
        ("greedy", 0.982, 0.886, 3.81, 0.71),
        ("temp0.7", 0.978, 0.906, 3.79, 0.50),
        ("topp0.9", 0.969, 0.892, 3.79, 0.35),
        ("temp0.7_topp0.9", 0.976, 0.889, 3.82, 0.57),
    ):
        row = sampling[name]
        check(f"{name} EGP", row["egp_mean"], egp, 3)
        check(f"{name} target precision", row["tgt_mean"], tgt, 3)
        check(f"{name} unique", row["uniq_mean"], uniq, 2)
        check(f"{name} Abs", row["abs_rate"], abs_rate, 2)

    print("\nMoA / DDI")
    moa = load("egcd_moa_500_summary.json")["aggregate"]
    check("BioGPT MoA EGP", moa["moa_egcd"]["egp"], 0.954, 3)
    check("BioGPT MoA target precision", moa["moa_egcd"]["tgt"], 0.826, 3)
    check("BioGPT MoA RMR", moa["moa_egcd"]["rmr"], 0.076, 3)
    check("BioGPT listing RMR", moa["list_egcd"]["rmr"], 0.188, 3)
    bm = load("egcd_moa_biomistral_50_summary.json")["aggregate"]
    check("BioMistral MoA EGP", bm["moa_egcd"]["egp"], 0.995, 3)
    check("BioMistral MoA Abs", bm["moa_egcd"]["abs"], 0.04, 2)
    ll = load("egcd_moa_llama3_50_summary.json")["aggregate"]
    check("Llama-3 MoA EGP", ll["moa_egcd"]["egp"], 0.935, 3)
    check("Llama-3 MoA RMR", ll["moa_egcd"]["rmr"], 0.133, 3)
    ddi = load("egcd_ddi_500_summary.json")["aggregate"]
    check("BioGPT DDI EGP", ddi["egcd_egp"], 0.981, 3)
    check("BioGPT DDI STR", ddi["egcd_str"], 0.226, 3)
    check("BioGPT DDI mean shared", ddi["mean_n_shared"], 2.0, 1)
    check("BioGPT DDI |V|", ddi["mean_union_size"], 21, 0)
    check("BioGPT DDI RMR", ddi["egcd_rmr"], 0.061, 3)

    print("\nDrugBank and ontology drop")
    db = load("egcd_drugbank_decode_500_free6_summary.json")["aggregate"]
    check("DrugBank EGCD EGP", db["egcd_local_egp_mean"], 0.985, 3)
    check("DrugBank EGCD target precision", db["egcd_local_target_precision_mean"], 0.802, 3)
    check("DrugBank Prefix-TCD EGP", db["prefix_tcd_egp_mean"], 0.954, 3)
    check("DrugBank Prefix-TCD target precision", db["prefix_tcd_target_precision_mean"], 0.911, 3)
    check("DrugBank unique", db["egcd_local_avg_unique_grounded"], 3.72, 2)
    check("DrugBank aligned rate", db["theorem1_egp_aligned_ge_bound_rate"], 1.0, 2)
    drop = load("egcd_ontology_robust_500_summary.json")["aggregate"]
    check("drop 0% EGP", drop["0.0"]["egp_vs_kept"], 0.982, 3)
    check("drop 20% target precision", drop["0.2"]["tgt_vs_full"], 0.871, 3)
    check("drop 20% |V|", drop["0.2"]["mean_n_kept"], 12.2, 1)

    print("\nCross-model n=100")
    by_name = {m["name"]: m["aggregate"] for m in load("scale_summary_merged.json")["models"]}
    check("BioMistral EGCD EGP", by_name["biomistral"]["egcd_egp"], 0.986, 3)
    check("Meditron EGCD EGP", by_name["meditron"]["egcd_egp"], 0.975, 3)
    check("Llama-3 EGCD target precision", by_name["llama3-8b"]["egcd_tgt"], 0.896, 3)
    check("Llama-3 rerank EGP", by_name["llama3-8b"]["egcd_rerank_egp"], 0.980, 3)
    pilot = load("multi_model/egcd_biogpt_summary.json")["aggregate"]
    check("BioGPT n=20 EGP", pilot["egcd_local_egp_mean"], 0.983, 3)
    check("BioGPT n=20 target precision", pilot["egcd_local_target_precision_mean"], 0.880, 3)
    gpt2 = load("multi_model/egcd_gpt2_summary.json")["aggregate"]
    check("GPT-2 EGP", gpt2["egcd_local_egp_mean"], 1.000, 3)
    check("GPT-2 target precision", gpt2["egcd_local_target_precision_mean"], 0.914, 3)

    print()
    if _failures:
        print(f"{len(_failures)} check(s) failed")
        sys.exit(1)
    print("All printed table cells match the logs at the printed precision.")


if __name__ == "__main__":
    main()
