"""
benchmark.py
------------
Multi-seed, multi-system benchmark on the Olist-based data.

Why this exists
---------------
One run on one random dataset proves very little. This script:

  * generates many INDEPENDENT datasets (different real-payment samples,
    different injected problems) and reports mean +/- 95% CI across them;
  * runs the controller against three simple baselines on identical data;
  * sweeps scale (collision density), bank-reference noise and problem mix;
  * runs a PLACEBO test: reconcile a ledger against an UNRELATED bank
    statement - the correct answer is "auto-resolve nothing".

Seeds 1-2 were used while developing the matcher (that is where the two
fixes in the README came from), so they are reported separately as
"development" seeds. The headline numbers use fresh test seeds (101+, 201+)
that were never looked at while building.

Run:
    python download_data.py
    python benchmark.py            # full run (~3 min)
    python benchmark.py --quick    # smoke run
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import baselines
import config
import evaluate
import generate_realistic as gr
import reconcile

DEV_SEEDS = [1, 2]
TEST_SEEDS_REALISTIC = list(range(101, 111))
TEST_SEEDS_STRESS = list(range(201, 206))

KEY_METRICS = [
    "false_reconciliation_rate", "false_reconciliation_count", "exception_detection_recall",
    "resolution_rate", "straight_through_rate_on_clean", "false_alarm_rate_on_clean",
    "triage_agreement_on_exceptions",
]
SYSTEM_LABELS = {
    "naive_reference": "Exact-reference join",
    "amount_date": "Amount + date match",
    "strict_rules": "Strict rules engine",
    "controller": "AI Finance Controller",
}


def run_systems(frames, systems=None):
    """Runs each system on one dataset. Returns {system: metrics}."""
    out = {}
    for name in (systems or baselines.SYSTEMS):
        t0 = time.time()
        if name == "controller":
            res, unmatched = reconcile.reconcile_both_sides(frames["ledger"], frames["bank"])
            res = res[["entity_id", "decision", "bank_txn_id", "expected_amount", "method"]]
            bank_side = evaluate.grade_unmatched_bank(unmatched, frames["bank_truth"])
        else:
            res = baselines.SYSTEMS[name](frames["ledger"], frames["bank"])
            bank_side = None
        metrics, df = evaluate.grade(res, frames["ground_truth"])
        metrics["seconds"] = round(time.time() - t0, 2)
        metrics["_df"] = df
        metrics["bank_side"] = bank_side
        out[name] = metrics
    return out


def summarize(values):
    """mean, sd, 95% CI (t distribution) across seeds."""
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    mean = float(v.mean())
    if len(v) < 2:
        return {"mean": mean, "sd": 0.0, "ci95": [mean, mean], "n": len(v)}
    sd = float(v.std(ddof=1))
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=mean, scale=sd / np.sqrt(len(v))) if sd > 0 else (mean, mean)
    return {"mean": mean, "sd": sd, "ci95": [float(lo), float(hi)], "n": len(v)}


def run_seed_set(seeds, mix, olist, n=config.OLIST_SAMPLE_PAYMENTS, noise=1.0, label=""):
    rows, pooled = [], {}
    for seed in seeds:
        frames = gr.build_dataset(seed=seed, n_payments=n, mix=mix, noise_scale=noise, olist=olist)
        results = run_systems(frames)
        for system, m in results.items():
            row = {"seed": seed, "mix": mix, "system": system, "n_ledger": m["total_ledger_entities"],
                   "true_exceptions": m["true_exceptions"], "seconds": m["seconds"]}
            row.update({k: m[k] for k in KEY_METRICS})
            row["false_reconciliation_value"] = m["false_reconciliation_value"]
            row["auto_resolved_count"] = m["auto_resolved_count"]
            if m["bank_side"]:
                row.update({f"bank_{k}": v for k, v in m["bank_side"].items()})
            rows.append(row)
            if system == "controller":
                pooled.setdefault("controller_df", []).append(m["_df"])
        print(f"  [{label or mix}] seed {seed}: " + ", ".join(
            f"{s}: FR={results[s]['false_reconciliation_rate']:.3f} STP={results[s]['straight_through_rate_on_clean']:.3f}"
            for s in results))
    return pd.DataFrame(rows), pooled


def summary_table(df):
    recs = []
    for system, g in df.groupby("system", sort=False):
        rec = {"system": system}
        for k in KEY_METRICS:
            s = summarize(g[k].tolist())
            rec[k] = s
        rec["false_reconciliation_total"] = int(g["false_reconciliation_count"].sum())
        rec["auto_resolved_total"] = int(g["auto_resolved_count"].sum())
        rec["false_reconciliation_ci95_pooled"] = evaluate.wilson_interval(
            int(g["false_reconciliation_count"].sum()), int(g["auto_resolved_count"].sum()))
        if "bank_orphan_noise_recall" in g:
            rec["bank_side"] = {"orphan_noise_recall": summarize(g["bank_orphan_noise_recall"].tolist()),
                                "matched_rows_wrongly_flagged_total": int(g["bank_matched_rows_wrongly_flagged"].sum()),
                                "orphan_noise_rows_total": int(g["bank_orphan_noise_rows"].sum())}
        rec["rows_total"] = int(g["n_ledger"].sum())
        rec["exceptions_total"] = int(g["true_exceptions"].sum())
        recs.append(rec)
    return recs


def pct(s, digits=1):
    if s is None:
        return "n/a"
    return f"{s['mean'] * 100:.{digits}f}% [{s['ci95'][0] * 100:.{digits}f}, {s['ci95'][1] * 100:.{digits}f}]"


def md_table(recs, title):
    lines = [f"**{title}**", "",
             "| System | False-reconciliation rate | Pooled 95% upper bound | Problems caught (recall) | Clean rows straight-through | Clean rows sent to a human | Wrongly auto-resolved rows |",
             "|---|---|---|---|---|---|---|"]
    for r in recs:
        lines.append(
            f"| {SYSTEM_LABELS[r['system']]} | {pct(r['false_reconciliation_rate'])} "
            f"| {r['false_reconciliation_ci95_pooled'][1] * 100:.2f}% (of {r['auto_resolved_total']:,} auto-resolved) "
            f"| {pct(r['exception_detection_recall'])} "
            f"| {pct(r['straight_through_rate_on_clean'])} | {pct(r['false_alarm_rate_on_clean'])} "
            f"| {r['false_reconciliation_total']:,} of {r['rows_total']:,} |")
    return "\n".join(lines)


def routing_table(dfs):
    """Pooled: what the controller did with each TRUE case type."""
    df = pd.concat(dfs, ignore_index=True)
    ct = pd.crosstab(df["true_case_type"], df["decision"])
    for col in ["AUTO_RESOLVE", "HUMAN_REVIEW", "ABSTAIN", "EXCEPTION"]:
        if col not in ct:
            ct[col] = 0
    ct = ct[["AUTO_RESOLVE", "HUMAN_REVIEW", "ABSTAIN", "EXCEPTION"]]
    ct["total"] = ct.sum(axis=1)
    return ct


def placebo_test(olist, seeds):
    """Ledger from one world, bank statement from ANOTHER. No row truly
    matches, so every auto-resolve is a false reconciliation."""
    rows = []
    for seed in seeds:
        a = gr.build_dataset(seed=seed, mix="realistic", olist=olist)
        b = gr.build_dataset(seed=seed + 5000, mix="realistic", olist=olist)
        for name in ("naive_reference", "amount_date", "strict_rules", "controller"):
            res = baselines.SYSTEMS[name](a["ledger"], b["bank"])
            n_auto = int((res["decision"] == "AUTO_RESOLVE").sum())
            rows.append({"seed": seed, "system": name, "auto_resolved": n_auto, "ledger_rows": len(res)})
    return pd.DataFrame(rows)


def sweep(olist, kind, values, seeds):
    rows = []
    for v in values:
        for seed in seeds:
            frames = gr.build_dataset(seed=seed, mix="realistic", olist=olist,
                                      **({"n_payments": v} if kind == "scale" else {"noise_scale": v}))
            results = run_systems(frames)
            for system, m in results.items():
                rows.append({"sweep": kind, "value": v, "seed": seed, "system": system,
                             "false_reconciliation_rate": m["false_reconciliation_rate"],
                             "straight_through_rate_on_clean": m["straight_through_rate_on_clean"],
                             "exception_detection_recall": m["exception_detection_recall"],
                             "n_ledger": m["total_ledger_entities"]})
        print(f"  sweep {kind}={v} done")
    return pd.DataFrame(rows)


def make_figures(realistic_df, sweep_df, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"naive_reference": "#9aa5b1", "amount_date": "#d98e73", "strict_rules": "#6b8fb5", "controller": "#1f7a5c"}
    os.makedirs(out_dir, exist_ok=True)

    # 1. safety vs coverage, per system
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics = [("false_reconciliation_rate", "Wrongly auto-resolved (lower is better)"),
               ("exception_detection_recall", "Real problems NOT rubber-stamped (higher is better)"),
               ("straight_through_rate_on_clean", "Clean rows handled with no human (higher is better)")]
    for ax, (m, title) in zip(axes, metrics):
        systems = list(SYSTEM_LABELS)
        means, errs = [], []
        for s in systems:
            sm = summarize(realistic_df[realistic_df.system == s][m].tolist())
            means.append(sm["mean"] * 100)
            errs.append((sm["ci95"][1] - sm["ci95"][0]) * 50)
        ax.bar(range(len(systems)), means, yerr=errs, color=[colors[s] for s in systems], capsize=3)
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels(["Exact\nreference", "Amount\n+ date", "Strict\nrules", "AI Finance\nController"], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("%")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Realistic mix (~9% problems), 10 independent datasets of ~6,400 ledger rows; bars = mean, whiskers = 95% CI", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark_overview.png"), dpi=150)
    plt.close(fig)

    # 2. sweeps
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, (kind, xlabel) in enumerate([("noise", "Bank reference noise (x default)"),
                                          ("scale", "Payments in the month (collision density)")]):
        sub = sweep_df[sweep_df["sweep"] == kind]
        for col, (m, title) in enumerate([("false_reconciliation_rate", "Wrongly auto-resolved (%)"),
                                          ("straight_through_rate_on_clean", "Clean rows straight-through (%)")]):
            ax = axes[row][col]
            for s in SYSTEM_LABELS:
                g = sub[sub.system == s].groupby("value")[m].mean() * 100
                ax.plot(g.index, g.values, marker="o", label=SYSTEM_LABELS[s], color=colors[s])
            ax.set_xlabel(xlabel, fontsize=8)
            ax.set_title(title, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark_sweeps.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    olist = gr.load_olist()
    test_real = TEST_SEEDS_REALISTIC[:3] if args.quick else TEST_SEEDS_REALISTIC
    test_stress = TEST_SEEDS_STRESS[:2] if args.quick else TEST_SEEDS_STRESS
    t0 = time.time()

    print("Development seeds (used while building the matcher):")
    dev_df, _ = run_seed_set(DEV_SEEDS, "realistic", olist, label="dev")
    print("Held-out test seeds, realistic mix:")
    real_df, pooled = run_seed_set(test_real, "realistic", olist)
    print("Held-out test seeds, stress mix:")
    stress_df, _ = run_seed_set(test_stress, "stress", olist)

    print("Placebo test:")
    placebo = placebo_test(olist, test_real[:5])
    print("Sweeps:")
    sw_seeds = [301, 302, 303] if not args.quick else [301]
    sweep_df = pd.concat([
        sweep(olist, "noise", [0.0, 1.0, 2.0, 3.0, 5.0], sw_seeds),
        sweep(olist, "scale", [500, 1500, 3000, 6000, 7500], sw_seeds),
    ], ignore_index=True)

    # ---- save ---------------------------------------------------------
    real_df.to_csv(os.path.join(config.RESULTS_DIR, "benchmark_realistic_per_seed.csv"), index=False)
    stress_df.to_csv(os.path.join(config.RESULTS_DIR, "benchmark_stress_per_seed.csv"), index=False)
    dev_df.to_csv(os.path.join(config.RESULTS_DIR, "benchmark_dev_per_seed.csv"), index=False)
    sweep_df.groupby(["sweep", "value", "system"]).mean(numeric_only=True).drop(columns="seed").round(4) \
        .to_csv(os.path.join(config.RESULTS_DIR, "benchmark_sweeps.csv"))
    placebo.to_csv(os.path.join(config.RESULTS_DIR, "placebo_test.csv"), index=False)

    realistic_recs = summary_table(real_df)
    stress_recs = summary_table(stress_df)
    routing = routing_table(pooled["controller_df"])
    routing.to_csv(os.path.join(config.RESULTS_DIR, "controller_routing_by_true_case.csv"))

    placebo_sum = placebo.groupby("system").agg(auto_resolved=("auto_resolved", "sum"), ledger_rows=("ledger_rows", "sum"))

    summary = {"realistic": realistic_recs, "stress": stress_recs,
               "placebo": placebo_sum.reset_index().to_dict("records"),
               "seeds": {"development": DEV_SEEDS, "test_realistic": test_real, "test_stress": test_stress}}
    with open(os.path.join(config.RESULTS_DIR, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    md = ["# Benchmark results", "",
          f"Generated by `benchmark.py` (seeds: realistic {test_real[0]}-{test_real[-1]}, stress {test_stress[0]}-{test_stress[-1]}). "
          "Each seed is an independent dataset built from a different random sample of real Olist payments.", "",
          md_table(realistic_recs, f"Realistic mix (~9% problems), {len(test_real)} held-out datasets"), "",
          md_table(stress_recs, f"Stress mix (50% problems), {len(test_stress)} held-out datasets"), "",
          "**Placebo test** (ledger reconciled against an unrelated bank statement; correct answer: auto-resolve nothing)", "",
          "| System | Auto-resolved | Ledger rows |", "|---|---|---|"]
    for system, r in placebo_sum.iterrows():
        md.append(f"| {SYSTEM_LABELS[system]} | {int(r.auto_resolved):,} | {int(r.ledger_rows):,} |")
    ctrl = next(r for r in realistic_recs if r["system"] == "controller")
    bs = ctrl.get("bank_side")
    if bs:
        md += ["", "**Bank-side check** (controller only, realistic mix): bank rows that no ledger entry points at", "",
               f"- Unrelated bank rows (unknown credits/debits) reported as unmatched: {pct(bs['orphan_noise_recall'])} "
               f"of {bs['orphan_noise_rows_total']:,}",
               f"- Genuinely matched bank rows wrongly reported as unmatched: {bs['matched_rows_wrongly_flagged_total']} "
               "(all from clean payments whose bank row carried no reference at all, where the ledger side abstained)"]
    md += ["", "**What the controller did with each true case type** (pooled, realistic mix)", "",
           "| True case | Auto-resolved | Human review | Abstain | Exception | Total |", "|---|---|---|---|---|---|"]
    for case, r in routing.iterrows():
        md.append(f"| {case} | {r.AUTO_RESOLVE} | {r.HUMAN_REVIEW} | {r.ABSTAIN} | {r.EXCEPTION} | {r.total} |")
    with open(os.path.join(config.RESULTS_DIR, "benchmark_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    make_figures(real_df, sweep_df, os.path.join(config.RESULTS_DIR, "figures"))
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {config.RESULTS_DIR}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
