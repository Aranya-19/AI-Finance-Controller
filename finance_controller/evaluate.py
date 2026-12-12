"""
evaluate.py
-----------
Grades a reconciliation system's decisions against the hidden ground truth.

This is the ONLY place (besides benchmark.py, which calls it) allowed to open
ground_truth.csv. reconcile.py never sees it - this script exists purely to
answer "how good is the matcher, honestly?" after the fact.

What "correct" means here (stricter than the first version of this project):
    * An auto-resolved row is only CORRECT if the entity is truly clean AND
      it was matched to the RIGHT bank transaction. The old scorecard only
      checked the first half, so matching a clean payment to the wrong bank
      row would still have counted as a success.
    * Every non-clean entity that is auto-resolved is a false reconciliation.

Run:
    python evaluate.py
"""

import json
import math

import pandas as pd

import config

AUTO = "AUTO_RESOLVE"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def wilson_interval(k, n, z=1.96):
    """95% Wilson score interval for a proportion k/n (None if n == 0)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def merge_with_truth(result_df, ground_truth):
    """Joins a system's per-entity decisions to the ground truth."""
    gt = ground_truth.rename(columns={"case_type": "true_case_type"}).copy()
    if "is_clean" not in gt.columns:
        gt["is_clean"] = gt["true_case_type"] == "CLEAN_MATCH"
    gt["true_bank_txn_id"] = gt["true_bank_txn_id"].fillna("").astype(str)
    cols = ["entity_id", "decision", "bank_txn_id", "expected_amount"] + (["method"] if "method" in result_df else [])
    res = result_df[cols].copy()
    res["bank_txn_id"] = res["bank_txn_id"].fillna("").astype(str)
    return gt.merge(res, on="entity_id", how="left")


def compute_metrics(df):
    total = len(df)
    auto = df["decision"] == AUTO
    is_clean = df["is_clean"].astype(bool)
    right_row = (df["bank_txn_id"] == df["true_bank_txn_id"]) & (df["true_bank_txn_id"] != "")

    correct_auto = auto & is_clean & right_row
    wrong_auto = auto & ~correct_auto
    n_auto = int(auto.sum())

    true_exc = ~is_clean
    caught = true_exc & ~auto

    unresolved = df["decision"].isin(["EXCEPTION", "ABSTAIN"])
    review = df["decision"] == "HUMAN_REVIEW"

    # "Triage": for real problems, did it route to the expected queue?
    exc_rows = df[true_exc & df["expected_decision"].notna()]
    triage_agreement = float((exc_rows["decision"] == exc_rows["expected_decision"]).mean()) if len(exc_rows) else None

    metrics = {
        "total_ledger_entities": total,
        "true_exceptions": int(true_exc.sum()),
        # --- safety -----------------------------------------------------
        "auto_match_precision": _r(correct_auto.sum() / n_auto if n_auto else None),
        "auto_match_precision_ci95": wilson_interval(int(correct_auto.sum()), n_auto),
        "false_reconciliation_rate": _r(wrong_auto.sum() / n_auto if n_auto else None),
        "false_reconciliation_count": int(wrong_auto.sum()),
        "false_reconciliation_value": round(float(df.loc[wrong_auto, "expected_amount"].sum()), 2),
        "exception_detection_recall": _r(caught.sum() / true_exc.sum() if true_exc.sum() else None),
        "exception_detection_recall_ci95": wilson_interval(int(caught.sum()), int(true_exc.sum())),
        # --- coverage ---------------------------------------------------
        "auto_resolved_count": n_auto,
        "resolution_rate": _r(n_auto / total if total else None),
        "straight_through_rate_on_clean": _r((auto & is_clean).sum() / is_clean.sum() if is_clean.sum() else None),
        "false_alarm_rate_on_clean": _r((is_clean & ~auto).sum() / is_clean.sum() if is_clean.sum() else None),
        "triage_agreement_on_exceptions": _r(triage_agreement),
        # --- exposure ---------------------------------------------------
        "unresolved_count": int(unresolved.sum()),
        "unresolved_rupee_value": round(float(df.loc[unresolved, "expected_amount"].sum()), 2),
        "human_review_count": int(review.sum()),
        "human_review_value": round(float(df.loc[review, "expected_amount"].sum()), 2),
    }
    return metrics


def per_case_type(df):
    """For each TRUE case type: how many, and how many were (wrongly) auto-resolved."""
    rows = {}
    for case_type, g in df.groupby("true_case_type"):
        auto = g["decision"] == AUTO
        rows[case_type] = {
            "n": int(len(g)),
            "auto_resolved": int(auto.sum()),
            "routed_to_review": int((g["decision"] == "HUMAN_REVIEW").sum()),
            "routed_to_exception": int((g["decision"] == "EXCEPTION").sum()),
            "abstained": int((g["decision"] == "ABSTAIN").sum()),
        }
    return rows


def grade_unmatched_bank(unmatched_bank, bank_truth):
    """Bank-side grading. `bank_truth` has one row per bank transaction with a
    role: matched | orphan_noise | lookalike | duplicate_credit."""
    flagged = set(unmatched_bank["bank_txn_id"])
    bt = bank_truth.copy()
    bt["flagged"] = bt["bank_txn_id"].isin(flagged)
    noise = bt[bt["role"] == "orphan_noise"]
    matched = bt[bt["role"] == "matched"]
    return {
        "unmatched_bank_reported": int(len(flagged)),
        "orphan_noise_rows": int(len(noise)),
        "orphan_noise_recall": _r(noise["flagged"].mean() if len(noise) else None),
        "matched_rows_wrongly_flagged": int(matched["flagged"].sum()),
        "duplicate_credit_flagged": _r(bt[bt["role"] == "duplicate_credit"]["flagged"].mean()
                                       if (bt["role"] == "duplicate_credit").any() else None),
    }


def method_breakdown(result_df):
    """Resolution rate by payment method - answers "which EMI transactions need attention"."""
    if "method" not in result_df.columns or result_df.empty:
        return {}
    combined = result_df.assign(method=result_df["method"].fillna(""))
    rows = {}
    for method, group in combined.groupby("method"):
        if not method:
            continue
        total = len(group)
        n_auto = int((group["decision"] == AUTO).sum())
        rows[method] = {
            "total": total, "auto_resolved": n_auto,
            "resolution_rate": round(n_auto / total, 4) if total else None,
            "needs_attention": total - n_auto,
        }
    return rows


def grade(result_df, ground_truth):
    """One call: (metrics dict, merged dataframe) for any system's output."""
    df = merge_with_truth(result_df, ground_truth)
    metrics = compute_metrics(df)
    metrics["by_true_case_type"] = per_case_type(df)
    metrics["by_payment_method"] = method_breakdown(result_df)
    return metrics, df


def _r(x, ndigits=4):
    return None if x is None else round(float(x), ndigits)


# ---------------------------------------------------------------------------
# CLI report
# ---------------------------------------------------------------------------

def fmt_pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def print_report(m):
    print("=" * 66)
    print("AI FINANCE CONTROLLER - RECONCILIATION SCORECARD")
    print("=" * 66)
    print(f"Ledger entities reconciled : {m['total_ledger_entities']:,}  ({m['true_exceptions']:,} truly exceptional)")
    print()
    print("-- Safety (graded against hidden ground truth) --")
    print(f"  auto_match_precision       : {fmt_pct(m['auto_match_precision'])}  95% CI {_ci(m['auto_match_precision_ci95'])}")
    print(f"  false_reconciliation_rate  : {fmt_pct(m['false_reconciliation_rate'])}  "
          f"({m['false_reconciliation_count']} rows, Rs {m['false_reconciliation_value']:,.2f})")
    print(f"  exception_detection_recall : {fmt_pct(m['exception_detection_recall'])}  95% CI {_ci(m['exception_detection_recall_ci95'])}")
    print()
    print("-- Coverage --")
    print(f"  resolution_rate            : {fmt_pct(m['resolution_rate'])}  (auto-resolved / all)")
    print(f"  straight_through_on_clean  : {fmt_pct(m['straight_through_rate_on_clean'])}  (clean rows needing no human)")
    print(f"  false_alarm_rate_on_clean  : {fmt_pct(m['false_alarm_rate_on_clean'])}  (clean rows sent to a human anyway)")
    print(f"  triage_agreement           : {fmt_pct(m['triage_agreement_on_exceptions'])}  (problems routed to the expected queue)")
    print()
    print("-- Exposure on the books --")
    print(f"  unresolved_count           : {m['unresolved_count']}   (Rs {m['unresolved_rupee_value']:,.2f})")
    print(f"  human_review_count         : {m['human_review_count']}   (Rs {m['human_review_value']:,.2f})")
    print("=" * 66)


def _ci(ci):
    return "n/a" if ci is None else f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def print_method_breakdown(breakdown):
    if not breakdown:
        return
    print("\n-- Resolution rate by payment method --")
    for method, stats in sorted(breakdown.items()):
        print(f"  {method:<12} {stats['auto_resolved']}/{stats['total']} auto-resolved "
              f"({fmt_pct(stats['resolution_rate'])}), {stats['needs_attention']} need attention")


def load_outputs():
    ground_truth = pd.read_csv(config.GROUND_TRUTH_CSV, dtype={"true_bank_txn_id": str})
    matches = pd.read_csv(config.MATCHES_CSV, dtype={"bank_txn_id": str}).assign(decision=AUTO)
    exceptions = pd.read_csv(config.EXCEPTIONS_CSV, dtype={"bank_txn_id": str})
    result = pd.concat([matches, exceptions], ignore_index=True)
    return ground_truth, result


def main():
    ground_truth, result = load_outputs()
    metrics, _ = grade(result, ground_truth)

    print_report(metrics)
    print_method_breakdown(metrics["by_payment_method"])
    print("\n-- What happened to each TRUE case type --")
    for ct, s in sorted(metrics["by_true_case_type"].items()):
        print(f"  {ct:<30} n={s['n']:<5} auto={s['auto_resolved']:<5} review={s['routed_to_review']:<5} "
              f"exception={s['routed_to_exception']:<5} abstain={s['abstained']}")

    with open(config.METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved machine-readable metrics to {config.METRICS_JSON}")


if __name__ == "__main__":
    main()
