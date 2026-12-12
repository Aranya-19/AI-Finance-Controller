"""
baselines.py
------------
Three deliberately simple reconciliation approaches that a finance team
might actually use. They exist so the controller's numbers have something to
be compared against - a score like "99% precision" means nothing on its own.

    naive_reference   : exact join on the bank_reference column (a VLOOKUP).
                        Anything with a matching reference is "reconciled".
    amount_date       : spreadsheet-style fuzzy join - same amount, within
                        5 days, each bank row used once. Ignores references.
    strict_rules      : exact reference (after the SAME normalisation as the
                        controller) AND exact amount AND on-time -> resolved,
                        everything else -> exception. No review queue, no
                        abstention, no evidence trail.

Every baseline returns the same columns as reconcile.reconcile() needs for
grading: entity_id, decision, bank_txn_id, expected_amount, method.
"""

import numpy as np
import pandas as pd

import config
import reconcile


def _frame(rows):
    return pd.DataFrame(rows, columns=["entity_id", "decision", "bank_txn_id", "expected_amount", "method"])


def naive_reference(ledger_raw, bank_raw):
    ledger = ledger_raw.copy()
    bank = bank_raw.copy()
    ledger["ref"] = ledger["bank_reference"].fillna("").astype(str).str.strip()
    bank["ref"] = bank["bank_reference"].fillna("").astype(str).str.strip()
    bank["direction"] = bank["txn_type"]
    ledger["direction"] = ledger["type"].map({"payment": "credit", "refund": "debit"})

    lookup = {}
    for r in bank[bank["ref"] != ""].itertuples():
        lookup.setdefault((r.ref, r.direction), r.bank_txn_id)

    rows = []
    for r in ledger.itertuples():
        txn = lookup.get((r.ref, r.direction), "") if r.ref else ""
        rows.append((r.entity_id, "AUTO_RESOLVE" if txn else "EXCEPTION", txn,
                     reconcile.to_rupees(r.amount), getattr(r, "method", "")))
    return _frame(rows)


def amount_date(ledger_raw, bank_raw, window_days=5):
    ledger = ledger_raw.copy()
    bank = bank_raw.copy()
    ledger["settled_at"] = pd.to_datetime(ledger["settled_at"]).dt.normalize()
    bank["value_date"] = pd.to_datetime(bank["value_date"]).dt.normalize()
    ledger["direction"] = ledger["type"].map({"payment": "credit", "refund": "debit"})

    by_key = {}
    for r in bank.itertuples():
        by_key.setdefault((r.txn_type, int(r.amount)), []).append([r.value_date, r.bank_txn_id, False])

    rows = []
    for r in ledger.sort_values("settled_at").itertuples():
        best = None
        for cand in by_key.get((r.direction, int(r.amount)), ()):
            if cand[2]:
                continue
            gap = abs((cand[0] - r.settled_at).days)
            if gap <= window_days and (best is None or gap < best[0]):
                best = (gap, cand)
        if best:
            best[1][2] = True
            rows.append((r.entity_id, "AUTO_RESOLVE", best[1][1], reconcile.to_rupees(r.amount), getattr(r, "method", "")))
        else:
            rows.append((r.entity_id, "EXCEPTION", "", reconcile.to_rupees(r.amount), getattr(r, "method", "")))
    return _frame(rows)


def strict_rules(ledger_raw, bank_raw):
    ledger, bank = reconcile.normalize(ledger_raw, bank_raw)
    index = reconcile.BankIndex(bank)
    rows = []
    for _, r in ledger.iterrows():
        decision, txn = "EXCEPTION", ""
        settled = np.datetime64(r["settled_at"].date(), "D")
        amount = int(round(float(r["amount"])))
        for pos in index.exact.get(r["ref_norm"], ()) if r["ref_norm"] else ():
            if (index.direction[pos] == r["direction"]
                    and abs(amount - int(index.amount[pos])) / 100.0 <= config.AMOUNT_EXACT_TOLERANCE_RUPEES
                    and int(reconcile.day_gap(index.date[pos], settled)) <= config.SETTLEMENT_WINDOW_DAYS):
                decision, txn = "AUTO_RESOLVE", index.bank["bank_txn_id"].iat[pos]
                break
        rows.append((r["entity_id"], decision, txn, reconcile.to_rupees(r["amount"]), r.get("method", "")))
    return _frame(rows)


def controller(ledger_raw, bank_raw):
    res = reconcile.reconcile(ledger_raw, bank_raw)
    return res[["entity_id", "decision", "bank_txn_id", "expected_amount", "method"]]


SYSTEMS = {
    "naive_reference": naive_reference,
    "amount_date": amount_date,
    "strict_rules": strict_rules,
    "controller": controller,
}
