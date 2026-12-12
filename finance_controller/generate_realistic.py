"""
generate_realistic.py
---------------------
Builds a much harder, much larger reconciliation benchmark whose BASE
TRANSACTIONS ARE REAL: payments from the public Olist Brazilian e-commerce
dataset (real amounts, real timestamps, real payment-type and instalment
mix, heavy amount collisions at round prices).

What is real, and what is not
-----------------------------
REAL   : payment amounts, approval timestamps, payment type / instalments,
         the way amounts repeat across customers.
SIMULATED (no public dataset contains gateway-to-bank ground truth):
         the Razorpay-style ledger (fee + GST model, T+2 business-day
         settlement), the bank statement, and every injected problem. They
         are generated here from a documented noise model and recorded in a
         hidden ground_truth.csv that reconcile.py never reads.

Why this is harder than generate_data.py
-----------------------------------------
* ~6,000 payments instead of 100 -> thousands of same-amount, same-week
  candidates, so amount+date matching genuinely collides.
* Realistic bank behaviour on CLEAN rows: references only in the narration,
  truncated or mistyped UTRs, formatting noise, +/-1 paisa rounding,
  weekend/one-business-day lag.
* ~2.5% unrelated bank rows (amounts drawn from the real distribution).
* "Lookalike" traps: the real credit is missing but another credit with the
  same amount and date exists under a different reference.
* A realistic mix (about 9% problems) and a stress mix (50% problems).

Run:
    python download_data.py
    python generate_realistic.py --seed 1 --out data_olist
"""

import argparse
import os
import random
import string

import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------------------
# Real base transactions
# ---------------------------------------------------------------------------

def load_olist():
    if not (os.path.exists(config.OLIST_PAYMENTS_CSV) and os.path.exists(config.OLIST_ORDERS_CSV)):
        raise SystemExit("Olist files not found - run `python download_data.py` first.")
    pay = pd.read_csv(config.OLIST_PAYMENTS_CSV)
    orders = pd.read_csv(config.OLIST_ORDERS_CSV, usecols=["order_id", "order_approved_at"])
    orders["order_approved_at"] = pd.to_datetime(orders["order_approved_at"])
    df = pay.merge(orders, on="order_id", how="inner")
    df = df[df["order_approved_at"].notna() & (df["payment_value"] > 0)
            & df["payment_type"].isin(config.OLIST_METHOD_MAP)].copy()
    df["method"] = df["payment_type"].map(config.OLIST_METHOD_MAP)
    df.loc[(df["payment_type"] == "credit_card") & (df["payment_installments"] > 1), "method"] = "EMI"
    df["amount"] = np.rint(df["payment_value"] * 100).astype(np.int64)   # minor units
    return df.reset_index(drop=True)


def sample_base(olist, n_payments, rng):
    start = pd.Timestamp(config.OLIST_WINDOW_START)
    end = start + pd.Timedelta(days=config.OLIST_WINDOW_DAYS)
    window = olist[(olist["order_approved_at"] >= start) & (olist["order_approved_at"] < end)]
    n = min(n_payments, len(window))
    picked = window.iloc[rng.choice(len(window), size=n, replace=False)]
    return picked.sort_values("order_approved_at").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

ID_CHARS = string.ascii_letters + string.digits


def bday_offset(day, n):
    """Date `n` business days after `day` (weekends skipped)."""
    return pd.Timestamp(np.busday_offset(np.datetime64(day.date(), "D"), n, roll="forward"))


class Ids:
    def __init__(self, rng):
        self.rng = rng
        self.used = set()

    def rand_id(self, prefix, length=14):
        return f"{prefix}_" + "".join(self.rng.choices(ID_CHARS, k=length))

    def utr(self):
        while True:
            u = "".join(self.rng.choices(string.digits, k=12))
            if u[0] != "0" and u not in self.used:
                self.used.add(u)
                return u

    def txn(self):
        while True:
            t = "TXN" + "".join(self.rng.choices(string.digits, k=10))
            if t not in self.used:
                self.used.add(t)
                return t


NARRATIONS_WITH_UTR = [
    "NEFT SETTLEMENT {u}", "IMPS/{u}/RZP SETTLEMENT", "RTGS CR-{u}-RAZORPAY SOFTWARE", "NEFT-{u}-RAZORPAY",
]
NARRATIONS_REFUND = ["REFUND DEBIT {u}", "ARN {u} REFUND", "IMPS DR/{u}/REFUND"]
GENERIC_NARRATIONS = ["NEFT CR RAZORPAY SOFTWARE PVT LTD", "IMPS CR RZP SETTLEMENT", "CREDIT RAZORPAY SETTL BATCH"]
GENERIC_REFUND_NARRATIONS = ["REFUND DEBIT", "RAZORPAY REFUND DR"]


# ---------------------------------------------------------------------------
# Bank-side reference behaviour on CLEAN rows (the benign noise)
# ---------------------------------------------------------------------------

REF_NOISE_BASE = {            # probabilities at noise_scale = 1.0
    "formatting": 0.08,       # "UTR126332296617", "126332-296617"
    "narration_only": 0.12,   # reference column blank, UTR inside the narration
    "truncated": 0.05,        # bank kept only the last 9-10 digits
    "typo": 0.03,             # one digit wrong (or two swapped)
    "absent": 0.02,           # no reference anywhere - only amount/date remain
}


def render_reference(utr, kind, narr_templates, generic_templates, rng):
    """Returns (bank_reference_column, narration, noise_tag)."""
    narr = rng.choice(narr_templates).format(u=utr)
    generic = rng.choice(generic_templates)
    if kind == "formatting":
        ref = rng.choice([f"UTR{utr}", f" {utr} ", f"{utr[:6]}-{utr[6:]}"])
        return ref, narr, "ref_formatting"
    if kind == "narration_only":
        return "", narr, "ref_in_narration_only"
    if kind == "truncated":
        return utr[-rng.choice([9, 10]):], generic, "ref_truncated"
    if kind == "typo":
        digits = list(utr)
        if rng.random() < 0.5:
            i = rng.randrange(12)
            digits[i] = rng.choice([d for d in string.digits if d != digits[i]])
        else:
            i = rng.randrange(11)
            while digits[i] == digits[i + 1]:
                i = rng.randrange(11)
            digits[i], digits[i + 1] = digits[i + 1], digits[i]
        return "".join(digits), generic, "ref_typo"
    if kind == "absent":
        return "", generic, "ref_absent"
    return utr, narr, "none"


def draw_ref_kind(noise_scale, rng):
    r = rng.random()
    acc = 0.0
    for kind, p in REF_NOISE_BASE.items():
        acc += min(p * noise_scale, 0.19)
        if r < acc:
            return kind
    return "clean"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_dataset(seed=1, n_payments=config.OLIST_SAMPLE_PAYMENTS, mix="realistic",
                  noise_scale=1.0, olist=None):
    """Returns dict of DataFrames: orders, payments, ledger, bank, ground_truth."""
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    ids = Ids(rng)
    olist = load_olist() if olist is None else olist
    base = sample_base(olist, n_payments, nprng)
    weights = config.BENCH_MIX_REALISTIC if mix == "realistic" else config.BENCH_MIX_STRESS
    case_types, probs = list(weights), list(weights.values())

    orders, payments, ledger, bank, truth = [], [], [], [], []

    roles = {}   # bank_txn_id -> role (ground truth about the BANK side)

    def bank_row(ref, kind, amount, value_date, narration, role="matched"):
        row = {"bank_txn_id": ids.txn(), "bank_reference": ref, "txn_type": kind,
               "amount": int(amount), "value_date": pd.Timestamp(value_date).normalize(),
               "narration": narration}
        roles[row["bank_txn_id"]] = role
        return row

    def jitter_date(day):
        """Bank value date for a clean credit: usually on time, sometimes +1 business day."""
        return bday_offset(day, 1) if rng.random() < 0.12 else day

    def clean_credit_bank_row(settle_day, net, utr):
        kind = draw_ref_kind(noise_scale, rng)
        ref, narr, tag = render_reference(utr, kind, NARRATIONS_WITH_UTR, GENERIC_NARRATIONS, rng)
        bank_amount = net + (rng.choice([-1, 1]) if rng.random() < 0.04 else 0)   # paisa rounding
        if bank_amount != net:
            tag = tag + "+rounding" if tag != "none" else "rounding"
        row = bank_row(ref, "credit", bank_amount, jitter_date(settle_day), narr)
        return row, tag

    for i, p in base.iterrows():
        order_id = "order_" + p["order_id"][:14]
        captured = p["order_approved_at"].floor("min")
        gross = int(p["amount"])
        fee = int(round(gross * config.MDR_RATE))
        tax = int(round(fee * config.GST_RATE))
        net = gross - fee - tax
        payment_id = ids.rand_id("pay")
        settle_day = bday_offset(captured.normalize(), config.SETTLEMENT_WINDOW_DAYS)

        orders.append({"order_id": order_id, "amount": gross, "currency": "INR",
                       "receipt": f"rcpt_{i + 1:05d}", "notes": "{}", "created_at": captured})
        payments.append({"payment_id": payment_id, "order_id": order_id, "amount": gross,
                         "currency": "INR", "status": "captured", "method": p["method"],
                         "created_at": captured, "captured_at": captured})

        def ledger_settlement(utr, entity_id=None):
            eid = entity_id or ids.rand_id("setl")
            ledger.append({"entity_id": eid, "type": "payment", "order_id": order_id,
                           "payment_id": payment_id, "refund_id": "", "method": p["method"],
                           "amount": net, "debit": 0, "credit": net, "fee": fee, "tax": tax,
                           "bank_reference": utr, "created_at": captured, "settled_at": settle_day})
            return eid

        def gt(entity_id, case_type, true_bank, expected, notes, tag="none"):
            truth.append({"entity_id": entity_id, "case_type": case_type,
                          "true_bank_txn_id": true_bank, "expected_decision": expected,
                          "notes": notes, "noise_tag": tag})

        scenario = rng.choices(case_types, weights=probs, k=1)[0]
        utr = ids.utr()

        # ---- scenarios that produce a CLEAN settlement leg ------------------
        if scenario in ("CLEAN", "REFUND_EXCEPTION"):
            eid = ledger_settlement(utr)
            row, tag = clean_credit_bank_row(settle_day, net, utr)
            bank.append(row)
            if tag.startswith(("ref_absent", "ref_truncated", "ref_typo")):
                expected = "HUMAN_REVIEW"       # no/partial reference: a human should confirm
            else:
                expected = "AUTO_RESOLVE"
            gt(eid, "CLEAN_MATCH", row["bank_txn_id"], expected,
               "Clean settlement; reference evidence: " + tag, tag)

            refund_here = (scenario == "REFUND_EXCEPTION") or rng.random() < config.BENCH_REFUND_RATE
            if refund_here:
                partial = rng.random() < config.BENCH_PARTIAL_REFUND_SHARE
                r_amount = int(round(gross * rng.uniform(0.2, 0.8))) if partial else gross
                r_created = settle_day + pd.Timedelta(days=rng.randint(3, 20), hours=rng.randint(8, 18))
                r_utr = ids.utr()
                rid = ids.rand_id("rfnd")
                ledger.append({"entity_id": rid, "type": "refund", "order_id": order_id,
                               "payment_id": payment_id, "refund_id": rid, "method": p["method"],
                               "amount": r_amount, "debit": r_amount, "credit": 0, "fee": 0, "tax": 0,
                               "bank_reference": r_utr, "created_at": r_created,
                               "settled_at": r_created.normalize()})
                r_day = r_created.normalize()
                if scenario == "CLEAN":
                    kind = draw_ref_kind(noise_scale, rng)
                    ref, narr, rtag = render_reference(r_utr, kind, NARRATIONS_REFUND,
                                                       GENERIC_REFUND_NARRATIONS, rng)
                    brow = bank_row(ref, "debit", r_amount, jitter_date(r_day), narr)
                    bank.append(brow)
                    exp = "HUMAN_REVIEW" if rtag.startswith(("ref_absent", "ref_truncated", "ref_typo")) else "AUTO_RESOLVE"
                    gt(rid, "CLEAN_MATCH", brow["bank_txn_id"], exp, "Clean refund leg; " + rtag, rtag)
                else:
                    variant = rng.choices(["missing", "wrong_ref", "amount_mismatch"], [0.45, 0.30, 0.25])[0]
                    if variant == "missing":
                        gt(rid, "REFUND_EXCEPTION", "", "EXCEPTION", "Refund debit never reached the bank.")
                    elif variant == "wrong_ref":
                        brow = bank_row(ids.utr(), "debit", r_amount, r_day, "REFUND DEBIT")
                        brow["narration"] = "REFUND DEBIT " + brow["bank_reference"]
                        bank.append(brow)
                        gt(rid, "REFUND_EXCEPTION", brow["bank_txn_id"], "HUMAN_REVIEW",
                           "Debit exists with right amount/date but a different reference.")
                    else:
                        delta = rng.randint(6_000, 40_000)
                        brow = bank_row(r_utr, "debit", max(r_amount - delta, 100), r_day,
                                        rng.choice(NARRATIONS_REFUND).format(u=r_utr))
                        bank.append(brow)
                        gt(rid, "REFUND_EXCEPTION", brow["bank_txn_id"], "EXCEPTION",
                           "Debit reference matches but the amount is short beyond tolerance.")
            continue

        # ---- scenarios with a problem on the settlement leg ----------------
        eid = ledger_settlement(utr)
        narr = rng.choice(NARRATIONS_WITH_UTR).format(u=utr)

        if scenario == "SETTLEMENT_VARIANCE":
            small = rng.random() < 0.5
            delta = rng.randint(500, 4_000) if small else rng.randint(6_000, 40_000)
            row = bank_row(utr, "credit", net + rng.choice([-1, 1]) * delta, settle_day, narr)
            bank.append(row)
            gt(eid, "SETTLEMENT_VARIANCE", row["bank_txn_id"], "HUMAN_REVIEW" if small else "EXCEPTION",
               f"Bank credit differs by {delta / 100:.2f} unexplained by fee/tax.")
        elif scenario == "MISSING_SETTLEMENT":
            gt(eid, "MISSING_SETTLEMENT", "", "EXCEPTION", "No bank credit exists for this settlement.")
        elif scenario == "DELAYED_SETTLEMENT":
            late = rng.randint(5, 12)
            row = bank_row(utr, "credit", net, bday_offset(settle_day, late), narr)
            bank.append(row)
            gt(eid, "DELAYED_SETTLEMENT", row["bank_txn_id"], "HUMAN_REVIEW",
               f"Credit landed {late} business days after the {config.SETTLEMENT_WINDOW_DAYS}-day window.")
        elif scenario == "DUPLICATE_BANK_ENTRY":
            r1 = bank_row(utr, "credit", net, settle_day, narr, role="duplicate_credit")
            r2 = bank_row(utr, "credit", net, bday_offset(settle_day, rng.randint(0, 2)), narr, role="duplicate_credit")
            bank.extend([r1, r2])
            gt(eid, "DUPLICATE_BANK_ENTRY", "", "ABSTAIN",
               "Two identical bank credits for one ledger entry; cannot tell which is the duplicate.")
        elif scenario == "PAYMENT_STATE_AMBIGUITY":
            # duplicate settlement.processed webhook: two ledger rows, one real credit
            eid2 = ledger_settlement(utr)
            row = bank_row(utr, "credit", net, settle_day, narr)
            bank.append(row)
            for e in (eid, eid2):
                gt(e, "PAYMENT_STATE_AMBIGUITY", row["bank_txn_id"], "ABSTAIN",
                   "Two ledger entries share one bank reference; only one credit exists.")
        elif scenario == "LOOKALIKE_MISSING":
            # The real credit never arrived, but ANOTHER credit with the same
            # amount lands on (about) the same day under a different reference.
            look = bank_row(ids.utr(), "credit", net, rng.choice([settle_day, bday_offset(settle_day, 1)]),
                            rng.choice(GENERIC_NARRATIONS), role="lookalike")
            bank.append(look)
            gt(eid, "MISSING_SETTLEMENT_LOOKALIKE", "", "EXCEPTION",
               "True credit is missing; an unrelated credit with the same amount/date is a trap.")

    # ---- unrelated bank rows (the statement has other traffic too) --------
    n_noise = int(round(len(bank) * config.BENCH_BANK_NOISE_RATE / (1 - config.BENCH_BANK_NOISE_RATE)))
    if len(ledger) and n_noise:
        led_df = pd.DataFrame(ledger)
        pay_rows = led_df[led_df["type"] == "payment"]
        lo, hi = led_df["settled_at"].min(), led_df["settled_at"].max()
        span = max((hi - lo).days, 1)
        for _ in range(n_noise):
            if rng.random() < 0.7:                           # credit with a real-looking amount
                amt = int(pay_rows["amount"].iloc[rng.randrange(len(pay_rows))])
                kind = "credit"
            else:                                            # bank charge / vendor debit
                amt = rng.randint(5_000, 600_000)
                kind = "debit"
            day = lo + pd.Timedelta(days=rng.randint(0, span))
            narr = rng.choice(["NEFT CR SALARY REIMB", "UPI/CR/OTHER PARTY", "GST PAYMENT", "ATM/VENDOR PAYMENT"])
            bank.append(bank_row(ids.utr(), kind, amt, day, narr, role="orphan_noise"))

    bank_df = pd.DataFrame(bank)
    bank_df = bank_df.sample(frac=1, random_state=seed).sort_values("value_date", kind="stable").reset_index(drop=True)
    ledger_df = pd.DataFrame(ledger)
    truth_df = pd.DataFrame(truth)
    truth_df["is_clean"] = truth_df["case_type"] == "CLEAN_MATCH"
    bank_truth = pd.DataFrame({"bank_txn_id": list(roles), "role": list(roles.values())})
    return {"orders": pd.DataFrame(orders), "payments": pd.DataFrame(payments),
            "ledger": ledger_df, "bank": bank_df, "ground_truth": truth_df, "bank_truth": bank_truth}


def write_dataset(frames, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    frames["orders"].to_csv(os.path.join(out_dir, "orders.csv"), index=False)
    frames["payments"].to_csv(os.path.join(out_dir, "payments.csv"), index=False)
    frames["ledger"].to_csv(os.path.join(out_dir, "internal_ledger.csv"), index=False)
    frames["bank"].to_csv(os.path.join(out_dir, "bank_statement.csv"), index=False)
    frames["ground_truth"].to_csv(os.path.join(out_dir, "ground_truth.csv"), index=False)
    frames["bank_truth"].to_csv(os.path.join(out_dir, "ground_truth_bank.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=config.OLIST_SAMPLE_PAYMENTS)
    ap.add_argument("--mix", choices=["realistic", "stress"], default="realistic")
    ap.add_argument("--noise", type=float, default=1.0, help="scales bank reference noise (1.0 = default)")
    ap.add_argument("--out", default=os.path.join(config.BASE_DIR, "data_olist"))
    args = ap.parse_args()

    frames = build_dataset(args.seed, args.n, args.mix, args.noise)
    write_dataset(frames, args.out)
    gt = frames["ground_truth"]
    print(f"Real Olist payments sampled : {len(frames['payments']):,}")
    print(f"Ledger entities / bank rows : {len(frames['ledger']):,} / {len(frames['bank']):,}")
    print(f"Written to                  : {args.out}")
    print("\nGround truth (hidden from reconcile.py):")
    print(gt["case_type"].value_counts().to_string())
    print("\nBenign noise on clean rows:")
    print(gt[gt["is_clean"]]["noise_tag"].value_counts().to_string())


if __name__ == "__main__":
    main()
