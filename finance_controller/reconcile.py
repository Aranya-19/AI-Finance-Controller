"""
reconcile.py
------------
The reconciliation controller. This file NEVER opens ground_truth.csv -
everything here works only from internal_ledger.csv (what Razorpay's
records say should have happened) and bank_statement.csv (what actually
happened), exactly like a real finance team would.

Pipeline (matches the brief step by step):
    1. normalize()                 - clean references, parse dates, pull UTRs out of narrations
    2. detect_duplicate_*()        - flag duplicates before matching
    3. BankIndex.candidates()      - exact-reference, partial-reference AND amount+date candidates
    4. score_candidate()           - transparent, evidence-based confidence
    5. find contended bank rows    - two ledger entries wanting one credit
    6. decide()                    - AUTO_RESOLVE / HUMAN_REVIEW / ABSTAIN / EXCEPTION
    7. classify_case_type()        - which exception class, if any
    8. write matches.csv + exceptions.csv, with full evidence preserved

Candidate generation is index-based (hash lookups + a sorted-amount range
scan), so it scales to tens of thousands of rows rather than comparing
every ledger row to every bank row.

Run:
    python reconcile.py
"""

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

import config

UTR_RE = re.compile(r"(?<!\d)\d{%d}(?!\d)" % config.UTR_DIGITS)


# ---------------------------------------------------------------------------
# Step 1: normalize
# ---------------------------------------------------------------------------

def digits_only(value):
    return re.sub(r"\D", "", str(value))


def normalize(ledger_raw, bank_raw):
    ledger = ledger_raw.copy()
    bank = bank_raw.copy()

    ledger["bank_reference"] = ledger["bank_reference"].fillna("").astype(str).str.strip().str.upper()
    bank["bank_reference"] = bank["bank_reference"].fillna("").astype(str).str.strip().str.upper()

    # Banks format references inconsistently ("UTR1263...", "126332-296617"),
    # so matching uses the digits only.
    ledger["ref_norm"] = ledger["bank_reference"].map(digits_only)
    bank["ref_norm"] = bank["bank_reference"].map(digits_only)

    # Many banks put the UTR only in the narration text.
    if "narration" not in bank.columns:
        bank["narration"] = ""
    bank["narration_refs"] = bank["narration"].fillna("").astype(str).map(UTR_RE.findall)

    ledger["created_at"] = pd.to_datetime(ledger["created_at"])
    ledger["settled_at"] = pd.to_datetime(ledger["settled_at"])
    bank["value_date"] = pd.to_datetime(bank["value_date"])

    # A settlement (type=payment) expects a CREDIT; a refund expects a DEBIT.
    ledger["direction"] = ledger["type"].map({"payment": "credit", "refund": "debit"})
    return ledger, bank


# ---------------------------------------------------------------------------
# Step 2: duplicate detection (done BEFORE candidate matching)
# ---------------------------------------------------------------------------

def _primary_ref(row):
    if row["ref_norm"]:
        return row["ref_norm"]
    return row["narration_refs"][0] if row["narration_refs"] else ""


def detect_duplicate_bank_rows(bank):
    """bank_txn_ids that share (reference, amount, direction) with another row.
    Rows with no recoverable reference are never grouped - two unrelated
    credits that merely have the same amount are not duplicates."""
    keyed = bank.assign(_ref=bank.apply(_primary_ref, axis=1))
    keyed = keyed[keyed["_ref"] != ""]
    dup_ids = set()
    for _, group in keyed.groupby(["_ref", "amount", "txn_type"]):
        if len(group) > 1:
            dup_ids.update(group["bank_txn_id"].tolist())
    return dup_ids


def detect_duplicate_ledger_rows(ledger):
    """entity_ids that share (payment_id, bank_reference, amount) with another row -
    e.g. a settlement.processed webhook that fired twice."""
    dup_ids = set()
    for _, group in ledger.groupby(["payment_id", "bank_reference", "amount"]):
        if len(group) > 1:
            dup_ids.update(group["entity_id"].tolist())
    return dup_ids


# ---------------------------------------------------------------------------
# Date gap (business days by default)
# ---------------------------------------------------------------------------

def day_gap(a, b):
    """Absolute gap in days between two datetime64[D] values or arrays."""
    a = np.asarray(a, dtype="datetime64[D]")
    b = np.asarray(b, dtype="datetime64[D]")
    if config.USE_BUSINESS_DAYS:
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        return np.busday_count(lo, hi)
    return np.abs((b - a).astype(int))


# ---------------------------------------------------------------------------
# Reference evidence
# ---------------------------------------------------------------------------

def is_near_miss(a, b):
    """Same length, exactly one character different, or one adjacent swap."""
    if len(a) != len(b) or a == b:
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) == 1:
        return True
    return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]


class BankIndex:
    """Hash + sorted-array indexes over the bank statement."""

    def __init__(self, bank):
        self.bank = bank.reset_index(drop=True)
        n = len(self.bank)
        self.amount = np.rint(self.bank["amount"].to_numpy(dtype=float)).astype(np.int64)
        self.date = self.bank["value_date"].dt.normalize().to_numpy().astype("datetime64[D]")
        self.direction = self.bank["txn_type"].to_numpy()
        self.ref_norm = self.bank["ref_norm"].tolist()
        self.narration_refs = self.bank["narration_refs"].tolist()
        self.txn_ids = self.bank["bank_txn_id"].tolist()
        self.value_dates = self.bank["value_date"].tolist()

        self.exact = defaultdict(list)    # full UTR (column or narration) -> positions
        self.short = defaultdict(list)    # truncated UTR (8..11 digits)   -> positions
        self.thirds = defaultdict(list)   # (third_no, 4 digits)           -> positions (12-digit refs)
        for pos in range(n):
            ref = self.ref_norm[pos]
            for r in set(([ref] if ref else []) + self.narration_refs[pos]):
                self.exact[r].append(pos)
            if config.FUZZY_MIN_SUFFIX_DIGITS <= len(ref) < config.UTR_DIGITS:
                self.short[ref].append(pos)
            if len(ref) == config.UTR_DIGITS:
                for k in range(3):
                    self.thirds[(k, ref[4 * k:4 * k + 4])].append(pos)

        self.by_direction = {}
        for d in ("credit", "debit"):
            idx = np.where(self.direction == d)[0]
            order = idx[np.argsort(self.amount[idx], kind="stable")]
            self.by_direction[d] = (order, self.amount[order])

    def reference_level(self, ledger_ref, pos):
        """1.0 exact | FUZZY_REFERENCE_SCORE partial | 0.0 none."""
        if not ledger_ref:
            return 0.0
        row_refs = set(([self.ref_norm[pos]] if self.ref_norm[pos] else []) + self.narration_refs[pos])
        if ledger_ref in row_refs:
            return 1.0
        ref = self.ref_norm[pos]
        if config.FUZZY_MIN_SUFFIX_DIGITS <= len(ref) < len(ledger_ref) and ledger_ref.endswith(ref):
            return config.FUZZY_REFERENCE_SCORE
        if is_near_miss(ledger_ref, ref):
            return config.FUZZY_REFERENCE_SCORE
        return 0.0

    def candidates(self, ledger_ref, direction, amount, settled_date):
        """Union of exact-reference, partial-reference and amount+date
        'probable' candidates, in the correct money-flow direction. ALL
        plausible candidates are returned - we never stop at the first hit."""
        positions = set()
        if ledger_ref:
            positions.update(self.exact.get(ledger_ref, ()))
            if len(ledger_ref) == config.UTR_DIGITS:
                for length in range(config.FUZZY_MIN_SUFFIX_DIGITS, config.UTR_DIGITS):
                    positions.update(self.short.get(ledger_ref[-length:], ()))
                for k in range(3):
                    for pos in self.thirds.get((k, ledger_ref[4 * k:4 * k + 4]), ()):
                        if is_near_miss(ledger_ref, self.ref_norm[pos]):
                            positions.add(pos)

        # No reference to anchor on, so the amount must be near-exact (tight
        # tolerance) rather than merely "within variance" - see config.py.
        order, amounts = self.by_direction[direction]
        tol = int(round(config.PROBABLE_MATCH_AMOUNT_TOLERANCE_RUPEES * 100))
        lo = np.searchsorted(amounts, amount - tol, side="left")
        hi = np.searchsorted(amounts, amount + tol, side="right")
        near = order[lo:hi]
        if len(near):
            gaps = day_gap(self.date[near], settled_date)
            positions.update(near[gaps <= config.DATE_PROBABLE_WINDOW_DAYS].tolist())

        return [p for p in positions if self.direction[p] == direction]


# ---------------------------------------------------------------------------
# Steps 3-4: candidate scoring
# ---------------------------------------------------------------------------

def score_candidate(index, pos, ledger_ref, amount, settled_date):
    """Every number here is derived from actual evidence - never a flat
    "EXACT=100 / PROBABLE=75" style constant."""
    reference_match = index.reference_level(ledger_ref, pos)

    amount_diff_rupees = abs(amount - int(index.amount[pos])) / 100.0
    if amount_diff_rupees <= config.AMOUNT_EXACT_TOLERANCE_RUPEES:
        amount_score = 1.0
    elif amount_diff_rupees <= config.AMOUNT_VARIANCE_TOLERANCE_RUPEES:
        amount_score = 1.0 - 0.5 * (amount_diff_rupees / config.AMOUNT_VARIANCE_TOLERANCE_RUPEES)
    else:
        excess = amount_diff_rupees - config.AMOUNT_VARIANCE_TOLERANCE_RUPEES
        amount_score = max(0.0, 0.5 - 0.5 * (excess / (config.AMOUNT_VARIANCE_TOLERANCE_RUPEES * 4)))

    date_gap_days = int(day_gap(index.date[pos], settled_date))
    if date_gap_days <= config.SETTLEMENT_WINDOW_DAYS:
        date_score = 1.0
    elif date_gap_days <= config.DATE_PROBABLE_WINDOW_DAYS:
        span = config.DATE_PROBABLE_WINDOW_DAYS - config.SETTLEMENT_WINDOW_DAYS
        date_score = 1.0 - 0.5 * ((date_gap_days - config.SETTLEMENT_WINDOW_DAYS) / span)
    else:
        date_score = max(0.0, 0.5 - 0.05 * (date_gap_days - config.DATE_PROBABLE_WINDOW_DAYS))

    confidence = 100 * (
        config.WEIGHT_REFERENCE_MATCH * reference_match
        + config.WEIGHT_AMOUNT_AGREEMENT * amount_score
        + config.WEIGHT_DATE_PROXIMITY * date_score
    )

    return {
        "bank_txn_id": index.txn_ids[pos],
        "bank_amount": int(index.amount[pos]),
        "bank_value_date": index.value_dates[pos],
        "reference_match": reference_match,
        "amount_diff_rupees": round(amount_diff_rupees, 2),
        "date_gap_days": date_gap_days,
        "confidence_score": round(confidence, 1),
    }


def generate_candidates(index, ledger_row):
    settled_date = np.datetime64(ledger_row["settled_at"].date(), "D")
    amount = int(round(float(ledger_row["amount"])))
    positions = index.candidates(ledger_row["ref_norm"], ledger_row["direction"], amount, settled_date)
    cands = [score_candidate(index, p, ledger_row["ref_norm"], amount, settled_date) for p in positions]
    cands.sort(key=lambda c: (-c["confidence_score"], c["bank_txn_id"]))
    return cands


# ---------------------------------------------------------------------------
# Steps 6-7: decision + exception classification
# ---------------------------------------------------------------------------

def decide(candidate_count, best, self_ambiguous, bank_contended):
    """Returns (decision, reason). Every branch names the exact evidence
    that drove it - no branch ever asserts an unproven cause."""
    if candidate_count == 0:
        return "EXCEPTION", "No matching bank record was found within the reconciliation window."

    if bank_contended:
        return "ABSTAIN", "Another ledger entry claims the same bank transaction with comparable confidence."

    if self_ambiguous:
        return "ABSTAIN", "Two or more bank transactions match this ledger entry with comparable confidence."

    ref_exact = best["reference_match"] == 1.0
    ref_partial = best["reference_match"] == config.FUZZY_REFERENCE_SCORE
    amount_exact = best["amount_diff_rupees"] <= config.AMOUNT_EXACT_TOLERANCE_RUPEES
    amount_within_variance = best["amount_diff_rupees"] <= config.AMOUNT_VARIANCE_TOLERANCE_RUPEES
    within_window = best["date_gap_days"] <= config.SETTLEMENT_WINDOW_DAYS

    if ref_exact and amount_exact and within_window and best["confidence_score"] >= config.AUTO_RESOLVE_THRESHOLD:
        return "AUTO_RESOLVE", "Exact reference, exact amount, credited within the expected settlement window."

    if ref_exact and not amount_within_variance:
        return "EXCEPTION", "Reference matches but the amount differs beyond the acceptable variance tolerance."

    if ref_exact and amount_within_variance and not amount_exact:
        return "HUMAN_REVIEW", "Reference matches; amount is within tolerance but not exact."

    if ref_exact and amount_exact and not within_window:
        return "HUMAN_REVIEW", "Reference and amount match, but the credit landed outside the expected settlement window."

    if ref_partial and amount_within_variance and best["confidence_score"] >= config.HUMAN_REVIEW_THRESHOLD:
        return "HUMAN_REVIEW", ("Reference only partially matches (truncated or one character off); "
                                "confirm against the bank narration before posting.")

    if best["confidence_score"] >= config.HUMAN_REVIEW_THRESHOLD:
        return "HUMAN_REVIEW", "No exact reference match; amount and date evidence give a probable, unconfirmed match."

    return "EXCEPTION", "The best available candidate has too little evidence to resolve automatically."


def classify_case_type(ledger_type, decision, best, bank_contended, self_ambiguous):
    """Maps the decision + evidence onto one of the named exception classes.
    This is the SAME function for every row - one controller, not one
    product per exception type.

    This mirrors decide()'s branches on purpose: whatever evidence made
    decide() choose HUMAN_REVIEW/EXCEPTION is exactly what determines the
    case_type here, so the two functions can never quietly disagree."""
    if decision == "AUTO_RESOLVE":
        return "CLEAN_MATCH"
    if bank_contended:
        return "PAYMENT_STATE_AMBIGUITY"
    if self_ambiguous:
        return "DUPLICATE_BANK_ENTRY"
    if ledger_type == "refund":
        # Whether the debit is missing entirely or just mismatched, a
        # refund-leg problem is always this class, never a settlement one.
        return "REFUND_RECONCILIATION_EXCEPTION"
    if best is None:
        return "MISSING_OR_DELAYED_SETTLEMENT"

    ref_exact = best["reference_match"] == 1.0
    amount_exact = best["amount_diff_rupees"] <= config.AMOUNT_EXACT_TOLERANCE_RUPEES
    within_window = best["date_gap_days"] <= config.SETTLEMENT_WINDOW_DAYS

    if ref_exact and not amount_exact:
        # Covers both the small (HUMAN_REVIEW) and large (EXCEPTION) variance
        # cases from decide() - severity already lives in the decision column.
        return "SETTLEMENT_VARIANCE"
    if ref_exact and amount_exact and not within_window:
        return "MISSING_OR_DELAYED_SETTLEMENT"
    # A candidate exists but the reference does not confirm it.
    return "REFERENCE_MISMATCH"


RECOMMENDED_ACTION = {
    "CLEAN_MATCH": "No action needed.",
    "SETTLEMENT_VARIANCE": "Compare against the settlement's fee/tax break-down; escalate to Razorpay settlements support if the gap remains unexplained.",
    "MISSING_OR_DELAYED_SETTLEMENT": "Re-check the bank statement after the settlement window elapses; if still missing, raise a ticket with the settlement_id and bank_reference.",
    "REFUND_RECONCILIATION_EXCEPTION": "Confirm refund status via the Refunds dashboard/API and cross-check the acquirer reference with the bank; escalate if the refund is more than a few days old.",
    "PAYMENT_STATE_AMBIGUITY": "Manually check settlement webhook logs to confirm whether a duplicate settlement.processed event was received.",
    "DUPLICATE_BANK_ENTRY": "Confirm with the bank whether one of the two credits is a duplicate deposit before adjusting the ledger.",
    "REFERENCE_MISMATCH": "A bank row fits on amount and date but its reference does not confirm it; check the bank narration/UTR before posting the match.",
}


# ---------------------------------------------------------------------------
# Step 5: contention between ledger rows
# ---------------------------------------------------------------------------

def resolve_contention(candidates_by_entity, max_rounds=50):
    """Several ledger rows may want the same bank transaction.

    * If their claims are of comparable strength (within AMBIGUITY_MARGIN of
      the strongest) none of them can safely own it -> all are "contended"
      and will ABSTAIN (e.g. a duplicated settlement webhook).
    * A clearly weaker claim LOSES the bank row. A reference-anchored match
      (confidence ~100) must not be held hostage by another ledger entry
      that only hit the same row by coincidence of amount and date (~50).
      The loser drops that candidate and is re-evaluated on what is left.

    Mutates candidates_by_entity. Returns (contended entity ids, {entity: [bank ids lost]}).
    """
    lost = defaultdict(list)
    contended = set()
    for _ in range(max_rounds):
        claims = defaultdict(list)
        for entity_id, cands in candidates_by_entity.items():
            if cands and cands[0]["confidence_score"] >= config.HUMAN_REVIEW_THRESHOLD:
                claims[cands[0]["bank_txn_id"]].append((cands[0]["confidence_score"], entity_id))

        contended = set()
        changed = False
        for bank_txn_id, claimants in claims.items():
            if len(claimants) < 2:
                continue
            top = max(score for score, _ in claimants)
            contenders = [eid for score, eid in claimants if top - score < config.AMBIGUITY_MARGIN]
            losers = [eid for score, eid in claimants if top - score >= config.AMBIGUITY_MARGIN]
            if len(contenders) > 1:
                contended.update(contenders)
            for eid in losers:
                candidates_by_entity[eid] = [c for c in candidates_by_entity[eid] if c["bank_txn_id"] != bank_txn_id]
                lost[eid].append(bank_txn_id)
                changed = True
        if not changed:
            break
    return contended, dict(lost)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def to_rupees(paise):
    return round(float(paise) / 100.0, 2)


def reconcile(ledger_raw, bank_raw):
    """Per-ledger-entity decisions (the original interface)."""
    return reconcile_both_sides(ledger_raw, bank_raw)[0]


def find_unmatched_bank_rows(bank, result_df):
    """Bank rows that NO ledger entry points at: unknown credits/debits, or the
    second leg of a duplicate deposit. A reconciliation that only walks the
    ledger side would never show these."""
    claimed = set(result_df["bank_txn_id"].replace("", np.nan).dropna())
    unmatched = bank[~bank["bank_txn_id"].isin(claimed)]
    cols = [c for c in ["bank_txn_id", "bank_reference", "txn_type", "amount", "value_date", "narration"] if c in unmatched]
    out = unmatched[cols].copy()
    out["amount_rupees"] = (out["amount"].astype(float) / 100.0).round(2)
    out["reason"] = "No ledger entry points at this bank transaction."
    return out.reset_index(drop=True)


def reconcile_both_sides(ledger_raw, bank_raw):
    """Returns (per-ledger decisions, unmatched bank rows)."""
    ledger, bank = normalize(ledger_raw, bank_raw)

    duplicate_bank_ids = detect_duplicate_bank_rows(bank)
    duplicate_ledger_ids = detect_duplicate_ledger_rows(ledger)

    index = BankIndex(bank)

    # Step 3-4: candidates + scores for every ledger row.
    candidates_by_entity = {row["entity_id"]: generate_candidates(index, row) for _, row in ledger.iterrows()}

    # Step 5: bank transactions that more than one ledger row wants.
    contended_entities, lost_claims = resolve_contention(candidates_by_entity)

    rows = []
    for _, ledger_row in ledger.iterrows():
        entity_id = ledger_row["entity_id"]
        cands = candidates_by_entity[entity_id]
        candidate_count = len(cands)
        best = cands[0] if cands else None
        second = cands[1] if candidate_count > 1 else None

        self_ambiguous = bool(
            best and second and (best["confidence_score"] - second["confidence_score"]) < config.AMBIGUITY_MARGIN
        )
        bank_contended = entity_id in contended_entities

        decision, reason = decide(candidate_count, best, self_ambiguous, bank_contended)
        case_type = classify_case_type(ledger_row["type"], decision, best, bank_contended, self_ambiguous)

        if entity_id in duplicate_ledger_ids and case_type == "PAYMENT_STATE_AMBIGUITY":
            reason += " Duplicate ledger entries were also detected for this payment_id/reference/amount combination."
        if best and best["bank_txn_id"] in duplicate_bank_ids and case_type == "DUPLICATE_BANK_ENTRY":
            reason += " The matching bank transaction itself appears more than once in the statement."

        evidence = {
            "direction": ledger_row["direction"],
            "duplicate_ledger_group": entity_id in duplicate_ledger_ids,
            "duplicate_bank_group": bool(best and best["bank_txn_id"] in duplicate_bank_ids),
            "lost_claims_to_stronger_match": lost_claims.get(entity_id, []),
            "candidates": [
                {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in c.items()}
                for c in cands[:3]
            ],
        }

        rows.append({
            "entity_id": entity_id,
            "case_type": case_type,
            "order_id": ledger_row["order_id"],
            "payment_id": ledger_row["payment_id"],
            "method": ledger_row.get("method", ""),
            "settlement_id": entity_id if ledger_row["type"] == "payment" else "",
            "refund_id": entity_id if ledger_row["type"] == "refund" else "",
            "bank_txn_id": best["bank_txn_id"] if best else "",
            "expected_amount": to_rupees(ledger_row["amount"]),
            "actual_amount": to_rupees(best["bank_amount"]) if best else "",
            "variance": round(to_rupees(best["bank_amount"]) - to_rupees(ledger_row["amount"]), 2) if best else "",
            "transaction_date": ledger_row["created_at"].date().isoformat(),
            "settlement_date": ledger_row["settled_at"].date().isoformat(),
            "bank_value_date": best["bank_value_date"].date().isoformat() if best else "",
            "candidate_count": candidate_count,
            "confidence_score": best["confidence_score"] if best else 0.0,
            "evidence": json.dumps(evidence),
            "reason": reason,
            "recommended_action": RECOMMENDED_ACTION[case_type],
            "decision": decision,
            "status": "RESOLVED" if decision == "AUTO_RESOLVE" else "OPEN",
        })

    result_df = pd.DataFrame(rows)
    return result_df, find_unmatched_bank_rows(bank, result_df)


def read_inputs():
    """CSVs are read with references as text: a numeric read would turn a
    blank reference into a float and corrupt every other one."""
    ledger_raw = pd.read_csv(config.INTERNAL_LEDGER_CSV, dtype={"bank_reference": str})
    bank_raw = pd.read_csv(config.BANK_STATEMENT_CSV, dtype={"bank_reference": str})
    return ledger_raw, bank_raw


def main():
    ledger_raw, bank_raw = read_inputs()

    result_df, unmatched_bank = reconcile_both_sides(ledger_raw, bank_raw)

    matches_df = result_df[result_df["decision"] == "AUTO_RESOLVE"].copy()
    exceptions_df = result_df[result_df["decision"] != "AUTO_RESOLVE"].copy()

    # exceptions.csv gets a friendly, sequential case_id for the demo/UI.
    exceptions_df = exceptions_df.reset_index(drop=True)
    exceptions_df.insert(0, "case_id", [f"EXC-{i + 1:03d}" for i in range(len(exceptions_df))])
    matches_df = matches_df.reset_index(drop=True)
    matches_df.insert(0, "case_id", [f"MATCH-{i + 1:03d}" for i in range(len(matches_df))])

    matches_df.to_csv(config.MATCHES_CSV, index=False)
    exceptions_df.to_csv(config.EXCEPTIONS_CSV, index=False)
    unmatched_bank.to_csv(config.UNMATCHED_BANK_CSV, index=False)

    print(f"Reconciled {len(result_df)} ledger entities.")
    print(f"  AUTO_RESOLVE : {len(matches_df)}  -> {config.MATCHES_CSV}")
    print(f"  Needs attention (HUMAN_REVIEW/ABSTAIN/EXCEPTION): {len(exceptions_df)} -> {config.EXCEPTIONS_CSV}")
    print(f"  Bank rows no ledger entry points at: {len(unmatched_bank)} "
          f"(Rs {unmatched_bank['amount_rupees'].sum():,.2f}) -> {config.UNMATCHED_BANK_CSV}")
    print("\nBreakdown of what needs attention, by decision:")
    print(exceptions_df["decision"].value_counts().to_string())
    print("\nBreakdown of what needs attention, by case_type:")
    print(exceptions_df["case_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
