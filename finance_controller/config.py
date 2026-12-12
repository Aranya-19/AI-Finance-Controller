"""
config.py
---------
Single place for every path, threshold, and weight used across the project.

Nothing in here is "AI" — it's just the dials a finance-ops person could
reasonably want to tune (settlement window, tolerance for a variance,
how confident the model must be before it auto-resolves something).
Keeping them here means reconcile.py and generate_data.py never have a
bare number like `90` or `5` floating in the middle of a formula.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# FC_DATA_DIR lets the same code run on the legacy synthetic data (default)
# or on the Olist-based benchmark data (see generate_realistic.py) without
# touching any file.
DATA_DIR = os.environ.get("FC_DATA_DIR") or os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")          # downloaded public data (git-ignored)
RESULTS_DIR = os.path.join(BASE_DIR, "results")          # benchmark tables, figures

ORDERS_CSV = os.path.join(DATA_DIR, "orders.csv")
PAYMENTS_CSV = os.path.join(DATA_DIR, "payments.csv")
SETTLEMENTS_CSV = os.path.join(DATA_DIR, "settlements.csv")
REFUNDS_CSV = os.path.join(DATA_DIR, "refunds.csv")

INTERNAL_LEDGER_CSV = os.path.join(DATA_DIR, "internal_ledger.csv")
BANK_STATEMENT_CSV = os.path.join(DATA_DIR, "bank_statement.csv")

# The matcher (reconcile.py) must NEVER open this file. It exists purely
# so evaluate.py can grade the matcher's decisions after the fact.
GROUND_TRUTH_CSV = os.path.join(DATA_DIR, "ground_truth.csv")

MATCHES_CSV = os.path.join(DATA_DIR, "matches.csv")
EXCEPTIONS_CSV = os.path.join(DATA_DIR, "exceptions.csv")
METRICS_JSON = os.path.join(DATA_DIR, "metrics.json")
UNMATCHED_BANK_CSV = os.path.join(DATA_DIR, "unmatched_bank.csv")
GROUND_TRUTH_BANK_CSV = os.path.join(DATA_DIR, "ground_truth_bank.csv")

# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
NUM_ORDERS = 100

# Approximate mix of injected ground-truth scenarios. Must sum to 1.0.
# CLEAN_MATCH is the "happy path" - everything else is a deliberately
# injected exception used to test whether the matcher abstains correctly.
CASE_MIX = {
    "CLEAN_MATCH": 0.50,
    "SETTLEMENT_VARIANCE": 0.12,
    "MISSING_SETTLEMENT": 0.10,
    "DELAYED_SETTLEMENT": 0.08,
    "REFUND_EXCEPTION": 0.10,
    "PAYMENT_STATE_AMBIGUITY": 0.06,
    "DUPLICATE_BANK_ENTRY": 0.04,
}

PAYMENT_METHODS = ["UPI", "CARD", "NETBANKING", "WALLET", "EMI"]

# Simplified fee model used ONLY to build synthetic settlement amounts.
# This is not a claim about Razorpay's real pricing - just enough to make
# "settlement amount = payment amount - fee - tax" hold for clean cases.
MDR_RATE = 0.02   # merchant discount rate charged on the payment amount
GST_RATE = 0.18   # GST charged on top of the fee

# A settlement is expected to reach the bank within this many days of
# settlement being marked "processed" by the gateway.
SETTLEMENT_WINDOW_DAYS = 2

# ---------------------------------------------------------------------------
# Reconciliation thresholds (used by reconcile.py, never by generate_data.py)
# ---------------------------------------------------------------------------
# Amounts below this many rupees apart are treated as "exactly equal"
# (guards against paisa-level float noise).
AMOUNT_EXACT_TOLERANCE_RUPEES = 0.01

# A variance up to this many rupees is still recognisably "the same
# transaction" but must be flagged rather than silently auto-resolved.
AMOUNT_VARIANCE_TOLERANCE_RUPEES = 50.0

# A "probable" (no reference match) candidate is only considered if the
# ledger and bank dates are within this many days of each other...
DATE_PROBABLE_WINDOW_DAYS = 5

# ...AND the amount is essentially exact (2 paise: covers +/-1 paisa
# rounding on the bank side and nothing more). This was Rs 2.00 in the first
# version - fine for 100 orders, but on real Olist amounts (many payments of
# Rs 40-150) it admitted ~10 junk candidates per ledger row, so it was
# tightened. See README -> "What broke when it met real data". Without a reference to anchor on,
# a wide amount tolerance would let unrelated bank rows "coincidentally"
# match just because they happen to fall in the same date window - this
# is intentionally much tighter than AMOUNT_VARIANCE_TOLERANCE_RUPEES,
# which only applies once a reference match already anchors the pair.
PROBABLE_MATCH_AMOUNT_TOLERANCE_RUPEES = 0.02

# Confidence score (0-100) needed to auto-resolve without a human looking.
# (In practice AUTO_RESOLVE also requires exact reference + exact amount +
# on-time credit - see decide() in reconcile.py. This threshold is a
# belt-and-suspenders numeric floor on top of those explicit checks.)
AUTO_RESOLVE_THRESHOLD = 90
# Below this, there isn't even enough evidence for a routed human review -
# it goes to EXCEPTION instead. Deliberately below the "exact amount, no
# reference, good date" score (~50) so a plausible-but-unconfirmed match
# still reaches a human instead of being silently written off.
HUMAN_REVIEW_THRESHOLD = 45

# If the best and second-best candidate for the same ledger entry score
# within this many points of each other, we cannot safely tell them apart
# -> ABSTAIN instead of guessing.
AMBIGUITY_MARGIN = 8

# Evidence weights for confidence_score. Must sum to 1.0.
WEIGHT_REFERENCE_MATCH = 0.50
WEIGHT_AMOUNT_AGREEMENT = 0.35
WEIGHT_DATE_PROXIMITY = 0.15

# ---------------------------------------------------------------------------
# Matching refinements (added with the real-data benchmark)
# ---------------------------------------------------------------------------
# Settlement timing is measured in BUSINESS days: a Friday settlement that
# credits on Monday is on time. Set FC_BUSINESS_DAYS=0 to use calendar days
# (the original behaviour, used by the legacy-data regression test).
USE_BUSINESS_DAYS = os.environ.get("FC_BUSINESS_DAYS", "1") != "0"

# A bank reference can be recovered from the narration text (12-digit UTR).
UTR_DIGITS = 12

# "Partial" reference evidence: the bank kept only the tail of the UTR
# (>= FUZZY_MIN_SUFFIX_DIGITS digits) or the UTR is one character off
# (typo / adjacent transposition). Scored below an exact match and NEVER
# auto-resolved - it is routed to a human with the evidence attached.
FUZZY_REFERENCE_SCORE = 0.8
FUZZY_MIN_SUFFIX_DIGITS = 8

# ---------------------------------------------------------------------------
# Real-data benchmark (generate_realistic.py / benchmark.py)
# ---------------------------------------------------------------------------
OLIST_BASE_URL = "https://raw.githubusercontent.com/Athospd/work-at-olist-data/master/datasets"
OLIST_PAYMENTS_CSV = os.path.join(RAW_DIR, "olist_order_payments_dataset.csv")
OLIST_ORDERS_CSV = os.path.join(RAW_DIR, "olist_orders_dataset.csv")

# One month of real Olist orders (approval timestamps are real).
OLIST_WINDOW_START = "2018-03-01"
OLIST_WINDOW_DAYS = 31
OLIST_SAMPLE_PAYMENTS = 6000

# Olist payment_type -> Razorpay-style method. Olist has no UPI/wallet
# data, so UPI never appears in the benchmark; voucher is the closest
# analogue to a wallet/prepaid instrument.
OLIST_METHOD_MAP = {
    "credit_card": "CARD",
    "debit_card": "CARD",
    "boleto": "NETBANKING",
    "voucher": "WALLET",
}
# credit_card with >1 installments is treated as EMI.

# Case mixes for the benchmark. "realistic": ~9% problems, like a healthy
# merchant. "stress": half the book is broken (the legacy demo's mix).
BENCH_MIX_REALISTIC = {
    "CLEAN": 0.910, "SETTLEMENT_VARIANCE": 0.012, "MISSING_SETTLEMENT": 0.012,
    "DELAYED_SETTLEMENT": 0.010, "REFUND_EXCEPTION": 0.020,
    "PAYMENT_STATE_AMBIGUITY": 0.008, "DUPLICATE_BANK_ENTRY": 0.008,
    "LOOKALIKE_MISSING": 0.020,
}
BENCH_MIX_STRESS = {
    "CLEAN": 0.50, "SETTLEMENT_VARIANCE": 0.12, "MISSING_SETTLEMENT": 0.08,
    "DELAYED_SETTLEMENT": 0.08, "REFUND_EXCEPTION": 0.10,
    "PAYMENT_STATE_AMBIGUITY": 0.06, "DUPLICATE_BANK_ENTRY": 0.04,
    "LOOKALIKE_MISSING": 0.02,
}
BENCH_REFUND_RATE = 0.045        # share of clean payments that are later refunded
BENCH_PARTIAL_REFUND_SHARE = 0.30
BENCH_BANK_NOISE_RATE = 0.025    # unrelated bank rows, as a share of bank rows

