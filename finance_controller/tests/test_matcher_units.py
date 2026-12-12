"""Hand-built mini statements: each test pins ONE behaviour of the controller."""
import pandas as pd
import pytest

import config
import reconcile


def ledger_row(eid="setl_1", amount=100_000, ref="111111111111", settled="2026-08-10",
               typ="payment", payment="pay_1"):
    return {"entity_id": eid, "type": typ, "order_id": "order_1", "payment_id": payment,
            "refund_id": "", "method": "CARD", "amount": amount, "debit": 0, "credit": amount,
            "fee": 0, "tax": 0, "bank_reference": ref, "created_at": "2026-08-08", "settled_at": settled}


def bank_row(txn="T1", ref="111111111111", amount=100_000, date="2026-08-10", typ="credit", narration=None):
    return {"bank_txn_id": txn, "bank_reference": ref, "txn_type": typ, "amount": amount,
            "value_date": date, "narration": narration if narration is not None else f"NEFT {ref}"}


def run(ledger, bank):
    res = reconcile.reconcile(pd.DataFrame(ledger), pd.DataFrame(bank))
    return res.set_index("entity_id")


def test_exact_match_auto_resolves():
    r = run([ledger_row()], [bank_row()])
    assert r.loc["setl_1", "decision"] == "AUTO_RESOLVE"
    assert r.loc["setl_1", "bank_txn_id"] == "T1"


def test_reference_only_in_narration_is_recovered():
    r = run([ledger_row()], [bank_row(ref="", narration="IMPS/111111111111/RZP SETTLEMENT")])
    assert r.loc["setl_1", "decision"] == "AUTO_RESOLVE"


@pytest.mark.parametrize("bank_ref", ["UTR111111111111", " 111111-111111 "])
def test_reference_formatting_noise_is_normalised(bank_ref):
    r = run([ledger_row()], [bank_row(ref=bank_ref, narration="NEFT CR")])
    assert r.loc["setl_1", "decision"] == "AUTO_RESOLVE"


def test_truncated_reference_goes_to_human_not_auto():
    r = run([ledger_row(ref="123456789012")], [bank_row(ref="3456789012", narration="NEFT CR")])
    assert r.loc["setl_1", "decision"] == "HUMAN_REVIEW"
    assert r.loc["setl_1", "case_type"] == "REFERENCE_MISMATCH"


def test_one_digit_typo_goes_to_human_not_auto():
    r = run([ledger_row(ref="123456789012")], [bank_row(ref="123456789912", narration="NEFT CR")])
    assert r.loc["setl_1", "decision"] == "HUMAN_REVIEW"


def test_adjacent_transposition_goes_to_human():
    r = run([ledger_row(ref="123456789012")], [bank_row(ref="123456789021", narration="NEFT CR")])
    assert r.loc["setl_1", "decision"] == "HUMAN_REVIEW"


def test_one_paisa_rounding_still_auto_resolves():
    r = run([ledger_row()], [bank_row(amount=100_001)])
    assert r.loc["setl_1", "decision"] == "AUTO_RESOLVE"


def test_small_variance_needs_review_large_is_exception():
    small = run([ledger_row()], [bank_row(amount=100_000 + 2_000)])
    large = run([ledger_row()], [bank_row(amount=100_000 + 20_000)])
    assert small.loc["setl_1", "decision"] == "HUMAN_REVIEW"
    assert large.loc["setl_1", "decision"] == "EXCEPTION"
    assert large.loc["setl_1", "case_type"] == "SETTLEMENT_VARIANCE"


def test_missing_credit_is_exception():
    r = run([ledger_row()], [bank_row(txn="OTHER", ref="999999999999", amount=555_555, narration="X")])
    assert r.loc["setl_1", "decision"] == "EXCEPTION"
    assert r.loc["setl_1", "case_type"] == "MISSING_OR_DELAYED_SETTLEMENT"


def test_late_credit_goes_to_review():
    r = run([ledger_row()], [bank_row(date="2026-08-24")])
    assert r.loc["setl_1", "decision"] == "HUMAN_REVIEW"


def test_weekend_is_not_late():
    # Friday settlement date, credit lands Monday: 1 business day, on time.
    r = run([ledger_row(settled="2026-08-07")], [bank_row(date="2026-08-10")])
    assert r.loc["setl_1", "decision"] == "AUTO_RESOLVE"


def test_weekend_is_late_in_calendar_day_mode(monkeypatch):
    monkeypatch.setattr(config, "USE_BUSINESS_DAYS", False)
    r = run([ledger_row(settled="2026-08-05")], [bank_row(date="2026-08-10")])   # 5 calendar days
    assert r.loc["setl_1", "decision"] == "HUMAN_REVIEW"


def test_duplicate_bank_credits_abstain():
    r = run([ledger_row()], [bank_row("T1"), bank_row("T2")])
    assert r.loc["setl_1", "decision"] == "ABSTAIN"


def test_duplicate_ledger_rows_abstain():
    r = run([ledger_row("setl_1"), ledger_row("setl_2")], [bank_row()])
    assert set(r["decision"]) == {"ABSTAIN"}
    assert set(r["case_type"]) == {"PAYMENT_STATE_AMBIGUITY"}


def test_lookalike_credit_without_reference_is_never_auto_resolved():
    # Ledger entry whose real credit is missing; an unrelated credit has the same amount and date.
    r = run([ledger_row()], [bank_row(ref="999999999999", narration="NEFT CR OTHER PARTY")])
    assert r.loc["setl_1", "decision"] != "AUTO_RESOLVE"


def test_weak_coincidental_claim_does_not_block_a_reference_anchored_match():
    # Row A owns T1 by reference; row B (credit missing) only shares amount/date with T1.
    ledger = [ledger_row("setl_A", ref="111111111111", payment="pay_A"),
              ledger_row("setl_B", ref="222222222222", payment="pay_B")]
    r = run(ledger, [bank_row("T1", ref="111111111111")])
    assert r.loc["setl_A", "decision"] == "AUTO_RESOLVE"
    assert r.loc["setl_B", "decision"] == "EXCEPTION"


def test_credit_cannot_satisfy_a_refund():
    refund = ledger_row("rfnd_1", typ="refund", payment="pay_1")
    r = run([refund], [bank_row(typ="credit")])
    assert r.loc["rfnd_1", "decision"] == "EXCEPTION"


def test_refund_matches_a_debit():
    refund = ledger_row("rfnd_1", typ="refund")
    r = run([refund], [bank_row(typ="debit")])
    assert r.loc["rfnd_1", "decision"] == "AUTO_RESOLVE"


def test_unmatched_bank_rows_are_reported():
    _, unmatched = reconcile.reconcile_both_sides(
        pd.DataFrame([ledger_row()]),
        pd.DataFrame([bank_row("T1"), bank_row("T9", ref="777777777777", amount=42_000, narration="GST PAYMENT")]))
    assert unmatched["bank_txn_id"].tolist() == ["T9"]
