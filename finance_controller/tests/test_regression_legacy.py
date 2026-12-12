"""The refactor (indexes, narration parsing, contention margin, business days)
must not change a single decision on the ORIGINAL 100-order synthetic data
when run in the original calendar-day mode."""
import os

import pandas as pd
import pytest

import config
import reconcile

GOLDEN = os.path.join(os.path.dirname(__file__), "golden_legacy_v1.csv")


def test_legacy_decisions_are_unchanged(monkeypatch):
    monkeypatch.setattr(config, "USE_BUSINESS_DAYS", False)
    ledger, bank = reconcile.read_inputs()
    now = reconcile.reconcile(ledger, bank)[["entity_id", "decision", "case_type", "bank_txn_id"]]
    now = now.fillna("").sort_values("entity_id").reset_index(drop=True)
    golden = pd.read_csv(GOLDEN, dtype=str).fillna("").sort_values("entity_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(now, golden, check_dtype=False)


def test_legacy_decisions_do_not_change_in_business_day_mode():
    ledger, bank = reconcile.read_inputs()
    now = reconcile.reconcile(ledger, bank)[["entity_id", "decision"]].sort_values("entity_id").reset_index(drop=True)
    golden = pd.read_csv(GOLDEN, dtype=str)[["entity_id", "decision"]].sort_values("entity_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(now, golden, check_dtype=False)
