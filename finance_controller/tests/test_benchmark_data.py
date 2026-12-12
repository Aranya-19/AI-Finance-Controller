"""Properties of the Olist-based generator (skipped if the raw data is not downloaded)."""
import os

import pandas as pd
import pytest

import config
import generate_realistic as gr
import reconcile

pytestmark = pytest.mark.skipif(
    not os.path.exists(config.OLIST_PAYMENTS_CSV), reason="run `python download_data.py` first")


@pytest.fixture(scope="module")
def olist():
    return gr.load_olist()


@pytest.fixture(scope="module")
def frames(olist):
    return gr.build_dataset(seed=7, n_payments=1500, olist=olist)


def test_generator_is_deterministic(olist):
    a = gr.build_dataset(seed=3, n_payments=400, olist=olist)
    b = gr.build_dataset(seed=3, n_payments=400, olist=olist)
    pd.testing.assert_frame_equal(a["ledger"], b["ledger"])
    pd.testing.assert_frame_equal(a["bank"], b["bank"])


def test_different_seeds_give_different_datasets(olist):
    a = gr.build_dataset(seed=3, n_payments=400, olist=olist)
    b = gr.build_dataset(seed=4, n_payments=400, olist=olist)
    assert set(a["ledger"]["entity_id"]).isdisjoint(set(b["ledger"]["entity_id"]))


def test_base_amounts_are_real_olist_amounts(frames, olist):
    real = set(olist["amount"])
    assert set(frames["payments"]["amount"]).issubset(real)


def test_every_ledger_entity_has_ground_truth(frames):
    assert set(frames["ledger"]["entity_id"]) == set(frames["ground_truth"]["entity_id"])


def test_no_answer_columns_leak_into_matcher_inputs(frames):
    leaked = {"case_type", "expected_decision", "true_bank_txn_id", "noise_tag", "is_clean", "role"}
    assert not leaked & set(frames["ledger"].columns)
    assert not leaked & set(frames["bank"].columns)


def test_amounts_collide_a_lot(frames):
    """The point of real data: many payments share an amount."""
    amounts = frames["ledger"][frames["ledger"]["type"] == "payment"]["amount"]
    assert amounts.duplicated(keep=False).mean() > 0.2


def test_placebo_nothing_auto_resolves_against_an_unrelated_statement(olist):
    a = gr.build_dataset(seed=11, n_payments=1500, olist=olist)
    b = gr.build_dataset(seed=12, n_payments=1500, olist=olist)
    res = reconcile.reconcile(a["ledger"], b["bank"])
    assert (res["decision"] == "AUTO_RESOLVE").sum() == 0


def test_controller_never_auto_resolves_a_real_problem(frames):
    import evaluate
    res = reconcile.reconcile(frames["ledger"], frames["bank"])
    m, _ = evaluate.grade(res[["entity_id", "decision", "bank_txn_id", "expected_amount", "method"]],
                          frames["ground_truth"])
    assert m["false_reconciliation_count"] == 0
    assert m["exception_detection_recall"] == 1.0
