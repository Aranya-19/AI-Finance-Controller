"""The matcher and the baselines must never read the answer key."""
import ast
import os

import pandas as pd

import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source(name):
    with open(os.path.join(ROOT, name)) as f:
        return f.read()


def _code_mentions_ground_truth(code):
    """True if the CODE (not docstrings/comments) refers to the answer key."""
    tree = ast.parse(code)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant):
            docstrings.add(id(node.body[0].value))
    for node in ast.walk(tree):
        text = None
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.alias):
            text = node.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            text = node.value
        if text and "ground_truth" in text.lower():
            return True
    return False


def test_matcher_and_baselines_never_touch_ground_truth():
    for name in ("reconcile.py", "baselines.py", "agent_explain.py"):
        assert not _code_mentions_ground_truth(source(name)), name


def test_the_leak_detector_actually_detects():
    assert _code_mentions_ground_truth("import config\nx = config.GROUND_TRUTH_CSV")
    assert _code_mentions_ground_truth("pd.read_csv('data/ground_truth.csv')")
    assert not _code_mentions_ground_truth('"""never opens ground_truth.csv"""\nx = 1')


def test_matcher_inputs_have_no_answer_columns():
    ledger, bank = pd.read_csv(config.INTERNAL_LEDGER_CSV), pd.read_csv(config.BANK_STATEMENT_CSV)
    leaked = {"case_type", "expected_decision", "true_bank_txn_id", "noise_tag", "is_clean", "role"}
    assert not leaked & set(ledger.columns)
    assert not leaked & set(bank.columns)
