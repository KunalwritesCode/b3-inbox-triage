# Tests for src/confusion.py: the matrix must give the same counts as the client's metrics()
# Run from the repository root:  python -m pytest tests/test_confusion.py -q

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import confusion   # noqa: E402
import settings    # noqa: E402

from accept import metrics   # noqa: E402  (confusion.py puts client/ on the path)


def test_hand_made_case():
    gold = {'1': 'FRAUD', '2': 'FRAUD', '3': 'FRAUD', '4': 'CARDS', '5': 'CARDS', '6': 'OUT_OF_SCOPE', '7': 'OUT_OF_SCOPE'}
    pred = {'1': 'FRAUD', '2': 'HUMAN', '3': 'CASH', '4': 'CARDS', '5': 'FRAUD', '6': 'HUMAN', '7': 'ACCOUNT'}
    cm = confusion.confusion(gold, pred)
    assert list(cm.index) == ['FRAUD', 'CARDS', 'OUT_OF_SCOPE']   # empty rows dropped, the bank's order kept
    assert list(cm.columns) == confusion.COLS
    assert cm.values.sum() == len(gold)
    assert confusion.counts_from(cm) == {'n': 7, 'auto': 5, 'mis': 3, 'fraud_missed': 1, 'oos_auto': 1}
    confusion.check(cm, gold, pred)   # would stop on a disagreement


@pytest.mark.parametrize('set_name,gold_path,pred_path', confusion.RUNS)
def test_saved_predictions_match_scorer(set_name, gold_path, pred_path):
    gold = confusion.load_gold(gold_path)
    pred = confusion.load_pred(pred_path, gold)
    cm = confusion.confusion(gold, pred)
    m = metrics(gold, pred)
    assert confusion.counts_from(cm) == {k: m[k] for k in ('n', 'auto', 'mis', 'fraud_missed', 'oos_auto')}
    assert set(cm.index) <= set(settings.QUEUES) | {'OUT_OF_SCOPE'}
