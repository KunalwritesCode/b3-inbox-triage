# Tests for src/predict.py: the saved-model command in the PRD's guardrails (empty, nonsense, missing model)
# Run from the repository root:  python -m pytest tests/test_predict.py -q

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import predict    # noqa: E402
import settings   # noqa: E402

ROUTES = set(settings.QUEUES) | {'HUMAN'}


@pytest.fixture(scope='module')
def bundle():
    return predict.load_bundle(settings.BASELINE_MODEL)


@pytest.fixture(scope='module')
def intent_to_queue():
    return pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']


def test_matches_committed_validation_predictions(bundle, intent_to_queue):
    # One message at a time must route exactly as src/baseline.py did for the scored file
    val = pd.read_csv(settings.VAL).sample(200, random_state=0)
    scored = pd.read_csv(f"{settings.VAL_RESULTS}/baseline.csv").set_index('id')['queue']
    for msg_id, text in zip(val['id'], val['text']):
        queue, confidence = predict.predict(text, bundle, intent_to_queue)
        assert queue == scored[msg_id], (msg_id, text)
        assert 0 <= confidence <= 1


@pytest.mark.parametrize('text', ['', '   ', None])
def test_empty_goes_to_human(text, bundle, intent_to_queue):
    assert predict.predict(text, bundle, intent_to_queue) == ('HUMAN', 0.0)


@pytest.mark.parametrize('text', ['asdfgh', 'qwerty zxcvbn', '12345', 'Will it rain in Goa this weekend?'])
def test_nonsense_and_off_topic_go_to_human(text, bundle, intent_to_queue):
    queue, _ = predict.predict(text, bundle, intent_to_queue)
    assert queue == 'HUMAN'


def test_clear_fraud_message_is_routed(bundle, intent_to_queue):
    queue, confidence = predict.predict("There's a payment on my card I don't recognise.", bundle, intent_to_queue)
    assert queue == 'FRAUD' and confidence >= bundle['config']['fraud_rule_p']


def test_missing_model_stops_with_message():
    with pytest.raises(SystemExit) as e:
        predict.load_bundle('models/does_not_exist.pkl')
    assert 'No saved model' in str(e.value)


def test_command_line_prints_queue_and_confidence(capsys):
    queue, confidence = predict.main(['my card was stolen'])
    assert queue in ROUTES
    assert capsys.readouterr().out.strip() == f"{queue}\tconfidence {confidence:.2f}"
