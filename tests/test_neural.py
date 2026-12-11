"""Check the saved neural model using the same inference path as the CLI."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import neural
import predict


@pytest.fixture(scope='module')
def saved():
    neural.torch.set_num_threads(2)
    return neural.load_model(ROOT / neural.settings.NEURAL_MODEL)


@pytest.mark.parametrize('text', ['', '  ', '!?', 'qzxvvv', 'card ' * 97])
def test_unsafe_input_defers(saved, text):
    model, bundle = saved
    frame = pd.DataFrame({'id': ['guard'], 'text': [text]})
    probs = neural.probabilities(model, bundle, frame)
    assert neural.predict(probs, **bundle['policy']).queue.tolist() == ['HUMAN']


def test_saved_model_reproduces_scored_predictions(saved):
    model, bundle = saved
    val = pd.read_csv(ROOT / neural.settings.VAL)
    folder = ROOT / neural.settings.VAL_RESULTS
    expected = pd.read_csv(folder / 'neural.csv')
    probs = neural.probabilities(model, bundle, val)
    pred = neural.predict(probs, **bundle['policy'])
    pd.testing.assert_frame_equal(pred[['id', 'queue']], expected[['id', 'queue']])
    np.testing.assert_allclose(pred.confidence, expected.confidence, atol=1e-6)
    np.testing.assert_allclose(probs[neural.QUEUES + ['OOS']].sum(axis=1), 1, atol=1e-6)
    score = neural.accept.summary(neural.accept.metrics(dict(zip(val.id, val.queue)),
                                                        dict(zip(pred.id, pred.queue))))
    saved_score = json.loads((folder / 'neural.json').read_text())
    assert score == {key: saved_score[key] for key in score}
    assert score['all_terms_pass']


def test_cli_batch_and_single_agree(tmp_path, capsys):
    frame = pd.DataFrame({'id': ['01', '02'], 'text': ['my card was stolen', '']})
    source, out = tmp_path / 'input.csv', tmp_path / 'out.csv'
    frame.to_csv(source, index=False)
    args = ['--model', str(ROOT / neural.settings.NEURAL_MODEL)]
    predict.main(args + ['--input', str(source), '--out', str(out)])
    batch = pd.read_csv(out, dtype={'id': str})
    assert batch.id.tolist() == ['01', '02']
    for text, expected in zip(frame.text, batch.itertuples(index=False)):
        queue, confidence = predict.main(args + [text])
        assert queue == expected.queue
        assert confidence == pytest.approx(expected.confidence, abs=1e-6)
        assert 'confidence' in capsys.readouterr().out


def test_duplicate_ids_fail(saved):
    model, bundle = saved
    frame = pd.DataFrame({'id': ['same', 'same'], 'text': ['card', 'transfer']})
    with pytest.raises(ValueError, match='unique'):
        neural.probabilities(model, bundle, frame)
