# Smoke tests for src/baseline.py: every setup the grid trained must build, predict and route.
# Each grid setup is fitted on a small sample of training (5 messages per intent), so the suite runs in minutes.
# Run from the repository root:  python -m pytest tests/test_baseline.py -q

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))

import baseline   # noqa: E402
import grid       # noqa: E402
import settings   # noqa: E402

GRID_KEYS = list(pd.read_csv(settings.GRID_MODELS)['key'])
ROUTES = set(settings.QUEUES) | {'HUMAN'}


@pytest.fixture(scope='module')
def small_sets():
    sets = baseline.add_lemmas(baseline.load_sets())
    sets['train'] = sets['train'].groupby('category', group_keys=False).head(5).reset_index(drop=True)
    sets['oos_train'] = sets['oos_train'].head(10)
    sets['val'] = sets['val'].sample(200, random_state=0).reset_index(drop=True)
    sets['field_a'] = sets['field_a'].head(50)
    return sets


@pytest.fixture(scope='module')
def intent_to_queue():
    return pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']


def test_grid_has_94_setups():
    assert len(GRID_KEYS) == 94 and len(set(GRID_KEYS)) == 94


def test_feature_sets_match_grid():
    assert settings.FEATURE_SETS == grid.FEATURES


def test_settings_default_is_grid_pick():
    # DEC-014: the grid's pick is THE baseline
    assert baseline.settings_config() == settings.PRESETS['grid_pick']


@pytest.mark.parametrize('key', GRID_KEYS)
def test_key_round_trip(key):
    cfg = baseline.config_from_key(key)
    stage = key.split('|')[0]
    assert grid.make_key({'stage': stage, **cfg}) == key


@pytest.mark.parametrize('name', sorted(settings.PRESETS))
def test_presets_are_grid_setups(name):
    cfg = settings.PRESETS[name]
    baseline.check_config(cfg)
    key = grid.make_key({'stage': 's1', **{k: cfg[k] for k in ['prep', 'feat', 'C', 'labels', 'cw', 'min_df', 'cal']}})
    assert key in GRID_KEYS
    point = baseline.grid_point(key)
    if name != 'original':   # the original's point came from the sweep, not the grid's 126-point search
        assert point == {k: cfg[k] for k in ['threshold', 'fraud_rule', 'fraud_rule_p']}


def test_route_matches_grid():
    # The decision layer must agree with the grid's at every operating point the grid tried
    rng = np.random.default_rng(0)
    raw = rng.dirichlet(np.ones(8) * 0.3, size=3000)
    probs = pd.DataFrame(raw[:, :7], columns=settings.QUEUES)
    probs.insert(0, 'id', [f"m{i}" for i in range(len(probs))])
    for with_oos in (False, True):
        p = probs.copy()
        p['OOS'] = raw[:, 7] if with_oos else 0.0
        for rule, rule_p in grid.FRAUD_RULES:
            for threshold in grid.THRESHOLDS:
                ours = dict(zip(p['id'], baseline.route(p, threshold, rule, rule_p)))
                assert ours == grid.route(p, threshold, rule, rule_p), (with_oos, rule, rule_p, threshold)


@pytest.mark.parametrize('key', GRID_KEYS)
def test_every_grid_setup_runs(key, small_sets, intent_to_queue):
    cfg = {**baseline.config_from_key(key), 'threshold': 0.5, 'fraud_rule': 'to_human', 'fraud_rule_p': 0.2}
    baseline.check_config(cfg)
    train = baseline.training_rows(cfg, small_sets)
    vectorizers, model = baseline.fit_model(cfg, train)

    expected_vecs = sum(r is not None for r in settings.FEATURE_SETS[cfg['feat']])
    assert len(vectorizers) == expected_vecs
    assert ('OUT_OF_SCOPE' in model.classes_) == (cfg['labels'] == 'intent_oos')

    for name in ['val', 'field_a']:
        df = small_sets[name]
        probs = baseline.get_queue_probs(vectorizers, model, df, intent_to_queue)
        assert len(probs) == len(df)
        total = probs[settings.QUEUES].sum(axis=1) + (probs['OOS'] if 'OOS' in probs else 0)
        assert np.allclose(total, 1.0, atol=1e-6)
        routed = baseline.route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
        assert set(routed) <= ROUTES


def test_resolve_key_uses_grid_point():
    key = 's1|none|char25|C=5|intent|cw=none|min_df=1|cal=none'
    cfg, tag = baseline.resolve(baseline.parse_args(['--key', key]))
    assert cfg == settings.PRESETS['grid_pick']
    assert tag == 'grid_s1_none_char25_C_5_intent_cw_none_min_df_1_cal_none'


def test_resolve_overrides_and_tag():
    cfg, tag = baseline.resolve(baseline.parse_args(['--preset', 'grid_alt', '--threshold', '0.6', '--tag', 'x']))
    assert cfg['threshold'] == 0.6 and cfg['feat'] == 'word11+char25' and tag == 'x'
    cfg, tag = baseline.resolve(baseline.parse_args([]))
    assert cfg == settings.PRESETS['grid_pick'] and tag == ''


def test_default_output_paths_unchanged():
    paths = baseline.output_paths()
    assert paths['model'] == Path(settings.BASELINE_MODEL)
    assert paths['val_probs'] == Path(settings.VAL_RESULTS) / 'baseline_probs.csv'
    assert paths['fa_pred'] == Path(settings.FIELD_RESULTS) / 'a_baseline.csv'


def test_chosen_confidence_follows_the_routed_queue():
    # Issue C2: after a fraud override the confidence is P(FRAUD), not the top queue's probability
    probs = pd.DataFrame([{**{q: 0.0 for q in settings.QUEUES}, 'CARDS': 0.7, 'FRAUD': 0.3},
                          {**{q: 0.0 for q in settings.QUEUES}, 'CARDS': 0.4, 'TOPUPS': 0.35, 'FRAUD': 0.25}])
    queue = pd.Series(['FRAUD', 'HUMAN'])
    assert baseline.chosen_confidence(probs, queue).tolist() == [0.3, 0.4]
    routed = baseline.route(probs, 0.55, 'to_fraud', 0.3)
    assert routed.tolist() == ['FRAUD', 'HUMAN']
