# TF-IDF plus logistic regression on the 77 intents, folded into the bank's seven queues
# A message is auto-routed only when its top queue is confident enough; otherwise a person reads it.
# The model can be any setup the grid tried (src/grid.py): preprocessing, features, C, labels, class weight,
# min_df and calibration. The setup and operating point come from settings.py unless chosen on the command line.
# Run from the repository root:
#   python src/baseline.py                        the setup in settings.py, written to the usual files
#   python src/baseline.py --preset grid_pick     a named setup from settings.PRESETS, files named baseline_grid_pick.*
#   python src/baseline.py --key "s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none"
#                                                 any grid model, at its best operating point in the grid's models.csv
# Options: --threshold, --fraud-rule and --fraud-rule-p override the operating point;
#          --tag names the output files (baseline_<tag>.*); --out DIR writes every output to DIR instead.

import argparse
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import settings

QUEUES = settings.QUEUES
FRAUD_RULES = ['none', 'to_fraud', 'to_human']


# 1. The setup: model choices plus operating point

def settings_config():
    return {'prep': settings.PREP, 'feat': settings.FEATURES, 'C': settings.LOGREG_C, 'labels': settings.LABELS,
            'cw': settings.CLASS_WEIGHT, 'min_df': settings.MIN_DF, 'cal': settings.CALIBRATION,
            'threshold': settings.THRESHOLD, 'fraud_rule': settings.FRAUD_RULE,
            'fraud_rule_p': settings.FRAUD_RULE_P}


def config_from_key(key):
    # A grid key looks like  s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none
    parts = key.split('|')
    if len(parts) != 8:
        raise ValueError(f"Not a grid key: {key}")
    _, prep, feat, C, labels, cw, min_df, cal = parts
    return {'prep': prep, 'feat': feat, 'C': int(C.split('=')[1]), 'labels': labels,
            'cw': cw.split('=')[1], 'min_df': int(min_df.split('=')[1]), 'cal': cal.split('=')[1]}


def grid_point(key):
    # The grid's cheapest passing operating point for this model, or None if no point passed
    models = pd.read_csv(settings.GRID_MODELS, keep_default_na=False, na_values=[''])
    row = models[models['key'] == key]
    if len(row) == 0:
        raise ValueError(f"Not in {settings.GRID_MODELS}: {key}")
    row = row.iloc[0]
    if pd.isna(row['best_threshold']):
        return None
    return {'threshold': float(row['best_threshold']), 'fraud_rule': row['best_rule'],
            'fraud_rule_p': float(row['best_rule_p'])}


def check_config(cfg):
    assert cfg['prep'] in ('none', 'lemma'), cfg['prep']
    assert cfg['feat'] in settings.FEATURE_SETS, cfg['feat']
    assert cfg['C'] > 0, cfg['C']
    assert cfg['labels'] in ('intent', 'intent_oos'), cfg['labels']
    assert cfg['cw'] in ('none', 'balanced'), cfg['cw']
    assert int(cfg['min_df']) >= 1, cfg['min_df']
    assert cfg['cal'] in ('none', 'sigmoid'), cfg['cal']
    assert 0 <= cfg['threshold'] <= 1, cfg['threshold']
    assert cfg['fraud_rule'] in FRAUD_RULES, cfg['fraud_rule']
    assert 0 <= cfg['fraud_rule_p'] <= 1, cfg['fraud_rule_p']


# 2. Data: the split, field sample A, and the out-of-scope training messages (used only by 'intent_oos')

def load_sets():
    oos_train = pd.read_csv(settings.OOS_TRAIN)
    oos_train['id'] = ['oos_train_' + str(i).zfill(3) for i in range(len(oos_train))]   # the grid's ids
    oos_train['category'] = 'OUT_OF_SCOPE'
    return {'train': pd.read_csv(settings.TRAIN), 'val': pd.read_csv(settings.VAL),
            'field_a': pd.read_csv(settings.FIELD_A), 'oos_train': oos_train}


def add_lemmas(sets):
    # Lemmas come from the grid's cache, so both scripts see the same text; anything missing is lemmatized here
    cache_path = Path(settings.LEMMA_CACHE)
    if cache_path.exists():
        cache = pd.read_csv(cache_path, keep_default_na=False)
    else:
        cache = pd.DataFrame(columns=['set', 'id', 'lemma'])
    for name, df in sets.items():
        lemma_map = cache[cache['set'] == name].set_index('id')['lemma']
        df['text_lemma'] = df['id'].map(lemma_map)
        missing = df['text_lemma'].isna()
        if missing.any():
            from grid import lemmatize_texts
            df.loc[missing, 'text_lemma'] = lemmatize_texts(df.loc[missing, 'text'])
    return sets


def training_rows(cfg, sets):
    train = sets['train']
    if cfg['labels'] == 'intent_oos':
        train = pd.concat([train, sets['oos_train']], ignore_index=True)
    return train


# 3. Features and model

def build_vectorizers(cfg):
    word_range, char_range = settings.FEATURE_SETS[cfg['feat']]
    word_col = 'text' if cfg['prep'] == 'none' else 'text_lemma'
    vectorizers = []
    if word_range:
        vectorizers.append((word_col, TfidfVectorizer(ngram_range=word_range, sublinear_tf=True,
                                                      min_df=int(cfg['min_df']))))
    if char_range:
        vectorizers.append(('text', TfidfVectorizer(analyzer='char_wb', ngram_range=char_range, sublinear_tf=True,
                                                    min_df=int(cfg['min_df']))))
    return vectorizers


def features(vectorizers, df, fit=False):
    if fit:
        mats = [v.fit_transform(df[col]) for col, v in vectorizers]
    else:
        mats = [v.transform(df[col]) for col, v in vectorizers]
    return hstack(mats).tocsr()


def fit_model(cfg, train):
    vectorizers = build_vectorizers(cfg)
    X_train = features(vectorizers, train, fit=True)
    class_weight = None if cfg['cw'] == 'none' else 'balanced'
    model = LogisticRegression(C=cfg['C'], max_iter=3000, random_state=settings.RANDOM_SEED, class_weight=class_weight)
    if cfg['cal'] == 'sigmoid':
        model = CalibratedClassifierCV(model, method='sigmoid', cv=3)
    model.fit(X_train, train['category'])
    return vectorizers, model


# 4. Intent probabilities, then queue probabilities: a queue's probability is the sum over its intents.
#    With an out-of-scope class, its probability is kept as OOS.

def get_queue_probs(vectorizers, model, df, intent_to_queue):
    intent_probs = pd.DataFrame(model.predict_proba(features(vectorizers, df)), columns=model.classes_)
    queue_probs = pd.DataFrame({'id': df['id'].values})
    for queue in QUEUES:
        queue_intents = [i for i in intent_to_queue[intent_to_queue == queue].index if i in intent_probs.columns]
        queue_probs[queue] = intent_probs[queue_intents].sum(axis=1).values
    if 'OUT_OF_SCOPE' in intent_probs.columns:
        queue_probs['OOS'] = intent_probs['OUT_OF_SCOPE'].values
    return queue_probs


# 5. The operating point
#    to_fraud: a message whose FRAUD probability reaches fraud_rule_p goes to FRAUD
#    to_human: a message whose FRAUD probability reaches fraud_rule_p, but whose top queue is not FRAUD, goes to a person
#    otherwise any message whose top queue probability is below threshold goes to a person
#    with an out-of-scope class: a message goes to a person whenever OOS beats every queue

def route(probs, threshold, fraud_rule, fraud_rule_p):
    top_queue = probs[QUEUES].astype(float).idxmax(axis=1)
    confidence = probs[QUEUES].max(axis=1)
    pred = np.where(confidence >= threshold, top_queue, 'HUMAN')
    if fraud_rule == 'to_fraud':
        pred = np.where(probs['FRAUD'] >= fraud_rule_p, 'FRAUD', pred)
    if fraud_rule == 'to_human':
        pred = np.where((probs['FRAUD'] >= fraud_rule_p) & (top_queue != 'FRAUD'), 'HUMAN', pred)
    if 'OOS' in probs.columns:
        pred = np.where(probs['OOS'] > confidence, 'HUMAN', pred)
    return pd.Series(pred, index=probs.index)


def chosen_confidence(probs, queue):
    # The probability of the queue actually chosen, so FRAUD after a fraud override shows P(FRAUD);
    # for HUMAN, the top queue's probability, which fell short of the threshold or lost to the fraud rule
    top = probs[QUEUES].max(axis=1)
    chosen = pd.Series([probs.at[i, q] if q in QUEUES else np.nan for i, q in zip(probs.index, queue)],
                       index=probs.index, dtype=float)
    return chosen.fillna(top)


# 6. Output files

def output_paths(tag='', out_dir=None):
    name = 'baseline' if not tag else f"baseline_{tag}"
    val_dir = Path(out_dir or settings.VAL_RESULTS)
    field_dir = Path(out_dir or settings.FIELD_RESULTS)
    model_path = Path(out_dir) / f"{name}.pkl" if out_dir else Path(settings.BASELINE_MODEL).with_name(f"{name}.pkl")
    return {'model': model_path,
            'val_probs': val_dir / f"{name}_probs.csv", 'val_pred': val_dir / f"{name}.csv",
            'val_json': val_dir / f"{name}.json",
            'fa_probs': field_dir / f"a_{name}_probs.csv", 'fa_pred': field_dir / f"a_{name}.csv",
            'fa_json': field_dir / f"a_{name}.json"}


def score(gold, pred, out):
    # The client's script, unchanged, produces the numbers
    subprocess.run([sys.executable, "client/accept.py", "score", "--gold", gold, "--pred", Path(pred).as_posix(),
                    "--out", Path(out).as_posix()], check=True)


# 7. The whole run

def run(cfg, tag='', out_dir=None):
    check_config(cfg)
    paths = output_paths(tag, out_dir)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    print('Setup:', cfg)

    sets = load_sets()
    if cfg['prep'] == 'lemma':
        sets = add_lemmas(sets)
    train = training_rows(cfg, sets)
    val, field_a = sets['val'], sets['field_a']
    intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']

    print('Train messages:', train.shape[0], '| classes:', train['category'].nunique())
    print('Validation messages:', val.shape[0])
    print(val['queue'].value_counts())

    vectorizers, model = fit_model(cfg, train)
    with open(paths['model'], 'wb') as f:
        pickle.dump({'config': cfg, 'vectorizers': vectorizers, 'model': model}, f)
    print('Saved', paths['model'])

    # Saved so the sweep can try operating points without retraining
    val_probs = get_queue_probs(vectorizers, model, val, intent_to_queue)
    field_a_probs = get_queue_probs(vectorizers, model, field_a, intent_to_queue)
    print(val_probs[['id'] + QUEUES].head().round(3))
    val_probs.to_csv(paths['val_probs'], index=False)
    field_a_probs.to_csv(paths['fa_probs'], index=False)

    point = (cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
    for probs in (val_probs, field_a_probs):
        probs['queue'] = route(probs, *point)
        probs['confidence'] = chosen_confidence(probs, probs['queue'])

    print('Validation routing:')
    print(val_probs['queue'].value_counts())

    val_probs[['id', 'queue', 'confidence']].round(4).to_csv(paths['val_pred'], index=False)
    field_a_probs[['id', 'queue', 'confidence']].round(4).to_csv(paths['fa_pred'], index=False)
    score(settings.VAL, paths['val_pred'], paths['val_json'])
    score(settings.FIELD_A, paths['fa_pred'], paths['fa_json'])

    # Intent accuracy on the Banking77 part of validation (the vendor's 93% claim is on intents)
    b77 = val[val['queue'] != 'OUT_OF_SCOPE'].copy()
    b77['pred_intent'] = model.predict(features(vectorizers, b77))
    b77['is_correct'] = np.where(b77['pred_intent'] == b77['category'], 1, 0)
    intent_acc = round(b77['is_correct'].mean()*100, 1)
    print('Intent accuracy on validation (%):', intent_acc)
    return paths, intent_acc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument('--preset', choices=sorted(settings.PRESETS), help='a named setup from settings.PRESETS')
    choose.add_argument('--key', help="a grid model key from the grid's models.csv")
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--fraud-rule', choices=FRAUD_RULES)
    parser.add_argument('--fraud-rule-p', type=float)
    parser.add_argument('--tag', help='output files are named baseline_<tag>.*')
    parser.add_argument('--out', help='write every output file to this folder')
    return parser.parse_args(argv)


def resolve(args):
    cfg = settings_config()
    tag = ''
    if args.preset:
        cfg = dict(settings.PRESETS[args.preset])
        tag = args.preset
    if args.key:
        point = grid_point(args.key)
        if point is None:
            print('No operating point of this model passed in the grid; using the one in settings.py')
            point = {k: cfg[k] for k in ('threshold', 'fraud_rule', 'fraud_rule_p')}
        cfg = {**config_from_key(args.key), **point}
        tag = 'grid_' + re.sub(r'[^A-Za-z0-9]+', '_', args.key).strip('_')
    if args.threshold is not None:
        cfg['threshold'] = args.threshold
    if args.fraud_rule is not None:
        cfg['fraud_rule'] = args.fraud_rule
    if args.fraud_rule_p is not None:
        cfg['fraud_rule_p'] = args.fraud_rule_p
    if args.tag is not None:
        tag = args.tag
    return cfg, tag


if __name__ == '__main__':
    args = parse_args()
    cfg, tag = resolve(args)
    run(cfg, tag, args.out)
