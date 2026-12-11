# Staged grid over the TF-IDF plus logistic regression choices (plan: context/baseline/baseline_grid.md)
# Stage 1: preprocessing x features x C; stage 2: the best 3 x out-of-scope class x class weight x min_df;
# stage 3: the best 1 with sigmoid calibration. Every model is scored at 126 operating points on validation
# with the client's own metrics(), and checked on field sample A at its best point. Intent accuracy on
# training and on the Banking77 part of validation is recorded too (reported only, never used to rank).
# Every finished model is written to results/val/grid/ at once; rerunning the same command resumes.
# Run from the repository root:  python src/grid.py --jobs 3

import os

# One maths thread per job, so parallel jobs do not compete for cores (set before numpy is imported)
for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[var] = '1'

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import settings

sys.path.insert(0, "client")
from accept import load_gold, metrics   # the client's scorer, imported unchanged

GRID_DIR = Path("results/val/grid")
MODELS_CSV = GRID_DIR / "models.csv"
POINTS_CSV = GRID_DIR / "points.csv"

QUEUES = settings.QUEUES
THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)
FRAUD_RULES = [('none', 0.0),
               ('to_fraud', 0.2), ('to_fraud', 0.3), ('to_fraud', 0.4),
               ('to_human', 0.1), ('to_human', 0.2), ('to_human', 0.3)]

# Feature sets: (word n-gram range or None, character n-gram range or None), simplest first
FEATURES = {
    'word11': ((1, 1), None),
    'word12': ((1, 2), None),
    'char25': (None, (2, 5)),
    'word11+char25': ((1, 1), (2, 5)),
    'word12+char25': ((1, 2), (2, 5)),
    'word12+char35': ((1, 2), (3, 5)),
}
FEATURE_ORDER = list(FEATURES.keys())

STAGE1_PREP = ['none', 'lemma']
STAGE1_C = [3, 5, 10, 20, 40, 80]

FIELD_A_MAX_FRAUD_MISSED = 3     # DEC-014: a relative check, the best any of the 94 run-1 models reached (run 1 used 5);
                                 # not the bank's limit, which is 1 of 90 at its frozen-test rate and no model meets
TIE_BAND = 200                   # Rs per 1,000: setups this close to the cheapest count as tied


# 1. Text preprocessing: WordNet lemmatization with part-of-speech tags, cached on disk

def lemmatize_texts(texts):
    import nltk
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    tag_to_pos = {'J': 'a', 'V': 'v', 'N': 'n', 'R': 'r'}
    out = []
    for text in texts:
        tokens = re.findall(r"[a-z0-9']+", str(text).lower())
        lemmas = []
        for token, tag in nltk.pos_tag(tokens):
            lemmas.append(lemmatizer.lemmatize(token, tag_to_pos.get(tag[0], 'n')))
        out.append(' '.join(lemmas))
    return out


def load_data():
    train = pd.read_csv(settings.TRAIN)
    val = pd.read_csv(settings.VAL)
    field_a = pd.read_csv(settings.FIELD_A)
    oos_train = pd.read_csv("data/oos_train.csv")
    oos_train['id'] = ['oos_train_' + str(i).zfill(3) for i in range(len(oos_train))]
    oos_train['category'] = 'OUT_OF_SCOPE'

    sets = {'train': train, 'val': val, 'field_a': field_a, 'oos_train': oos_train}

    cache = GRID_DIR / "cache_lemma.csv"
    if cache.exists():
        lemma = pd.read_csv(cache, keep_default_na=False)
        print('Lemmatized texts read from', cache, flush=True)
    else:
        print('Lemmatizing every message (once, then cached)...', flush=True)
        parts = []
        for name, df in sets.items():
            parts.append(pd.DataFrame({'set': name, 'id': df['id'].values, 'lemma': lemmatize_texts(df['text'])}))
        lemma = pd.concat(parts, ignore_index=True)
        lemma.to_csv(cache, index=False)
        print('Saved', cache, flush=True)

    for name, df in sets.items():
        lemma_map = lemma[lemma['set'] == name].set_index('id')['lemma']
        df['text_lemma'] = df['id'].map(lemma_map).fillna('')
    return sets


# 2. Train one model and return queue probabilities for validation and field sample A

def fit_one(cfg, sets):
    start = time.time()
    word_col = 'text' if cfg['prep'] == 'none' else 'text_lemma'

    train = sets['train'][['id', 'text', 'text_lemma', 'category']].copy()
    if cfg['labels'] == 'intent_oos':
        train = pd.concat([train, sets['oos_train'][['id', 'text', 'text_lemma', 'category']]], ignore_index=True)

    word_range, char_range = FEATURES[cfg['feat']]
    vectorizers = []
    if word_range:
        vectorizers.append((word_col, TfidfVectorizer(ngram_range=word_range, sublinear_tf=True, min_df=cfg['min_df'])))
    if char_range:
        vectorizers.append(('text', TfidfVectorizer(analyzer='char_wb', ngram_range=char_range,
                                                    sublinear_tf=True, min_df=cfg['min_df'])))

    X_train = hstack([v.fit_transform(train[col]) for col, v in vectorizers]).tocsr()
    class_weight = None if cfg['cw'] == 'none' else 'balanced'
    model = LogisticRegression(C=cfg['C'], max_iter=3000, random_state=settings.RANDOM_SEED, class_weight=class_weight)
    if cfg['cal'] == 'sigmoid':
        model = CalibratedClassifierCV(model, method='sigmoid', cv=3)
    model.fit(X_train, train['category'])

    intent_map = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']
    out = {}
    for name in ['val', 'field_a']:
        df = sets[name]
        X = hstack([v.transform(df[col]) for col, v in vectorizers]).tocsr()
        intent_probs = pd.DataFrame(model.predict_proba(X), columns=model.classes_)
        probs = pd.DataFrame({'id': df['id'].values})
        for queue in QUEUES:
            queue_intents = [c for c in model.classes_ if intent_map.get(c) == queue]
            probs[queue] = intent_probs[queue_intents].sum(axis=1).values
        if 'OUT_OF_SCOPE' in intent_probs.columns:
            probs['OOS'] = intent_probs['OUT_OF_SCOPE'].values
        else:
            probs['OOS'] = 0.0
        out[name] = probs
    # Intent accuracy on the rows the model was fitted on, and on the Banking77 part of validation;
    # the gap between the two shows how far each setup fits its training data
    out['train_intent_acc'] = round((model.predict(X_train) == train['category'].values).mean() * 100, 2)
    b77 = sets['val'][sets['val']['queue'] != 'OUT_OF_SCOPE']
    X_b77 = hstack([v.transform(b77[col]) for col, v in vectorizers]).tocsr()
    out['val_intent_acc'] = round((model.predict(X_b77) == b77['category'].values).mean() * 100, 2)
    out['seconds'] = round(time.time() - start, 1)
    out['n_features'] = X_train.shape[1]
    return cfg, out


# 3. The decision layer: route at one operating point, the same logic as src/sweep.py

def route(probs, threshold, rule, rule_p):
    top_queue = probs[QUEUES].idxmax(axis=1)
    confidence = probs[QUEUES].max(axis=1)
    pred = np.where(confidence >= threshold, top_queue, 'HUMAN')
    if rule == 'to_fraud':
        pred = np.where(probs['FRAUD'] >= rule_p, 'FRAUD', pred)
    if rule == 'to_human':
        cond = (probs['FRAUD'] >= rule_p) & (top_queue != 'FRAUD')
        pred = np.where(cond, 'HUMAN', pred)
    # With an out-of-scope class: hand over whenever OUT_OF_SCOPE beats every queue
    pred = np.where(probs['OOS'] > confidence, 'HUMAN', pred)
    return dict(zip(probs['id'], pred))


def passes(m):
    return (m['fraud_missed'] / m['fraud'] <= 4 / 240 + 1e-12
            and m['oos_auto'] / m['oos'] <= 30 / 300 + 1e-12
            and m['mis'] / max(m['auto'], 1) <= 0.03 + 1e-12
            and m['auto'] / m['n'] >= 0.70 - 1e-12
            and m['cost'] < 12000)


def score_model(key, out, gold_val, gold_a):
    points = []
    best = None
    for rule, rule_p in FRAUD_RULES:
        for threshold in THRESHOLDS:
            m = metrics(gold_val, route(out['val'], threshold, rule, rule_p))
            ok = passes(m)
            points.append({'key': key, 'threshold': threshold, 'fraud_rule': rule, 'fraud_rule_p': rule_p,
                           'auto': m['auto'], 'mis': m['mis'], 'fraud_missed': m['fraud_missed'],
                           'oos_auto': m['oos_auto'], 'cost': round(m['cost'], 2), 'is_pass': int(ok)})
            if ok and (best is None or m['cost'] < best[3]['cost']):
                best = (threshold, rule, rule_p, m)

    row = {'n_pass': sum(p['is_pass'] for p in points),
           'min_cost_any': min(p['cost'] for p in points)}
    if best is None:
        row.update({'best_threshold': np.nan, 'best_rule': '', 'best_rule_p': np.nan,
                    'val_auto_pct': np.nan, 'val_mis_pct': np.nan, 'val_fraud_missed': np.nan,
                    'val_oos_auto': np.nan, 'val_cost': np.nan,
                    'fa_auto_pct': np.nan, 'fa_mis_pct': np.nan, 'fa_fraud_missed': np.nan, 'fa_cost': np.nan})
        return row, points

    threshold, rule, rule_p, m = best
    fa = metrics(gold_a, route(out['field_a'], threshold, rule, rule_p))
    row.update({'best_threshold': threshold, 'best_rule': rule, 'best_rule_p': rule_p,
                'val_auto_pct': round(m['auto'] / m['n'] * 100, 2),
                'val_mis_pct': round(m['mis'] / m['auto'] * 100, 2),
                'val_fraud_missed': m['fraud_missed'], 'val_oos_auto': m['oos_auto'],
                'val_cost': round(m['cost'], 2),
                'fa_auto_pct': round(fa['auto'] / fa['n'] * 100, 2),
                'fa_mis_pct': round(fa['mis'] / max(fa['auto'], 1) * 100, 2),
                'fa_fraud_missed': fa['fraud_missed'], 'fa_cost': round(fa['cost'], 2)})
    return row, points


# 4. Checkpoints: one row per finished model, appended and flushed at once

def make_key(cfg):
    return (f"{cfg['stage']}|{cfg['prep']}|{cfg['feat']}|C={cfg['C']}|{cfg['labels']}"
            f"|cw={cfg['cw']}|min_df={cfg['min_df']}|cal={cfg['cal']}")


def read_done():
    if MODELS_CSV.exists():
        return pd.read_csv(MODELS_CSV, keep_default_na=False, na_values=[''])
    return pd.DataFrame()


def append_csv(path, rows):
    df = pd.DataFrame(rows)
    if path.exists():
        # Keep the file's own column order, so an appended row never shifts under the header
        header = list(pd.read_csv(path, nrows=0).columns)
        df = df.reindex(columns=header)
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def backfill_accuracy(sets, jobs):
    # Refit models trained before the accuracy columns existed and add their accuracies to models.csv.
    # Fits are deterministic (fixed seed), so each refit is the same model as the original.
    models = read_done()
    if 'train_intent_acc' not in models.columns:
        models['train_intent_acc'] = np.nan
        models['val_intent_acc'] = np.nan
    todo = models[models['train_intent_acc'].isna()]
    print(f"Accuracy backfill: {len(todo)} models to refit", flush=True)
    if len(todo) == 0:
        return
    cfgs = []
    for i in range(len(todo)):
        r = todo.iloc[i]
        cfgs.append(base_cfg(r['stage'], r['prep'], r['feat'], int(r['C']), r['labels'],
                             r['cw'], int(r['min_df']), r['cal']))
    results = Parallel(n_jobs=jobs, return_as='generator_unordered')(delayed(fit_one)(cfg, sets) for cfg in cfgs)
    finished = 0
    for cfg, out in results:
        is_row = models['key'] == make_key(cfg)
        models.loc[is_row, 'train_intent_acc'] = out['train_intent_acc']
        models.loc[is_row, 'val_intent_acc'] = out['val_intent_acc']
        models.to_csv(MODELS_CSV, index=False)   # checkpoint after every refit, so a stop loses nothing
        finished += 1
        print(f"  [{finished}/{len(cfgs)}] {make_key(cfg)}  train {out['train_intent_acc']}%  "
              f"val {out['val_intent_acc']}%", flush=True)


def run_stage(configs, sets, gold_val, gold_a, jobs):
    done = read_done()
    done_keys = set(done['key']) if len(done) else set()
    todo = [c for c in configs if make_key(c) not in done_keys]
    print(f"  {len(configs) - len(todo)} already done, {len(todo)} to train", flush=True)
    if not todo:
        return

    results = Parallel(n_jobs=jobs, return_as='generator_unordered')(delayed(fit_one)(cfg, sets) for cfg in todo)
    finished = 0
    for cfg, out in results:
        key = make_key(cfg)
        row, points = score_model(key, out, gold_val, gold_a)
        model_row = {'key': key}
        model_row.update(cfg)
        model_row.update({'seconds': out['seconds'], 'n_features': out['n_features']})
        model_row.update(row)
        model_row.update({'train_intent_acc': out['train_intent_acc'], 'val_intent_acc': out['val_intent_acc']})
        append_csv(MODELS_CSV, [model_row])
        append_csv(POINTS_CSV, points)
        finished += 1
        print(f"  [{finished}/{len(todo)}] {key}  {out['seconds']}s  train acc {out['train_intent_acc']}%  "
              f"val Rs {row['val_cost']}  field A fraud missed {row['fa_fraud_missed']}", flush=True)


# 5. Choosing: pass on validation, reject on field A, rank by cost, break ties by simplicity

def qualifying(models):
    q = models[models['val_cost'].notna()].copy()
    q = q[q['fa_fraud_missed'] <= FIELD_A_MAX_FRAUD_MISSED].copy()
    return q


def simplicity(row):
    return (row['prep'] == 'lemma', FEATURE_ORDER.index(row['feat']), row['C'],
            row['labels'] == 'intent_oos', row['cw'] == 'balanced', row['cal'] == 'sigmoid')


def pick_best(models):
    q = qualifying(models)
    if len(q) == 0:
        return None
    cheapest = q['val_cost'].min()
    tied = q[q['val_cost'] <= cheapest + TIE_BAND].copy()
    tied['simplicity'] = tied.apply(simplicity, axis=1)
    tied = tied.sort_values(['simplicity', 'val_cost'])
    return tied.iloc[0]


def base_cfg(stage, prep, feat, C, labels='intent', cw='none', min_df=1, cal='none'):
    return {'stage': stage, 'prep': prep, 'feat': feat, 'C': C, 'labels': labels,
            'cw': cw, 'min_df': min_df, 'cal': cal}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()

    GRID_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    sets = load_data()
    gold_val = load_gold(settings.VAL)
    gold_a = load_gold(settings.FIELD_A)

    # Models trained before the accuracy columns existed get them first (a no-op once done)
    if MODELS_CSV.exists():
        backfill_accuracy(sets, args.jobs)

    # Stage 1: preprocessing x features x C
    stage1 = []
    for prep in STAGE1_PREP:
        for feat in FEATURE_ORDER:
            # Character features read the raw text, so 'lemma' with character features only repeats the 'none' run (issue C5)
            if prep == 'lemma' and FEATURES[feat][0] is None:
                continue
            for C in STAGE1_C:
                stage1.append(base_cfg('s1', prep, feat, C))
    print(f"Stage 1: {len(stage1)} models", flush=True)
    run_stage(stage1, sets, gold_val, gold_a, args.jobs)

    # Stage 2: the best 3 distinct (preprocessing, features) from stage 1
    models = read_done()
    s1 = qualifying(models[models['stage'] == 's1']).sort_values('val_cost')
    s1 = s1.drop_duplicates(subset=['prep', 'feat'])
    top3 = s1.head(3)
    print('Stage 2 starts from:', flush=True)
    print(top3[['key', 'val_cost', 'fa_fraud_missed']].to_string(index=False), flush=True)

    stage2 = []
    for i in range(len(top3)):
        r = top3.iloc[i]
        for labels in ['intent', 'intent_oos']:
            for cw in ['none', 'balanced']:
                for min_df in [1, 2]:
                    if labels == 'intent' and cw == 'none' and min_df == 1:
                        continue   # the stage 1 run itself, reused
                    stage2.append(base_cfg('s2', r['prep'], r['feat'], int(r['C']), labels, cw, min_df))
    print(f"Stage 2: {len(stage2)} models", flush=True)
    run_stage(stage2, sets, gold_val, gold_a, args.jobs)

    # Stage 3: the best setup so far, with sigmoid calibration
    models = read_done()
    best = pick_best(models[models['stage'].isin(['s1', 's2'])])
    if best is None:
        print('No setup qualifies; stage 3 skipped', flush=True)
    else:
        print('Stage 3 starts from:', best['key'], flush=True)
        stage3 = [base_cfg('s3', best['prep'], best['feat'], int(best['C']), best['labels'],
                           best['cw'], int(best['min_df']), 'sigmoid')]
        run_stage(stage3, sets, gold_val, gold_a, args.jobs)

    # Summary
    models = read_done()
    q = qualifying(models).sort_values('val_cost')
    cols = ['key', 'best_threshold', 'best_rule', 'best_rule_p', 'val_auto_pct', 'val_mis_pct',
            'val_fraud_missed', 'val_oos_auto', 'val_cost', 'fa_auto_pct', 'fa_fraud_missed', 'fa_cost',
            'train_intent_acc', 'val_intent_acc']
    print('\nModels trained:', len(models), '| pass on validation:', models['val_cost'].notna().sum(),
          '| also pass the field A check:', len(q), flush=True)
    print('Top 10:', flush=True)
    print(q[cols].head(10).to_string(index=False), flush=True)
    winner = pick_best(models)
    if winner is not None:
        print('\nPick (cheapest, ties within Rs', TIE_BAND, 'broken by simplicity):', winner['key'], flush=True)
    print(f"Total time this run: {round((time.time() - started) / 60, 1)} min", flush=True)
