# `src/baseline.py`: concise code walkthrough

This guide explains every function in `src/baseline.py`. Each section gives the job, inputs/outputs, a small example, and the exact function code from the current file. Example probabilities are illustrative, not recorded model predictions.

## Overall flow

`parse_args()` reads command-line options → `resolve()` chooses settings → `run()` trains and scores. In `run()`, the work is: load sets → optionally add lemmas/OOS training rows → fit TF-IDF and logistic regression → convert intent probabilities to queue probabilities → route → save predictions and score validation and Field A.

The current DEC-014 setup is character n-grams 2–5 (`char25`), logistic regression `C=5`, 77 intent labels, no class weighting/calibration, confidence threshold `0.50`, and fraud handoff `to_human` at `0.10` (`src/settings.py`). Run it with `python src/baseline.py --preset grid_pick` from the repository root. The frozen test is scored separately by `src/final.py`.

## Functions
### `settings_config()`

Collects the defaults from `settings.py` into one run configuration.

Input: none. Output: configuration dictionary. Selected setup: `feat=char25`, `C=5`, threshold `0.50`, `to_human` at `0.10`.

```python
def settings_config():
    return {'prep': settings.PREP, 'feat': settings.FEATURES, 'C': settings.LOGREG_C, 'labels': settings.LABELS,
            'cw': settings.CLASS_WEIGHT, 'min_df': settings.MIN_DF, 'cal': settings.CALIBRATION,
            'threshold': settings.THRESHOLD, 'fraud_rule': settings.FRAUD_RULE,
            'fraud_rule_p': settings.FRAUD_RULE_P}
```

### `config_from_key()`

Parses the model settings encoded in a grid key; the `s1`/`s2` stage marker is discarded.

Input: `s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none`. Output: `{"prep":"none", "feat":"char25", "C":5, "labels":"intent", "cw":"none", "min_df":1, "cal":"none"}`. The operating point is looked up separately.

```python
def config_from_key(key):
    # A grid key looks like  s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none
    parts = key.split('|')
    if len(parts) != 8:
        raise ValueError(f"Not a grid key: {key}")
    _, prep, feat, C, labels, cw, min_df, cal = parts
    return {'prep': prep, 'feat': feat, 'C': int(C.split('=')[1]), 'labels': labels,
            'cw': cw.split('=')[1], 'min_df': int(min_df.split('=')[1]), 'cal': cal.split('=')[1]}
```

### `grid_point()`

Reads the matching row in the grid results and returns its cheapest passing operating point.

Input: the grid key above. Output: `{"threshold":0.5, "fraud_rule":"to_human", "fraud_rule_p":0.1}`; returns `None` if the row has no passing point, and raises `ValueError` if the key is absent.

```python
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
```

### `check_config()`

Rejects unsupported options and values before training.

Input: a complete configuration. Output: `None` if all assertions pass; otherwise raises `AssertionError` identifying the invalid value.

```python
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
```

### `load_sets()`

Loads the four CSV datasets used by this script and adds IDs/category to OOS training rows.

Input: none. Output: `train`, `val`, `field_a`, and `oos_train` DataFrames. Current sizes: 8,003; 2,100; 360; and 100 rows.

```python
def load_sets():
    oos_train = pd.read_csv(settings.OOS_TRAIN)
    oos_train['id'] = ['oos_train_' + str(i).zfill(3) for i in range(len(oos_train))]   # the grid's ids
    oos_train['category'] = 'OUT_OF_SCOPE'
    return {'train': pd.read_csv(settings.TRAIN), 'val': pd.read_csv(settings.VAL),
            'field_a': pd.read_csv(settings.FIELD_A), 'oos_train': oos_train}
```

### `add_lemmas()`

Adds `text_lemma`, using the shared grid cache and lemmatizing cache misses.

Input: dataset dictionary from `load_sets()`. Output: that dictionary with a lemma column added to each DataFrame. Only called for `prep=lemma`; character features still use raw text.

```python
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
```

### `training_rows()`

Selects training rows, optionally adding OOS examples as a class.

Input: configuration and dataset dictionary. Output: 8,003 rows for `labels=intent`; 8,103 rows for `labels=intent_oos`.

```python
def training_rows(cfg, sets):
    train = sets['train']
    if cfg['labels'] == 'intent_oos':
        train = pd.concat([train, sets['oos_train']], ignore_index=True)
    return train
```

### `build_vectorizers()`

Creates the requested word and/or character TF-IDF vectorizers.

Input: feature name, preprocessing choice, and `min_df`. Output example for DEC-014: one `char_wb` vectorizer on `text`, n-grams `(2, 5)`, `min_df=1`.

```python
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
```

### `features()`

Fits vectorizers and transforms text, or only transforms with already fitted vocabularies; joins matrices as CSR.

Input: vectorizers, DataFrame, and `fit` flag. Output: sparse matrix with one row per message. Validation uses `fit=False`, so it cannot learn new vocabulary.

```python
def features(vectorizers, df, fit=False):
    if fit:
        mats = [v.fit_transform(df[col]) for col, v in vectorizers]
    else:
        mats = [v.transform(df[col]) for col, v in vectorizers]
    return hstack(mats).tocsr()
```

### `fit_model()`

Fits the vectorizers and logistic regression; optionally wraps it in sigmoid calibration.

Input: model configuration and training DataFrame. Output: `(vectorizers, model)`; the model predicts intent probabilities. DEC-014 uses no calibration and 77 classes.

```python
def fit_model(cfg, train):
    vectorizers = build_vectorizers(cfg)
    X_train = features(vectorizers, train, fit=True)
    class_weight = None if cfg['cw'] == 'none' else 'balanced'
    model = LogisticRegression(C=cfg['C'], max_iter=3000, random_state=settings.RANDOM_SEED, class_weight=class_weight)
    if cfg['cal'] == 'sigmoid':
        model = CalibratedClassifierCV(model, method='sigmoid', cv=3)
    model.fit(X_train, train['category'])
    return vectorizers, model
```

### `get_queue_probs()`

Sums intent probabilities into the bank’s seven queue probabilities; preserves OOS probability separately when present.

Input: fitted vectorizers/model, messages, intent-to-queue Series. Output: one row per message with `id` plus queue columns. Example: `cash_withdrawal=.35` and `cash_deposit=.25` both map to CASH, contributing `.60` to CASH.

```python
def get_queue_probs(vectorizers, model, df, intent_to_queue):
    intent_probs = pd.DataFrame(model.predict_proba(features(vectorizers, df)), columns=model.classes_)
    queue_probs = pd.DataFrame({'id': df['id'].values})
    for queue in QUEUES:
        queue_intents = [i for i in intent_to_queue[intent_to_queue == queue].index if i in intent_probs.columns]
        queue_probs[queue] = intent_probs[queue_intents].sum(axis=1).values
    if 'OUT_OF_SCOPE' in intent_probs.columns:
        queue_probs['OOS'] = intent_probs['OUT_OF_SCOPE'].values
    return queue_probs
```

### `route()`

Applies the confidence cutoff, fraud override, and optional OOS handoff in that order.

Input: queue-probability DataFrame and operating point. At DEC-014: CARDS `.62`, FRAUD `.12` → `HUMAN`; CARDS `.62`, FRAUD `.04` → `CARDS`. Output: Series of queue names or `HUMAN`.

```python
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
```

### `chosen_confidence()`

Reports the chosen queue’s probability; for `HUMAN`, reports the top bank-queue probability that led to handoff.

Input: queue probabilities and routes. Example: CARDS `.62` with route `HUMAN` → `.62`; route `FRAUD` with FRAUD `.58` → `.58`. Output: aligned float Series.

```python
def chosen_confidence(probs, queue):
    # The probability of the queue actually chosen, so FRAUD after a fraud override shows P(FRAUD);
    # for HUMAN, the top queue's probability, which fell short of the threshold or lost to the fraud rule
    top = probs[QUEUES].max(axis=1)
    chosen = pd.Series([probs.at[i, q] if q in QUEUES else np.nan for i, q in zip(probs.index, queue)],
                       index=probs.index, dtype=float)
    return chosen.fillna(top)
```

### `output_paths()`

Builds paths for the model, probability, prediction, and score outputs.

Input: optional tag and output directory. Default outputs include `models/baseline.pkl`, `results/val/baseline.csv` and `.json`, and `results/field/a_baseline.*`. A tag changes the basename.

```python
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
```

### `score()`

Runs the unchanged client scorer as a subprocess.

Input: gold CSV, prediction CSV, and destination JSON. Output: no useful Python return value; the scorer writes the JSON. `check=True` raises if scoring fails.

```python
def score(gold, pred, out):
    # The client's script, unchanged, produces the numbers
    subprocess.run([sys.executable, "client/accept.py", "score", "--gold", gold, "--pred", Path(pred).as_posix(),
                    "--out", Path(out).as_posix()], check=True)
```

### `run()`

Executes the full pipeline: validate, load, fit, save, predict, route, score validation/Field A, and calculate validation intent accuracy.

Input: complete config, optional tag/output folder. Output: `(paths, intent_accuracy_percent)`. Example `88.1` means 88.1% intent accuracy on Banking77 validation rows, not automation. Side effects: writes a pickle, CSVs, and scorer JSONs. Does not score the frozen test.

```python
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
```

### `parse_args()`

Defines and parses CLI options; `--preset` and `--key` are mutually exclusive.

Input: optional argv list. Example `['--preset','grid_pick','--tag','demo']`. Output: argparse Namespace with those choices and unset overrides as `None`.

```python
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
```

### `resolve()`

Combines defaults with preset/key choices, then applies explicit operating-point and tag overrides.

Input: Namespace from `parse_args()`. Output: `(config, tag)`. Example `--preset grid_pick` → DEC-014 settings and tag `grid_pick`. A grid key gets its point from `grid_point()`; a missing passing point falls back to settings.py.

```python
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
```

## Script entry point

This exact block runs only when the file is executed as a script; importing it does not start training.

```python
if __name__ == '__main__':
    args = parse_args()
    cfg, tag = resolve(args)
    run(cfg, tag, args.out)
```

## Default run outputs

| File | Contents |
|---|---|
| `models/baseline.pkl` | Configuration, fitted vectorizer(s), and classifier |
| `results/val/baseline_probs.csv` | Validation queue probabilities |
| `results/val/baseline.csv` / `.json` | Routed predictions / scorer metrics |
| `results/field/a_baseline_probs.csv` | Field A queue probabilities |
| `results/field/a_baseline.csv` / `.json` | Routed predictions / scorer metrics |

The script reads the configured defaults; it does not modify them. Use `--tag` or `--out` to write a separate run.


# `src/keyword_router.py`: code walkthrough

This script applies the bank's ordered regular-expression rules. It is a rule system, not a trained classifier. Rule order matters: the first match wins. If no rule matches, it hands the message to a person.

## Module setup: load and compile rules

This code runs at import/startup. It reads `client/keyword_rules.csv`, sorts by `order`, applies configured case-sensitivity, skips invalid/missing rows, and compiles each regex once. For example, “don't recognise” matches the first FRAUD rule before a later CARDS rule.

```python
rules = pd.read_csv(settings.KEYWORD_RULES)
rules = rules.sort_values('order')
print(rules)

flags = 0
if settings.KEYWORD_IGNORE_CASE:
    flags = re.IGNORECASE

# Compile each rule once; skip rules with a missing value or a broken regex
compiled_rules = []
for i in range(len(rules)):
    pattern = rules['pattern'].iloc[i]
    queue = rules['queue'].iloc[i]
    if pd.isna(pattern) or pd.isna(queue):
        print('Skipping rule', rules['order'].iloc[i], ': missing pattern or queue')
        continue
    try:
        compiled_rules.append((re.compile(str(pattern), flags), queue))
    except re.error as e:
        print('Skipping rule', rules['order'].iloc[i], ': bad regex -', e)
print('Rules in use:', len(compiled_rules), 'of', len(rules))
```

## Functions

### `route_message()`

Checks a message against the compiled bank rules in order; returns the first matching queue, or `HUMAN`.

Input: message text; missing, blank, and numeric inputs are handled. Example: `There's a payment on my card I don't recognise.` → `FRAUD` because rule 1 matches before the later CARDS rule. An unrelated weather question → `HUMAN`.

```python
def route_message(text):
    # Missing text goes to HUMAN; numbers and other values are read as text
    if pd.isna(text):
        return 'HUMAN'
    text = str(text)
    # Empty or blank text goes to HUMAN
    if text.strip() == '':
        return 'HUMAN'
    for pattern, queue in compiled_rules:
        if pattern.search(text):
            return queue
    return 'HUMAN'
```

### `main()`

Runs sample routes, predicts validation and Field A/B queues, saves scorer-format CSVs, calls the client scorer on all three sets, then prints validation automation and misroute rate.

Input: none; reads paths from `settings.py` and uses the module-level compiled rules. Output: creates `results/val/keyword.csv/.json`, `results/field/a_keyword.csv/.json`, and `results/field/b_keyword.csv/.json`; prints sample decisions and validation summary.

```python
def main():
    print(route_message("There's a payment on my card I don't recognise."))
    print(route_message("Will it rain in Goa this weekend?"))
    print(route_message(float('nan')))
    print(route_message('   '))
    print(route_message(12345))

    # 3. Route validation and field samples A and B
    val = pd.read_csv(settings.VAL)
    val['pred'] = val['text'].apply(route_message)

    field_a = pd.read_csv(settings.FIELD_A)
    field_a['pred'] = field_a['text'].apply(route_message)

    field_b = pd.read_csv(settings.FIELD_B)
    field_b['pred'] = field_b['text'].apply(route_message)

    # 4. Write the predictions in the scorer's format: id, queue
    val_pred = val[['id', 'pred']].rename(columns={'pred': 'queue'})
    val_pred.to_csv(f"{settings.VAL_RESULTS}/keyword.csv", index=False)

    field_a_pred = field_a[['id', 'pred']].rename(columns={'pred': 'queue'})
    field_a_pred.to_csv(f"{settings.FIELD_RESULTS}/a_keyword.csv", index=False)

    field_b_pred = field_b[['id', 'pred']].rename(columns={'pred': 'queue'})
    field_b_pred.to_csv(f"{settings.FIELD_RESULTS}/b_keyword.csv", index=False)

    # 5. Score all three with the client's script, unchanged
    subprocess.run([sys.executable, "client/accept.py", "score",
                    "--gold", settings.VAL,
                    "--pred", f"{settings.VAL_RESULTS}/keyword.csv",
                    "--out", f"{settings.VAL_RESULTS}/keyword.json"], check=True)

    subprocess.run([sys.executable, "client/accept.py", "score",
                    "--gold", settings.FIELD_A,
                    "--pred", f"{settings.FIELD_RESULTS}/a_keyword.csv",
                    "--out", f"{settings.FIELD_RESULTS}/a_keyword.json"], check=True)

    subprocess.run([sys.executable, "client/accept.py", "score",
                    "--gold", settings.FIELD_B,
                    "--pred", f"{settings.FIELD_RESULTS}/b_keyword.csv",
                    "--out", f"{settings.FIELD_RESULTS}/b_keyword.json"], check=True)

    # 6. The client's first claim: about one message in five lands in the wrong queue
    auto = val[val['pred'] != 'HUMAN'].copy()
    auto['is_misrouted'] = (auto['pred'] != auto['queue']).astype(int)
    print('Auto-routed:', len(auto), 'of', len(val))
    print('Misrouted among auto-routed (%):', round(auto['is_misrouted'].mean()*100, 1))
```

### Script entry point

Executing the file calls `main()`; importing it performs module setup but does not route datasets.

```python
if __name__ == '__main__':
    main()
```


# `src/grid.py`: code walkthrough

This script searches TF-IDF/logistic-regression configurations in stages. Each fitted model produces validation and Field A queue probabilities once; the decision layer evaluates them at 126 operating points. Validation metrics select a model's best point; Field A fraud misses filter candidates. Training and validation intent accuracy are recorded but not used for ranking.

Search dimensions: Stage 1 varies preprocessing, feature set, and `C`; Stage 2 refines the best three distinct Stage 1 setups with OOS-label, class-weight, and `min_df` variations; Stage 3 adds sigmoid calibration to the current winner. There are 18 confidence thresholds (`0.10`–`0.95`, step `0.05`) × seven fraud-rule settings = 126 points per model.

## Functions

### `lemmatize_texts()`

Lowercases/tokenizes text, POS-tags tokens, then applies WordNet lemmatization with the matching part of speech.

Input: iterable of strings. Example: `The customers were waiting` → a list such as `the customer be wait` (exact output depends on NLTK tagger resources). Output: one lemmatized string per input.

```python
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
```

### `load_data()`

Loads train, validation, Field A, and OOS training sets; adds OOS IDs/categories and loads or creates a shared lemma cache.

Input: none. Output: a dict with `train`, `val`, `field_a`, and `oos_train`; each DataFrame gets `text_lemma`. Cache file: `results/val/grid/cache_lemma.csv`.

```python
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
```

### `fit_one()`

Trains one configured model, predicts queue probabilities for validation and Field A, and records accuracy/runtime/feature count.

Input: one config and the loaded sets. Output: `(cfg, out)`; `out` contains `val` and `field_a` probability tables plus training/validation intent accuracy, seconds, and feature count. It does not choose thresholds.

```python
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
```

### `route()`

Applies one confidence threshold and fraud rule to queue probabilities; OOS beating all bank queues forces HUMAN.

Input: probability table and one `(threshold, rule, rule_p)` combination. Example: CARDS `.62`, FRAUD `.12`, threshold `.50`, `to_human` `.10` → that ID maps to `HUMAN`. Output: `{id: predicted_queue}`.

```python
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
```

### `passes()`

Checks the five bank limits on one metrics dictionary.

Input example: `fraud_missed=0`, `fraud=160`, `oos_auto=4`, `oos=100`, `mis=24`, `auto=1822`, `n=2100`, `cost=2045.71`. Output: `True` if fraud ≤4/240 rate, OOS ≤30/300 rate, misroutes ≤3%, automation ≥70%, and cost <Rs 12,000; otherwise `False`.

```python
def passes(m):
    return (m['fraud_missed'] / m['fraud'] <= 4 / 240 + 1e-12
            and m['oos_auto'] / m['oos'] <= 30 / 300 + 1e-12
            and m['mis'] / max(m['auto'], 1) <= 0.03 + 1e-12
            and m['auto'] / m['n'] >= 0.70 - 1e-12
            and m['cost'] < 12000)
```

### `score_model()`

Scores one trained model at each of the 126 threshold/fraud-rule combinations and selects its lowest-cost point that passes all five limits.

Input: model key, `fit_one()` output, validation gold labels, Field A gold labels. Output: `(summary_row, points)`. `points` has 126 records; `summary_row` holds the best point and validation/Field A metrics. If no point passes, best-point fields are empty/NaN.

```python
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
```

### `make_key()`

Serializes a config into the canonical key used to resume and join grid results.

Input: Stage 1, no preprocessing, `char25`, `C=5`, intent labels, no class weighting, `min_df=1`, no calibration. Output: `s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none`.

```python
def make_key(cfg):
    return (f"{cfg['stage']}|{cfg['prep']}|{cfg['feat']}|C={cfg['C']}|{cfg['labels']}"
            f"|cw={cfg['cw']}|min_df={cfg['min_df']}|cal={cfg['cal']}")
```

### `read_done()`

Loads the model checkpoint CSV if it exists.

Input: none. Output: a DataFrame of completed models from `models.csv`, or an empty DataFrame if no checkpoint exists.

```python
def read_done():
    if MODELS_CSV.exists():
        return pd.read_csv(MODELS_CSV, keep_default_na=False, na_values=[''])
    return pd.DataFrame()
```

### `append_csv()`

Appends rows to a CSV checkpoint, preserving the existing header/column order.

Input: destination Path and list of row dictionaries. Output: writes the file; returns `None`. Creates a header for a new file, but appends without one to an existing file.

```python
def append_csv(path, rows):
    df = pd.DataFrame(rows)
    if path.exists():
        # Keep the file's own column order, so an appended row never shifts under the header
        header = list(pd.read_csv(path, nrows=0).columns)
        df = df.reindex(columns=header)
    df.to_csv(path, mode='a', header=not path.exists(), index=False)
```

### `backfill_accuracy()`

Refits completed models whose training/validation intent accuracy columns are missing and checkpoints updated values after each fit.

Input: datasets and parallel job count. Output: updates `models.csv`; returns early if there are no missing accuracy values.

```python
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
```

### `run_stage()`

Skips already completed configs, fits remaining configs in parallel, scores each, and appends model summaries and all operating-point rows.

Input: config list, data sets, validation/Field A gold labels, and job count. Output: checkpoint writes to `models.csv` and `points.csv`, plus progress messages.

```python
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
```

### `qualifying()`

Keeps models with a passing validation operating point and at most the allowed Field A fraud misses.

Input: models DataFrame. Output: filtered copy where `val_cost` is present and `fa_fraud_missed <= 3` (DEC-014 filter).

```python
def qualifying(models):
    q = models[models['val_cost'].notna()].copy()
    q = q[q['fa_fraud_missed'] <= FIELD_A_MAX_FRAUD_MISSED].copy()
    return q
```

### `simplicity()`

Creates the ordered simplicity tuple used to break cost ties.

Input: one model row. Output tuple prioritizes no lemmatization, earlier `FEATURE_ORDER`, lower C, no OOS class, no balanced weighting, and no sigmoid calibration.

```python
def simplicity(row):
    return (row['prep'] == 'lemma', FEATURE_ORDER.index(row['feat']), row['C'],
            row['labels'] == 'intent_oos', row['cw'] == 'balanced', row['cal'] == 'sigmoid')
```

### `pick_best()`

Selects the cheapest qualifying model, treating candidates within Rs 200/1,000 as tied and choosing the simplest.

Input: model results DataFrame. Output: winning row; returns `None` if no model qualifies.

```python
def pick_best(models):
    q = qualifying(models)
    if len(q) == 0:
        return None
    cheapest = q['val_cost'].min()
    tied = q[q['val_cost'] <= cheapest + TIE_BAND].copy()
    tied['simplicity'] = tied.apply(simplicity, axis=1)
    tied = tied.sort_values(['simplicity', 'val_cost'])
    return tied.iloc[0]
```

### `base_cfg()`

Builds a configuration dictionary with defaults for optional model dimensions.

Input example: `base_cfg("s1", "none", "char25", 5)`. Output: `stage=s1`, `prep=none`, `feat=char25`, `C=5`, `labels=intent`, `cw=none`, `min_df=1`, `cal=none`.

```python
def base_cfg(stage, prep, feat, C, labels='intent', cw='none', min_df=1, cal='none'):
    return {'stage': stage, 'prep': prep, 'feat': feat, 'C': C, 'labels': labels,
            'cw': cw, 'min_df': min_df, 'cal': cal}
```


## Script entry point and stage order

Running `python src/grid.py --jobs 3` creates the output folder, loads data/gold labels, optionally backfills accuracy, runs Stage 1, derives Stage 2 from the top qualifying distinct Stage 1 setups, runs Stage 2, calibrates the best qualifying setup in Stage 3, then prints a summary. The exact orchestration is below.

```python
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
```

## Grid outputs

| File | Contents |
|---|---|
| `results/val/grid/models.csv` | One summary row per completed configuration, including best passing point, validation/Field A metrics, and accuracies |
| `results/val/grid/points.csv` | One row per model and operating point: 126 rows for each fully scored model |
| `results/val/grid/cache_lemma.csv` | Shared lemmatized text cache |

Checkpoints are appended as work finishes, so reruns skip model keys already present in `models.csv`.
