# Training-set metrics, for comparison with validation (how much the models fit the data they learned from)
# Scores the saved baseline and the bank's keyword router on data/splits/train.csv with the client's scorer,
# and writes the baseline's log loss and intent accuracy on training and validation. Nothing is retrained.
# Run from the repository root, after src/baseline.py:  python src/train_metrics.py

import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import settings
from baseline import chosen_confidence, features, get_queue_probs, route

OUT = Path("results/train")


def score(gold, pred, out):
    # The client's script, unchanged, produces the numbers
    subprocess.run([sys.executable, "client/accept.py", "score", "--gold", gold, "--pred", Path(pred).as_posix(),
                    "--out", Path(out).as_posix()], check=True)


def keyword_routes(texts):
    # The same rules, order and case handling as src/keyword_router.py
    rules = pd.read_csv(settings.KEYWORD_RULES).sort_values('order').dropna(subset=['pattern', 'queue'])
    flags = re.IGNORECASE if settings.KEYWORD_IGNORE_CASE else 0
    compiled = [(re.compile(str(p), flags), q) for p, q in zip(rules['pattern'], rules['queue'])]
    out = []
    for text in texts:
        queue = 'HUMAN'
        if not pd.isna(text) and str(text).strip() != '':
            for pattern, q in compiled:
                if pattern.search(str(text)):
                    queue = q
                    break
        out.append(queue)
    return out


OUT.mkdir(parents=True, exist_ok=True)
train = pd.read_csv(settings.TRAIN)
val = pd.read_csv(settings.VAL)
intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']

# 1. The saved baseline, routed at its own operating point
with open(settings.BASELINE_MODEL, 'rb') as f:
    bundle = pickle.load(f)
cfg, vectorizers, model = bundle['config'], bundle['vectorizers'], bundle['model']
if cfg['prep'] == 'lemma':
    sys.exit('Lemmatized setups are not supported here')

probs = get_queue_probs(vectorizers, model, train, intent_to_queue)
probs['queue'] = route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
probs['confidence'] = chosen_confidence(probs, probs['queue'])
probs[['id', 'queue', 'confidence']].round(4).to_csv(OUT / "baseline.csv", index=False)
score(settings.TRAIN, OUT / "baseline.csv", OUT / "baseline.json")

# 2. The keyword router
kw = pd.DataFrame({'id': train['id'], 'queue': keyword_routes(train['text'])})
kw.to_csv(OUT / "keyword.csv", index=False)
score(settings.TRAIN, OUT / "keyword.csv", OUT / "keyword.json")

# 3. Fit: intent accuracy and log loss on training and on the Banking77 part of validation
fit = {'setup': cfg}
for name, df in (('train', train), ('val_banking77', val[val['queue'] != 'OUT_OF_SCOPE'])):
    X = features(vectorizers, df)
    p = model.predict_proba(X)
    fit[name] = {'n': int(len(df)),
                 'intent_accuracy_pct': round(float(np.mean(model.classes_[p.argmax(axis=1)] == df['category'])) * 100, 2),
                 'log_loss': round(float(log_loss(df['category'], p, labels=model.classes_)), 4)}
with open(OUT / "baseline_fit.json", 'w') as f:
    json.dump(fit, f, indent=2)
print(json.dumps(fit, indent=2))
