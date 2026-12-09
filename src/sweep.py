# Try every operating point of the baseline on validation and score each one with the client's own metrics
# Reads the saved queue probabilities, so nothing is retrained.
# Run from the repository root, after src/baseline.py:  python src/sweep.py

import sys

import numpy as np
import pandas as pd

import settings

sys.path.insert(0, "client")
from accept import load_gold, metrics   # the client's scorer, imported unchanged

# 1. Validation gold labels and the baseline's queue probabilities
gold = load_gold(settings.VAL)
probs = pd.read_csv(f"{settings.VAL_RESULTS}/baseline_probs.csv")

probs['top_queue'] = probs[settings.QUEUES].idxmax(axis=1)
probs['confidence'] = probs[settings.QUEUES].max(axis=1)
print(probs[['id', 'top_queue', 'confidence', 'FRAUD']].head())

# 2. The operating points to try: a threshold, and a fraud rule with its own probability
thresholds = np.round(np.arange(0.30, 0.96, 0.05), 2)
fraud_rules = [('none', 0.0),
               ('to_fraud', 0.2), ('to_fraud', 0.3), ('to_fraud', 0.4),
               ('to_human', 0.1), ('to_human', 0.2), ('to_human', 0.3)]

# 3. Route every message at every operating point, then score it
rows = []
for rule, rule_p in fraud_rules:
    for threshold in thresholds:
        pred = np.where(probs['confidence'] >= threshold, probs['top_queue'], 'HUMAN')
        if rule == 'to_fraud':
            pred = np.where(probs['FRAUD'] >= rule_p, 'FRAUD', pred)
        if rule == 'to_human':
            cond = (probs['FRAUD'] >= rule_p) & (probs['top_queue'] != 'FRAUD')
            pred = np.where(cond, 'HUMAN', pred)

        m = metrics(gold, dict(zip(probs['id'], pred)))
        rows.append({'threshold': threshold, 'fraud_rule': rule, 'fraud_rule_p': rule_p,
                     'auto': m['auto'], 'n': m['n'], 'mis': m['mis'],
                     'fraud_missed': m['fraud_missed'], 'fraud': m['fraud'],
                     'oos_auto': m['oos_auto'], 'oos': m['oos'], 'cost': m['cost']})

sweep = pd.DataFrame(rows)

# 4. The bank's five terms, as rates on validation
sweep['auto_pct'] = sweep['auto']/sweep['n']*100
sweep['mis_pct'] = sweep['mis']/sweep['auto'].replace(0, float('nan'))*100
sweep['fraud_missed_pct'] = sweep['fraud_missed']/sweep['fraud']*100
sweep['oos_auto_pct'] = sweep['oos_auto']/sweep['oos']*100

sweep['is_pass'] = np.where(
    (sweep['fraud_missed_pct'] <= 4/240*100)
    & (sweep['oos_auto_pct'] <= 30/300*100)
    & (sweep['mis_pct'] <= 3)
    & (sweep['auto_pct'] >= 70)
    & (sweep['cost'] < 12000),
    1, 0
)

sweep.round(2).to_csv(f"{settings.VAL_RESULTS}/baseline_sweep.csv", index=False)
print('Saved', f"{settings.VAL_RESULTS}/baseline_sweep.csv", '| operating points:', sweep.shape[0])

# 5. Operating points that pass every term, cheapest first
passing = sweep[sweep['is_pass'] == 1].copy()
passing = passing.sort_values('cost')
print('Passing operating points:', passing.shape[0], 'of', sweep.shape[0])
print(passing[['threshold', 'fraud_rule', 'fraud_rule_p', 'auto_pct', 'mis_pct',
               'fraud_missed', 'oos_auto', 'cost']].head(10).round(2).to_string(index=False))

# 6. The current setting in settings.py, for comparison
current = sweep[(sweep['threshold'] == settings.THRESHOLD)
                & (sweep['fraud_rule'] == settings.FRAUD_RULE)
                & (sweep['fraud_rule_p'] == settings.FRAUD_RULE_P)]
print('Current setting in settings.py:')
print(current[['threshold', 'fraud_rule', 'fraud_rule_p', 'auto_pct', 'mis_pct',
               'fraud_missed', 'oos_auto', 'cost']].round(2).to_string(index=False))
