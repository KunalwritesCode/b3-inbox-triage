# Multi-class confusion matrices: true queue (rows) against the routing decision, the seven queues or HUMAN (columns)
# Reads saved predictions files only, so nothing is retrained. Each matrix is cross-checked against the client's metrics().
# Run from the repository root, after src/keyword_router.py, src/baseline.py and src/field_b.py:
#   python src/confusion.py                       keyword router and baseline on validation and field samples A and B
#   python src/confusion.py --gold G --pred P     any other labelled file and predictions file (for example a grid model)

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import settings

sys.path.insert(0, "client")
from accept import HUMAN, OOS, load_gold, load_pred, metrics   # the client's scorer, imported unchanged

ROWS = settings.QUEUES + [OOS]
COLS = settings.QUEUES + [HUMAN]

# The default runs: (set name, gold file, predictions file)
RUNS = [('validation', settings.VAL, f"{settings.VAL_RESULTS}/keyword.csv"),
        ('validation', settings.VAL, f"{settings.VAL_RESULTS}/baseline.csv"),
        ('field A', settings.FIELD_A, f"{settings.FIELD_RESULTS}/a_keyword.csv"),
        ('field A', settings.FIELD_A, f"{settings.FIELD_RESULTS}/a_baseline.csv"),
        ('field B', settings.FIELD_B, f"{settings.FIELD_RESULTS}/b_keyword.csv"),
        ('field B', settings.FIELD_B, f"{settings.FIELD_RESULTS}/b_baseline.csv")]


def confusion(gold, pred):
    # Count every (true queue, decision) pair; rows with no messages in this file are dropped
    pairs = pd.DataFrame({'true': [gold[i] for i in gold], 'pred': [pred[i] for i in gold]})
    cm = pd.crosstab(pairs['true'], pairs['pred']).reindex(index=ROWS, columns=COLS, fill_value=0)
    return cm[cm.sum(axis=1) > 0]


def counts_from(cm):
    # The client's counts, read off the matrix (definitions in context/baseline/metrics.md section 1)
    routed = cm.drop(columns=HUMAN)
    correct = sum(routed.loc[q, q] for q in settings.QUEUES if q in routed.index)
    row = lambda r: routed.loc[r] if r in routed.index else pd.Series(0, index=routed.columns)
    return {'n': int(cm.values.sum()),
            'auto': int(routed.values.sum()),
            'mis': int(routed.values.sum() - correct),
            'fraud_missed': int(row('FRAUD').drop('FRAUD').sum()),
            'oos_auto': int(row(OOS).sum())}


def check(cm, gold, pred):
    # Stop if the matrix disagrees with the scorer: then the matrix, not the scorer, is wrong
    m = metrics(gold, pred)
    mine = counts_from(cm)
    wrong = {k: (v, m[k]) for k, v in mine.items() if v != m[k]}
    if wrong:
        sys.exit(f"STOP: matrix counts differ from metrics() (matrix, scorer): {wrong}")
    return mine


def plot(cm, title, out):
    # Heatmap, with each row shaded by its own share so small queues stay readable; the cells show counts
    share = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(cm) + 2))
    ax.imshow(share.values, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for r in range(len(cm.index)):
        for c in range(len(cm.columns)):
            v = cm.iat[r, c]
            if v:
                colour = 'white' if share.iat[r, c] > 0.6 else 'black'
                ax.text(c, r, v, ha='center', va='center', color=colour, fontsize=9)
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=30, ha='right')
    ax.set_yticks(range(len(cm.index)), cm.index)
    ax.set_xlabel('routing decision')
    ax.set_ylabel('true queue')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run(set_name, gold_path, pred_path):
    gold = load_gold(gold_path)
    pred = load_pred(pred_path, gold)
    cm = confusion(gold, pred)
    c = check(cm, gold, pred)

    stem = Path(pred_path).with_suffix('')
    cm.to_csv(f"{stem}_confusion.csv", index_label='true')
    title = f"{stem.name} on {set_name} (n = {c['n']:,})\nauto {c['auto']}, mis {c['mis']}, " \
            f"fraud missed {c['fraud_missed']}, out-of-scope auto {c['oos_auto']}"
    plot(cm, title, f"{stem}_confusion.png")

    print(f"\n{title}")
    print(cm.to_string())
    print('Saved', f"{stem}_confusion.csv", 'and', f"{stem}_confusion.png", '(counts match metrics())')


def main():
    p = argparse.ArgumentParser(description='Confusion matrices: true queue against routing decision')
    p.add_argument('--gold', help='labelled file with id and queue columns')
    p.add_argument('--pred', help='predictions file with id and queue columns')
    p.add_argument('--name', default='custom', help='set name for the title, with --gold and --pred')
    a = p.parse_args()

    if bool(a.gold) != bool(a.pred):
        sys.exit('STOP: give both --gold and --pred, or neither.')
    runs = [(a.name, a.gold, a.pred)] if a.gold else RUNS
    for set_name, gold_path, pred_path in runs:
        run(set_name, gold_path, pred_path)


if __name__ == '__main__':
    main()
