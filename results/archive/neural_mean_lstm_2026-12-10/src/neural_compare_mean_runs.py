"""Plot the previous and current mean-model runs: python src/neural_compare.py [--show].

Saves comparison.png (learning curves) and routing_comparison.png (client terms).
Reads saved results only; does not train or tune anything.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

import settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'client'))
from accept import (MAX_FRAUD_MISSED_RATE, MAX_OOS_AUTO_RATE,
                    MAX_MISROUTE_AMONG_AUTO, MIN_AUTO_SHARE, MAX_COST_PER_1000)


def compare(show=False):
    rows = []
    scores = []
    archive = ROOT / 'results/archive/neural_mean_lstm_2026-12-10'
    inputs = [('mean_30', archive / 'results/neural/mean', archive / 'results/val/neural/mean'),
              ('mean_current', ROOT / settings.NEURAL_RESULTS / 'mean', ROOT / settings.NEURAL_VAL_RESULTS / 'mean')]
    labels = ['Previous mean (30-epoch cap)', 'Current mean (60-epoch cap)']
    for name, result_dir, score_dir in inputs:
        run = json.loads((result_dir / 'run.json').read_text())
        score = json.loads((score_dir / 'score.json').read_text())
        scores.append(score)
        rows.append({'model': name, 'best_epoch': run['best_epoch'], 'stop_epoch': run['stop_epoch'],
                     'best_val_loss': run['best_val_loss'], 'intent_accuracy': run['intent_accuracy'],
                     'parameters': run['parameter_count'], 'seconds': run['seconds'],
                     'fraud_missed': score['fraud_missed'], 'oos_auto': score['oos_auto'],
                     'misroute_pct': 100 * score['mis'] / score['auto'] if score['auto'] else 0,
                     'automation_pct': 100 * score['auto'] / score['n'], 'cost': score['cost'],
                     'all_terms_pass': score['all_terms_pass'], 'passing_points': run['passing_points'],
                     **run['policy']})
    table = pd.DataFrame(rows)
    output = ROOT / settings.NEURAL_RESULTS
    table.to_csv(output / 'comparison.csv', index=False)

    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['tab:blue', 'tab:orange']
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (name, result_dir, _), label in zip(inputs, labels):
        loss = pd.read_csv(result_dir / 'loss.csv')
        axes[0].plot(loss.epoch, loss.train_loss, label=label)
        axes[1].plot(loss.epoch, loss.val_loss, label=label)
        axes[2].plot(loss.epoch, 100 * loss.val_accuracy, label=label)
        best = loss.loc[loss.epoch == int(table.loc[table.model == name, 'best_epoch'].iloc[0])].iloc[0]
        axes[1].scatter(best.epoch, best.val_loss, zorder=3)
    titles = ['Training loss', 'Validation loss (dots = saved checkpoints)', 'Validation intent accuracy']
    for i, (ax, title) in enumerate(zip(axes, titles)):
        ax.set(xlabel='Epoch', ylabel='Accuracy (%)' if i == 2 else 'Cross-entropy', title=title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle('Same mean-embedding network and minibatches; longer epoch budget only')
    fig.tight_layout()
    fig.savefig(output / 'comparison.png', dpi=120)

    # The scorer scales count limits to the actual validation sample sizes.
    assert len({(s['n'], s['fraud'], s['oos']) for s in scores}) == 1, 'Models were scored on different sample sizes'
    fraud_limit = math.floor(scores[0]['fraud'] * MAX_FRAUD_MISSED_RATE + 1e-9)
    oos_limit = math.floor(scores[0]['oos'] * MAX_OOS_AUTO_RATE + 1e-9)
    panels = [
        ('fraud_missed', f"Fraud misrouted (of {scores[0]['fraud']})", fraud_limit, 'at most', False),
        ('oos_auto', f"OOS auto-routed (of {scores[0]['oos']})", oos_limit, 'at most', False),
        ('misroute_pct', 'Misroutes among automated decisions (%)', 100 * MAX_MISROUTE_AMONG_AUTO, 'at most', False),
        ('automation_pct', 'Messages automatically routed (%)', 100 * MIN_AUTO_SHARE, 'at least', True),
        ('cost', 'Cost per 1,000 messages (Rs)', MAX_COST_PER_1000, 'below', False),
        ('intent_accuracy', 'Intent accuracy (%) — diagnostic only', None, '', True),
    ]
    routing_fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (column, title, limit, direction, higher_is_better) in zip(axes.flat, panels):
        values = table[column].to_numpy() * (100 if column == 'intent_accuracy' else 1)
        bars = ax.bar(['Previous mean', 'Current mean'], values, color=colors, width=0.55)
        ax.bar_label(bars, labels=[f'{v:,.2f}' for v in values], padding=3)
        if limit is not None:
            ax.axhline(limit, color='crimson', linestyle='--', label=f'{direction} {limit:g}')
            for bar, value in zip(bars, values):
                failed = value < limit if higher_is_better else value > limit
                if direction == 'below':
                    failed = value >= limit
                if failed:
                    bar.set_hatch('//')
                    bar.set_edgecolor('crimson')
            ax.legend(fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(max(values), limit or 0, 1) * 1.25)
        if column in ['automation_pct', 'intent_accuracy']:
            ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
    routing_fig.suptitle('Validation routing at each model’s own policy — hatched bar = failed client term')
    notes = [f"{row.model}: threshold {row.threshold:.2f}, {row.status}, {row.passing_points}/126 passing points"
             for row in table.itertuples()]
    routing_fig.text(0.5, 0.01, ' | '.join(notes), ha='center', fontsize=9)
    routing_fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    routing_fig.savefig(output / 'routing_comparison.png', dpi=120)

    # These are mean minibatch L2 norms of weight gradients, measured before Adam updates.
    # They are diagnostics, not a proof that every token/neuron has a healthy gradient.
    current = pd.read_csv(output / 'mean/loss.csv')
    gradient_fig, ax = plt.subplots(figsize=(8, 4))
    for column, label in [('grad_embedding', 'Embedding'), ('grad_hidden', 'Hidden layer'), ('grad_output', 'Output')]:
        ax.plot(current.epoch, current[column], label=label)
    ax.set(xlabel='Epoch', ylabel='Mean minibatch gradient L2 norm (log scale)',
           title='Gradient magnitudes during training')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    gradient_fig.tight_layout()
    gradient_fig.savefig(output / 'gradient_norms.png', dpi=120)
    if show:
        plt.show()
    plt.close('all')
    print('Saved:', output / 'comparison.png')
    print('Saved:', output / 'routing_comparison.png')
    print('Saved:', output / 'gradient_norms.png')
    print(table.round(4).to_string(index=False))
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--show', action='store_true', help='also open plot windows on a desktop with a GUI backend')
    compare(show=parser.parse_args().show)
