# Threshold trade-off chart for the baseline on validation (demo step D5: one command rewrites it)
# Run from the repository root, after src/sweep.py:  python src/chart.py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

import settings

# 1. The sweep, for no fraud rule and for the rule in settings.py
sweep = pd.read_csv(f"{settings.VAL_RESULTS}/baseline_sweep.csv")

no_rule = sweep[sweep['fraud_rule'] == 'none'].copy()
with_rule = sweep[(sweep['fraud_rule'] == settings.FRAUD_RULE)
                  & (sweep['fraud_rule_p'] == settings.FRAUD_RULE_P)].copy()
rule_label = f"{settings.FRAUD_RULE} at {settings.FRAUD_RULE_P}"

# 2. One panel per business term, each with the bank's limit as a dashed line
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

panels = [('auto_pct', 'Messages auto-routed (%)', 70, 'at least 70%'),
          ('mis_pct', 'Misroutes among auto-routed (%)', 3, 'at most 3%'),
          ('fraud_missed', 'Fraud sent to a wrong queue (of 160)', 2, 'at most 2 of 160'),
          ('cost', 'Cost per 1,000 messages (Rs)', 12000, 'below Rs 12,000')]

for ax, (col, title, limit, limit_label) in zip(axes, panels):
    ax.plot(no_rule['threshold'], no_rule[col], marker='o', label='no fraud rule')
    ax.plot(with_rule['threshold'], with_rule[col], marker='s', label=rule_label)
    ax.axhline(limit, color='grey', linestyle='--', label=limit_label)
    ax.axvline(settings.THRESHOLD, color='black', linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel('threshold')
    ax.legend(fontsize=8)

# Cost is dominated by the Rs 12,000 line, so show the range where the operating points sit
axes[3].set_ylim(0, 12500)

fig.suptitle(f"Baseline operating point on validation (vertical line: threshold {settings.THRESHOLD}, {rule_label})")
fig.tight_layout()

out = f"{settings.VAL_RESULTS}/tradeoff.png"
fig.savefig(out, dpi=120)
print('Saved', out)
