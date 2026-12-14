# Source code in the current checkout

This inventory describes the merged `baseline_owner_rohit` checkout at `f644460` on 11 Dec 2026. PR #35 added the neural implementation; the root README has runnable commands and current verdicts.

| Module | Current purpose |
|---|---|
| `data.py` | Build the fixed Banking77 split and append the designated out-of-scope validation messages |
| `settings.py` | Central paths, model options, DEC-014 operating point, and input-file settings |
| `keyword_router.py` | Apply the client's ordered, case-insensitive rules and score validation plus field samples A and B |
| `baseline.py` | Train/save the TF-IDF plus logistic regression model and write scored predictions |
| `predict.py` | Route one message using the saved baseline; empty input goes to HUMAN |
| `sweep.py` | Score baseline thresholds and fraud rules on validation |
| `grid.py` | Run and rank the staged baseline model grid |
| `chart.py` | Regenerate the validation threshold trade-off chart |
| `confusion.py` | Write confusion matrices for configured prediction and label files |
| `field_b.py` | Score field sample B with the saved baseline; does not retrain |
| `final.py` | Write frozen-test predictions; `client/accept.py test` records an official run |
| `train_metrics.py` | Write training-set metrics for the keyword router and baseline |
| `neural.py` | Train, score and chart the selected two-seed neural ensemble; routing blends its scores with the saved TF-IDF model |

All reported acceptance numbers come from `client/accept.py`. `src/settings.py` holds settings for the baseline and neural operating points. The neural result JSONs are stamped `9855f60`; it has validation and field A/B results but no frozen-test result. Use the root README for setup and execution commands.
