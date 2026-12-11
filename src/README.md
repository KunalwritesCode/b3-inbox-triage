# Source code in the current checkout

This inventory describes `baseline_owner_rohit` as of 11 Dec 2026. The neural implementation is on `feat/neural-model` and is not merged here. The root README has the runnable commands and current verdicts.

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
| `neural.py` | Not present on this branch; implementation and results remain on `feat/neural-model` |

All reported acceptance numbers come from `client/accept.py`. `src/settings.py` holds settings that affect the baseline result. Use the root README for setup and execution commands.
