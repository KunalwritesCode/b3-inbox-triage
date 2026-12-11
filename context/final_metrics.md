# Final metrics: every system on every set, in one place

As of Fri 11 Dec 2026, local branch `baseline_owner_rohit` at `f644460`, after merging the neural model in PR #35 and integration PR #36. Every number below is copied from a result file, and the file is named beside it. For metric definitions and history, see `context/baseline/metrics.md`.

**Where the numbers come from**

| Files | Written by | Commit stamped in the file |
|---|---|---|
| `results/val/baseline.*`, `results/field/a_baseline.*` | `python src/baseline.py`, scored by `client/accept.py` | `0516186`; the DEC-014 code and saved model are committed, and the result stamps match the rerun |
| `results/train/*` | `python src/train_metrics.py` (new, 11 Dec), scored by `client/accept.py` | Same as above |
| `results/val/keyword.*`, `results/field/a_keyword.*` | `python src/keyword_router.py` | `bd643c3` |
| `results/field/b_baseline.*` | `python src/field_b.py`: saved DEC-014 model, no retraining | `3662c6a`; scorer output is committed, and the current scoring script is in `src/field_b.py` |
| `results/field/b_keyword.*` | `python src/keyword_router.py` | `0b4cf57`; the field B scoring code is committed in `src/keyword_router.py` |
| `results/final/*` | `python src/final.py`, scored by `client/accept.py test` | `7925890`, marked "dirty" at run time because of cached line endings; local `v1-freeze` points to this commit |
| `results/val/baseline_sweep.csv` | `python src/sweep.py`, using the client's `metrics()` | None (no stamp field) |
| `results/val/grid/models.csv` | `python src/grid.py`, using the client's `metrics()` | None; committed at `2c8da9c`, refitted at `3e7882c` |
| Selected neural ensemble: `results/val/neural.json`, `results/val/neural/*`, `results/field/{a,b}_neural.json` | `src/neural.py`, merged in PR #35; selected weights in `models/neural.pt` | Result JSONs stamped `9855f60`; validation and field A/B; no frozen-test run |
| First setting (DEC-007) | `results/val/baseline.json`, `results/field/a_baseline.json` **as committed at `7b03258`** | `bd643c3` |

---

## 1. The bar: the bank's limits and costs

**Costs:** a correct auto-route costs Rs 0; a hand-over to a person costs Rs 12; a misroute costs Rs 40; a fraud message in a non-fraud queue costs Rs 40 + Rs 2,000 = Rs 2,040.

| Term | Bank's limit (frozen test) | Scaled to training (639 fraud) | Scaled to validation | Scaled to field A | PRD target on validation |
|---|---|---|---|---|---|
| T1 Fraud auto-routed to a wrong queue | ≤ 4 of 240 (1.67%) | ≤ 10 of 639 | ≤ 2 of 160 | ≤ 1 of 90 | ≤ 2 of 160 |
| T2 Out-of-scope auto-routed | ≤ 30 of 300 (10%) | — (none in training) | ≤ 10 of 100 | — (none in field A) | ≤ 8 of 100 |
| T3 Misroutes among auto-routed | ≤ 3% | ≤ 3% | ≤ 3% | ≤ 3% | ≤ 2.5% |
| T4 Messages auto-routed | ≥ 70% | ≥ 70% | ≥ 70% | ≥ 70% | ≥ 72.5% |
| T5 Cost per 1,000 messages | < Rs 12,000 | < Rs 12,000 | < Rs 12,000 | < Rs 12,000 | ≤ Rs 10,000 |

The PRD targets are those in `docs/PRD.md` "Success measures", revised Fri 11 Dec. The field A fraud rule for choosing models is relative: no more than the DEC-014 baseline's 3 of 90 (`docs/DECISIONS.md` DEC-014).

## 2. The data sets

| Set | File | Messages | Fraud | Out-of-scope | Labels | Use |
|---|---|---|---|---|---|---|
| Training | `data/splits/train.csv` | 8,003 | 639 | 0 | 77 intents → 7 queues | Fit every model |
| Validation | `data/splits/val.csv` | 2,100 (2,000 Banking77 + 100 out-of-scope, DEC-008) | 160 | 100 (4.8%) | 77 intents + out-of-scope | Choose setups and operating points |
| Out-of-scope for training | `data/oos_train.csv` | 100 | 0 | 100 | — | The 12 `intent_oos` grid runs and neural training runs that use the designated OOS examples |
| Field sample A | `data/field_a.csv` | 360 | 90 | 0 | 7 queues | Reject setups; not an independent test of the pick |
| Field sample B | `data/field_b.csv` | 43 | 5 | 5 | 7 queues + out-of-scope, labelled twice (30 of 43 agree, kappa 0.64) | Scored once; never trained or tuned on |
| Frozen test | `data/frozen_test.csv` | 3,380 | 240 | 300 (8.9%) | 7 queues + out-of-scope | **Run once per system, 11 Dec** (keyword, baseline) |

Queue mix:

| Queue | Training | Validation | Field A | Field B | Frozen test |
|---|---:|---:|---:|---:|---:|
| CHARGES | 2,048 | 512 | 30 | 3 | 680 |
| CARDS | 1,912 | 478 | 180 | 4 | 840 |
| TRANSFERS | 1,127 | 282 | 30 | 11 | 400 |
| TOPUPS | 951 | 237 | 0 | 3 | 360 |
| ACCOUNT | 811 | 202 | 30 | 9 | 360 |
| FRAUD | 639 | 160 | 90 | 5 | 240 |
| CASH | 515 | 129 | 0 | 3 | 200 |
| OUT_OF_SCOPE | 0 | 100 | 0 | 5 | 300 |
| **Total** | 8,003 | 2,100 | 360 | 43 | 3,380 |

---

## 3. Headline: every system on every set

**Bold** marks a term that fails the bank's limit on that set.

| System | Set | Fraud missed | Out-of-scope auto-routed | Misroutes among auto-routed | Auto-routed | Hand-overs | Cost per 1,000 | Bank's terms | Source |
|---|---|---|---|---|---|---|---|---|---|
| Everything to a person | Validation | 0 of 160 | 0 of 100 | — | **0%** | 2,100 | **Rs 12,000** | Fail (T4, T5) | By definition |
| Keyword router (the bank's) | Training | **209 of 639** | — | **1,422 of 6,198 (22.9%)** | 77.4% | 1,805 | **Rs 62,044** | Fail (T1, T3, T5) | `results/train/keyword.json` |
| | Validation | **64 of 160** | 2 of 100 | **353 of 1,572 (22.5%)** | 74.9% | 528 | **Rs 70,693** | Fail (T1, T3, T5) | `results/val/keyword.json` |
| | Field A | **26 of 90** | — | **30 of 261 (11.5%)** | 72.5% | 99 | **Rs 151,078** | Fail (T1, T3, T5) | `results/field/a_keyword.json` |
| | Field B | **2 of 5** | 0 of 5 | **7 of 19 (36.8%)** | **44.2%** | 24 | **Rs 106,233** | Fail (T1, T3, T4, T5) | `results/field/b_keyword.json` |
| | **Frozen test** | **84 of 240** | 9 of 300 | **547 of 2,418 (22.6%)** | 71.5% | 962 | **Rs 59,593** | Fail (T1, T3, T5) | `results/final/keyword.json` |
| **Baseline, DEC-014** (char 2–5-grams, C = 5, threshold 0.50, `to_human` 0.1) | Training | 0 of 639 | — | 19 of 7,752 (0.25%) | 96.9% | 251 | Rs 471 | Pass | `results/train/baseline.json` |
| | **Validation** | **0 of 160** → pass | 4 of 100 | 24 of 1,822 (1.32%) | 86.8% | 278 | **Rs 2,046** → pass | **Pass** | `results/val/baseline.json` |
| | Field A | **3 of 90** | — | **13 of 194 (6.7%)** | **53.9%** | 166 | **Rs 23,644** | Fail (T1, T3, T4, T5) | `results/field/a_baseline.json` |
| | Field B | **1 of 5** | 0 of 5 | **2 of 12 (16.7%)** | **27.9%** | 31 | **Rs 57,023** | Fail (T1, T3, T4, T5) | `results/field/b_baseline.json` |
| | **Frozen test** | **0 of 240** | 22 of 300 | 45 of 2,809 (1.6%) | 83.1% | 571 | Rs 2,560 | **Pass** | `results/final/baseline.json` |
| First setting, DEC-007 (word 1–2-grams, C = 10, 0.55, `to_fraud` 0.3), superseded | Validation | 0 of 160 | 5 of 100 | 22 of 1,745 (1.26%) | 83.1% | 355 | Rs 2,448 | Pass | `results/val/baseline.json` at `7b03258` |
| | Field A | **5 of 90** | — | **15 of 166 (9.0%)** | **46.1%** | 194 | **Rs 35,911** | Fail (T1, T3, T4, T5) | `results/field/a_baseline.json` at `7b03258` |
| Closest alternative (word 1-grams + char 2–5-grams, C = 3, 0.55, `to_human` 0.2) | Validation | 0 of 160 | 4 of 100 | 0.83% | 86.2% | — | Rs 1,943 | Pass | `results/val/grid/models.csv` |
| | Field A | **3 of 90** | — | **5.9%** | **52.2%** | — | **Rs 23,622** | Fail (all four) | same |
| Neural ensemble, selected by DEC-016 (word and character networks plus 25% TF-IDF blend; queue 0.625, fraud review 0.05, OOS cutoff 0.01, account guard) | Validation | 0 of 160 | 5 of 100 | 31 of 1,874 (1.65%) | 89.2% | 226 | Rs 1,881.90 | Pass | `results/val/neural.json` |
| | Field A | 0 of 90 | — | **17 of 244 (6.97%)** | **67.8%** | 116 | Rs 5,755.56 | Fail (T3, T4) | `results/field/a_neural.json` |
| | Field B | **1 of 5** | 0 of 5 | **2 of 16 (12.5%)** | **37.2%** | 27 | **Rs 55,906.98** | Fail (T1, T3, T4, T5) | `results/field/b_neural.json` |

**Against the PRD's targets on validation:**
- **Pass:** the DEC-014 baseline, the first setting, the closest alternative and the selected neural model.
- **Fail:** the keyword router.

**What the table says:**

- **On the frozen test, the one that counts, the baseline passes all five terms** and the keyword router fails three. The baseline costs Rs 2,560 per 1,000 against Rs 2,046 on validation, and auto-routes 22 of 300 out-of-scope messages (7.3%, against 4% on validation).
- **The selected neural ensemble is cheaper than the DEC-014 baseline on validation** (Rs 1,881.90 against Rs 2,045.71) and passes all five terms. It also has fewer fraud misses on Field A (0 vs 3) and lower cost, but fails field A misroute and automation terms. On Field B it misses one of five fraud messages and fails four terms, like the baseline.
- **No system passes all terms on field A.** The keyword router and DEC-014 baseline fail fraud, misroute and cost terms; the neural ensemble passes fraud and cost, but fails misroute and automation. All 3 of the baseline's fraud misses are CLINC150 `freeze_account` messages: "i want my account locked out" → ACCOUNT, "block my american saving bank for now" → CARDS, "i need to put a stop on my bank account" → TRANSFERS (`results/field/a_baseline.csv`).
- **Field B (people outside the team):** the baseline hands 31 of 43 messages to a person and misroutes 2 of the 12 it routes. Its one fraud miss (B40, sent to CARDS) is Rs 46,512 of the Rs 57,023. The neural ensemble hands off 27 and misroutes 2 of its 16 automatic routes. Both exceed twice their validation misroute rates, so PRD evidence rule 3 applies: the client's third claim is not supported.
- **Training against validation:**
  - The baseline is far more confident on training (96.9% auto-routed, Rs 471) than on validation (86.8%, Rs 2,046). That gap is the expected fit to training data, and validation is the number to quote.
  - The keyword router has no training, so its training and validation numbers are about the same (Rs 62,044 against Rs 70,693).

---

## 4. Model fit: training against validation

### 4.1 The DEC-014 baseline

Source: `results/train/baseline_fit.json`.

| | Training (8,003) | Validation, Banking77 part (2,000) | Gap |
|---|---|---|---|
| Intent accuracy (77 intents) | 98.40% | 89.25% | 9.15 points |
| Log loss (77 intents) | 0.2794 | 0.5646 | ×2.0 |
| Queue routing cost per 1,000 | Rs 471 | Rs 2,046 (2,100 messages, including out-of-scope) | ×4.3 |

### 4.2 Across the 94 grid models

Source: `results/val/grid/models.csv`.

| | Minimum | Median | Maximum |
|---|---|---|---|
| Training intent accuracy | 96.6% | 99.75% | 100% |
| Validation intent accuracy | 87.1% | 89.8% | 90.85% |
| Validation cost per 1,000 (at each model's cheapest passing point) | Rs 1,659 | Rs 1,982 | Rs 3,621 |
| Field A fraud missed (of 90) | 2 | 8 | 20 |

Four setups compared:

| Setup | Training intent accuracy | Validation intent accuracy |
|---|---|---|
| DEC-014 baseline (char 2–5, C = 5) | 98.4% | 89.25% |
| Closest alternative (word 1 + char 2–5, C = 3) | 98.94% | 90.0% |
| First setting (word 1–2, C = 10) | 99.91% | 88.25% |
| Validation-cheapest (word 1–2 + char 2–5, C = 80) | 100% | 90.1% |

The mean training accuracy rises with C, from 98.8% at C = 3 to 99.95% at C = 80, while validation stays between 89.4% and 89.8%. A higher C fits the training data more closely and does not help on held-out messages.

### 4.3 Initial neural experiments (PR #19; superseded by DEC-016)

**Superseded:** these are the earlier mean-embedding models. The branch now selects a different model (section 3).

Sources: `results/neural/{mean,mean_oos}/run.json` and `loss.csv` on `feat/neural-model`.

| | `mean_oos` | `mean` |
|---|---|---|
| Classes | 78 (77 intents + out-of-scope) | 77 |
| Training rows | 8,103 (8,003 + 100 out-of-scope) | 8,003 |
| Parameters | 286,234 | 268,069 |
| Stopping rule | Early stopping, patience 3, maximum 60 epochs | Same |
| Best epoch / stopped at | 34 / 37 | 41 / 44 |
| Training loss at the best epoch | 0.291 | 0.253 |
| Validation loss at the best epoch | 0.646 (2,100 rows) | 0.528 |
| Validation intent accuracy (2,000 Banking77) | 86.45% | 85.45% |
| Sanity check: overfit 100 messages | 100% in 15 epochs | — |
| Operating point | 0.95, no fraud rule | 0.95, no fraud rule |
| Training time | 5.7 s | — |

The neural losses use different classes and rows from the baseline's log loss, so the two are not directly comparable. Compare them on intent accuracy and on the routing table in section 3.

---

## 5. Operating points of the DEC-014 baseline

Source: `results/val/baseline_sweep.csv`. It covers 14 thresholds × 7 fraud rules, 98 points, all on validation. **43 of the 98 pass all five of the bank's terms.**

| Threshold | Fraud rule | Auto-routed | Misroutes | Fraud missed | Out-of-scope | Cost per 1,000 | Pass |
|---|---|---|---|---|---|---|---|
| **0.50** | **`to_human` 0.1 (chosen)** | 86.8% | 1.32% | 0 | 4 | **Rs 2,046** | Yes |
| 0.45 | `to_human` 0.1 | 88.6% | 1.99% | 0 | 6 | Rs 2,076 | Yes |
| 0.55 | `to_human` 0.1 | 84.5% | 1.01% | 0 | 2 | Rs 2,200 | Yes |
| 0.60 | `to_human` 0.1 | 81.8% | 0.70% | 0 | 2 | Rs 2,411 | Yes |
| 0.55 | `to_fraud` 0.3 (the first setting's rule) | 86.8% | 1.32% | 1 | 3 | Rs 2,998 | Yes |
| 0.50 | none | 88.1% | 1.46% | 2 | 4 | Rs 3,853 | Yes, at the fraud limit |
| 0.70 | none | 75.7% | 0.63% | 1 | 2 | Rs 4,063 | Yes |
| 0.40 | none | 92.1% | 2.90% | **5** | **11** | Rs 6,777 | No |
| 0.80 | none | **65.8%** | 0.29% | 0 | 2 | Rs 4,179 | No |

## 6. The grid: how the setup was chosen

Sources: `results/val/grid/models.csv`; `context/baseline/baseline_grid.md`.

- **94 models**, each scored at 126 operating points (11,844 points). The grid's pass or fail agrees with the client's `verdicts()` on every point.
- **All 94** pass the bank's five terms on validation at their own cheapest point.
- **Field A fraud filter:** how many models survive at each limit.

  | At most this many misses (of 90) | Models kept |
  |---|---|
  | 1 (the bank's rate) | 0 |
  | 2 | 1 |
  | **3 (the rule since DEC-014)** | **7** |
  | 5 (the rule in run 1) | 23 |

- **The choice:** among the survivors, the simplest setup within Rs 200 of the cheapest. That is the DEC-014 baseline, Rs 103 more than the closest alternative, which needs a second vectorizer.

| Alternative not chosen | Validation cost | Field A fraud missed | Why not |
|---|---|---|---|
| Word 1-grams + char 2–5-grams, C = 3 | Rs 1,943 | 3 | Second vectorizer for a gain inside the noise (about 5 misroutes) |
| Word 1–2-grams + char 2–5-grams, C = 80 | Rs 1,659 | 16 | Fails on field A; 10 of 100 out-of-scope |
| Balanced class weights (12 setups) | Rs 1,823 to Rs 1,949 | 9 to 13 | Fails on field A |
| Sigmoid calibration of the pick | Rs 2,408 | 8 | Fails on field A |
| Lemmatized word 1–2 + char 3–5, C = 5 | Rs 1,954 | 5 | 8 of 100 out-of-scope |
| First setting at its own cheapest point (0.45, `to_human` 0.1) | Rs 2,385 | 4 | 2.05% misroutes, 10 of 100 out-of-scope |

---

## 7. Confusion matrices

Rows are the true queue; columns are the decision. **Bold** is a correct auto-route, `·` is zero, and HUMAN is a hand-over. Every matrix is written by `python src/confusion.py`, which checks its counts against the client's `metrics()`.

### 7.1 DEC-014 baseline: training (n = 8,003)

Source: `results/train/baseline_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **606** | · | · | · | · | · | · | 33 | 639 |
| CARDS | · | **1,866** | 1 | · | 1 | · | · | 44 | 1,912 |
| CHARGES | 1 | 2 | **1,983** | 3 | 1 | · | 2 | 56 | 2,048 |
| TRANSFERS | · | 2 | 3 | **1,095** | 2 | · | · | 25 | 1,127 |
| TOPUPS | · | · | · | 1 | **924** | · | · | 26 | 951 |
| ACCOUNT | · | · | · | · | · | **787** | · | 24 | 811 |
| CASH | · | · | · | · | · | · | **472** | 43 | 515 |
| **Total** | 607 | 1,870 | 1,987 | 1,099 | 928 | 787 | 474 | 251 | 8,003 |

### 7.2 DEC-014 baseline: validation (n = 2,100)

Source: `results/val/baseline_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **132** | · | · | · | · | · | · | 28 | 160 |
| CARDS | · | **445** | 1 | · | 2 | · | · | 30 | 478 |
| CHARGES | · | 2 | **469** | 1 | · | · | 1 | 39 | 512 |
| TRANSFERS | · | · | 2 | **255** | 1 | · | · | 24 | 282 |
| TOPUPS | · | 1 | · | 1 | **209** | · | · | 26 | 237 |
| ACCOUNT | 1 | · | · | 1 | 1 | **184** | · | 15 | 202 |
| CASH | 2 | 1 | 1 | 1 | · | · | **104** | 20 | 129 |
| OUT_OF_SCOPE | 1 | · | 1 | · | · | 2 | · | 96 | 100 |
| **Total** | 136 | 449 | 474 | 259 | 213 | 186 | 105 | 278 | 2,100 |

### 7.3 DEC-014 baseline: field A (n = 360)

Source: `results/field/a_baseline_confusion.csv`. Field A has no TOPUPS, CASH or out-of-scope messages.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **35** | 1 | · | 1 | · | 1 | · | 52 | 90 |
| CARDS | · | **118** | · | 1 | · | 3 | · | 58 | 180 |
| CHARGES | · | · | **15** | · | · | · | · | 15 | 30 |
| TRANSFERS | · | · | · | **13** | · | · | · | 17 | 30 |
| ACCOUNT | 1 | 1 | · | 3 | 1 | · | · | 24 | 30 |
| **Total** | 36 | 120 | 15 | 18 | 1 | 4 | 0 | 166 | 360 |

None of the 30 ACCOUNT messages is routed correctly: 24 go to a person and 6 to a wrong queue.

### 7.3b DEC-014 baseline: field B (n = 43)

Source: `results/field/b_baseline_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | · | 1 | · | · | · | · | · | 4 | 5 |
| CARDS | · | **4** | · | · | · | · | · | · | 4 |
| CHARGES | · | · | · | · | · | · | · | 3 | 3 |
| TRANSFERS | · | · | · | **3** | 1 | · | · | 7 | 11 |
| TOPUPS | · | · | · | · | · | · | · | 3 | 3 |
| ACCOUNT | · | · | · | · | · | **2** | · | 7 | 9 |
| CASH | · | · | · | · | · | · | **1** | 2 | 3 |
| OUT_OF_SCOPE | · | · | · | · | · | · | · | 5 | 5 |
| **Total** | 0 | 5 | 0 | 3 | 1 | 2 | 1 | 31 | 43 |

### 7.4 First setting, DEC-007: validation (n = 2,100)

Source: `results/val/baseline_confusion.csv` at `7b03258`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **147** | · | · | · | · | · | · | 13 | 160 |
| CARDS | · | **436** | 2 | · | 1 | · | · | 39 | 478 |
| CHARGES | 3 | 3 | **449** | 2 | · | · | 1 | 54 | 512 |
| TRANSFERS | · | · | 1 | **227** | · | · | · | 54 | 282 |
| TOPUPS | · | 1 | · | 1 | **200** | · | · | 35 | 237 |
| ACCOUNT | · | · | · | · | · | **170** | · | 32 | 202 |
| CASH | 2 | · | · | · | · | · | **94** | 33 | 129 |
| OUT_OF_SCOPE | 1 | · | · | · | · | 4 | · | 95 | 100 |
| **Total** | 153 | 440 | 452 | 230 | 201 | 174 | 95 | 355 | 2,100 |

### 7.5 First setting, DEC-007: field A (n = 360)

Source: `results/field/a_baseline_confusion.csv` at `7b03258`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **38** | 1 | 1 | 3 | · | · | · | 47 | 90 |
| CARDS | · | **94** | · | 3 | 1 | · | · | 82 | 180 |
| CHARGES | · | 1 | **11** | · | · | · | · | 18 | 30 |
| TRANSFERS | · | · | · | **8** | · | · | · | 22 | 30 |
| ACCOUNT | · | 1 | · | 3 | 1 | · | · | 25 | 30 |
| **Total** | 38 | 97 | 12 | 17 | 2 | 0 | 0 | 194 | 360 |

### 7.6 Keyword router: training (n = 8,003)

Source: `results/train/keyword_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **242** | 110 | 28 | 1 | · | · | 70 | 188 | 639 |
| CARDS | 8 | **1,420** | 25 | 61 | 115 | 3 | 18 | 262 | 1,912 |
| CHARGES | 5 | 128 | **853** | 247 | 89 | · | 243 | 483 | 2,048 |
| TRANSFERS | · | 3 | 2 | **861** | 21 | 1 | 6 | 233 | 1,127 |
| TOPUPS | · | 16 | 1 | 20 | **635** | 8 | 98 | 173 | 951 |
| ACCOUNT | 2 | 43 | · | 4 | 1 | **327** | 2 | 432 | 811 |
| CASH | 1 | 36 | 1 | 5 | · | · | **438** | 34 | 515 |
| **Total** | 258 | 1,756 | 910 | 1,199 | 861 | 339 | 875 | 1,805 | 8,003 |

### 7.7 Keyword router: validation (n = 2,100)

Source: `results/val/keyword_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **59** | 21 | 13 | 2 | · | · | 28 | 37 | 160 |
| CARDS | · | **357** | 6 | 19 | 22 | 1 | 7 | 66 | 478 |
| CHARGES | · | 37 | **231** | 54 | 16 | · | 56 | 118 | 512 |
| TRANSFERS | · | 3 | 1 | **207** | 2 | · | 3 | 66 | 282 |
| TOPUPS | · | 7 | 1 | 5 | **165** | 1 | 20 | 38 | 237 |
| ACCOUNT | 1 | 10 | · | 2 | · | **91** | 1 | 97 | 202 |
| CASH | · | 7 | 2 | 3 | · | · | **109** | 8 | 129 |
| OUT_OF_SCOPE | · | 1 | · | · | · | · | 1 | 98 | 100 |
| **Total** | 60 | 443 | 254 | 292 | 205 | 93 | 225 | 528 | 2,100 |

### 7.8 Keyword router: field A (n = 360)

Source: `results/field/a_keyword_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **22** | 23 | 3 | · | · | · | · | 42 | 90 |
| CARDS | · | **166** | · | 2 | · | · | · | 12 | 180 |
| CHARGES | · | 1 | **29** | · | · | · | · | · | 30 |
| TRANSFERS | · | · | · | **14** | · | · | · | 16 | 30 |
| ACCOUNT | 1 | · | · | · | · | · | · | 29 | 30 |
| **Total** | 23 | 190 | 32 | 16 | 0 | 0 | 0 | 99 | 360 |

---

### 7.9 Keyword router: field B (n = 43)

Source: `results/field/b_keyword_confusion.csv`.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | · | · | 1 | · | · | · | 1 | 3 | 5 |
| CARDS | · | **4** | · | · | · | · | · | · | 4 |
| CHARGES | · | 1 | **1** | · | · | · | · | 1 | 3 |
| TRANSFERS | · | 1 | 1 | **3** | · | · | · | 6 | 11 |
| TOPUPS | · | 1 | · | · | **1** | · | 1 | · | 3 |
| ACCOUNT | · | · | · | · | · | **1** | · | 8 | 9 |
| CASH | · | · | · | · | · | · | **2** | 1 | 3 |
| OUT_OF_SCOPE | · | · | · | · | · | · | · | 5 | 5 |
| **Total** | 0 | 7 | 3 | 3 | 1 | 1 | 4 | 24 | 43 |

---

## 8. Not measured yet

| Metric | Why not | When |
|---|---|---|
| Neural ensemble on the frozen test | It was merged after the `v1-freeze` run at `7925890`; no neural frozen-test result exists | At the next authorized frozen-test run |
| Field sample B label resolution | Thirteen disagreements are recorded; how they were settled is not documented | Record the resolution process |
| Error bars | Baseline and grid results use one split and seed; the neural ensemble averages seeds 42 and 43, but there is no repeated-split uncertainty estimate. Setups within about Rs 100 per 1,000 of each other are tied, and 4 or 5 of 100 out-of-scope on validation is consistent with about 5 to 30 of 300 on the frozen test | — |

## 9. Reproduce

```
python src/keyword_router.py      # keyword router: validation and field A
python src/baseline.py            # DEC-014 baseline: model, validation and field A
python src/sweep.py               # 98 operating points on validation
python src/chart.py               # results/val/tradeoff.png
python src/confusion.py           # confusion matrices, validation, field A and field B
python src/field_b.py             # DEC-014 baseline on field sample B, with the saved model
python src/train_metrics.py       # training-set scores and fit (results/train/)
python src/confusion.py --gold data/splits/train.csv --pred results/train/baseline.csv
python src/confusion.py --gold data/splits/train.csv --pred results/train/keyword.csv
```
