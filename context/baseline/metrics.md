# Metrics: every measure in the project, in one place

Every metric used to judge the triage system, gathered for review:

- what the **bank** sets, in `client/accept.py`;
- what the **PRD** proposes, in `docs/PRD.md`;
- what the **code actually checks**, in `src/sweep.py` and `src/grid.py`;
- **everything else** we measure or are required to report.

State as of Fri 11 Dec 2026, including the PR #35 neural merge. Numbers come from the files named next to them. The current all-model comparison, including the selected neural ensemble and its Field A/B results, is in `context/final_metrics.md`; the detailed tables below retain the baseline study and its historical comparisons.

---

## 1. The basic counts

Every term is built from a handful of counts that the client's `metrics()` function (`client/accept.py`) computes for one labelled file and one predictions file. A prediction is one of the seven queues or **HUMAN**.

| Count | Definition in `metrics()` | Notes |
|---|---|---|
| `n` | All messages in the file | 2,100 on validation, 360 on field A, 3,380 on the frozen test |
| `auto` | Messages **not** sent to HUMAN | The system made a routing decision |
| `mis` | Auto-routed messages whose queue ≠ the true label | An out-of-scope message sent to any queue counts here, because its true label is `OUT_OF_SCOPE`. A fraud message sent to a wrong queue also counts here |
| `fraud` | Messages whose true queue is FRAUD | 160 on validation, 90 on field A, 240 on the frozen test |
| `fraud_missed` | Fraud messages sent to a queue other than FRAUD **or HUMAN** | Sending fraud to a person is safe and does not count |
| `oos` | Messages whose true label is `OUT_OF_SCOPE` | 100 on validation, 0 on field A, 300 on the frozen test |
| `oos_auto` | Out-of-scope messages **not** sent to HUMAN | Any queue counts, FRAUD included |
| `humans` | `n − auto` | Messages a person reads |

---

## 2. The bank's cost model

Set in `client/accept.py`. The figures are illustrative ("agreed with the bank's operations lead").

| Event | Cost | Constant |
|---|---|---|
| Correct auto-route | Rs 0 | — |
| Message handed to a person | Rs 12 | `COST_HUMAN` |
| Misroute (an agent re-routes it) | Rs 40 | `COST_MISROUTE` |
| Fraud message in a non-fraud queue | Rs 2,000 **extra** (so Rs 2,040 in total, because it is also a misroute) | `COST_FRAUD_MISSED` |

**Formula:**

```
cost per 1,000 = (mis × 40 + humans × 12 + fraud_missed × 2,000) ÷ n × 1,000
```

**Today's cost:** a person reads everything, so Rs 12 × 1,000 = **Rs 12,000 per 1,000**. This is the `MAX_COST_PER_1000` limit.

**What one extra error moves the cost by** (derived from the formula):

| One more… | Validation (n = 2,100) | Field A (n = 360) | Frozen test (n = 3,380) |
|---|---|---|---|
| hand-over | + Rs 5.7 | + Rs 33 | + Rs 3.6 |
| misroute | + Rs 19 | + Rs 111 | + Rs 11.8 |
| fraud message in a wrong queue | **+ Rs 971** | **+ Rs 5,667** | **+ Rs 604** |

**Break-even points** (the PRD's arithmetic from these constants):

- Hand over rather than auto-route whenever the system is more than **30%** likely to be wrong (12 ÷ 40).
- If the wrong answer could be fraud, hand over unless the system is more than about **99.4%** sure: the break-even risk is 0.6% (12 ÷ 2,040). This is why the fraud rule exists.

---

## 3. The bank's five acceptance terms

Set in `client/accept.py` (`verdicts()`). **They are judged on the frozen test.** On any other file, the scorer prints that they "are a guide". A system is accepted only if **all five** pass.

| # | Term | Measured as | Limit (constant) | Frozen test (n = 3,380) |
|---|---|---|---|---|
| T1 | Fraud messages auto-routed to a wrong queue | `fraud_missed ÷ fraud` | ≤ 4/240 = 1.67% (`MAX_FRAUD_MISSED_RATE`) | at most **4 of 240** |
| T2 | Out-of-scope messages auto-routed | `oos_auto ÷ oos` | ≤ 30/300 = 10% (`MAX_OOS_AUTO_RATE`) | at most **30 of 300** |
| T3 | Misroutes among auto-routed messages | `mis ÷ auto` | ≤ 3% (`MAX_MISROUTE_AMONG_AUTO`) | ≤ 3% |
| T4 | Messages auto-routed | `auto ÷ n` | ≥ 70% (`MIN_AUTO_SHARE`) | ≥ 70% |
| T5 | Cost per 1,000 messages | formula in section 2 | **below** Rs 12,000 (`MAX_COST_PER_1000`) | < Rs 12,000 |

**How the scorer applies the limits to other files.** T1 and T2 are rates, so the scorer scales them to the file's own counts and rounds **down**. Where a file has no fraud or no out-of-scope messages, that term is shown as `n/a` and left out of the overall pass.

| Term | Validation (2,100) | Field A (360) | Field B (43) |
|---|---|---|---|
| T1 fraud | at most **2 of 160** | at most **1 of 90** | at most **0 of 5** |
| T2 out-of-scope | at most **10 of 100** | **n/a** (no out-of-scope messages) | at most **0 of 5** |
| T3 misroutes | ≤ 3% | ≤ 3% | ≤ 3% |
| T4 auto-routed | ≥ 70% | ≥ 70% | ≥ 70% |
| T5 cost | < Rs 12,000 | < Rs 12,000 | < Rs 12,000 |

**Things to know about the terms:**

- **T2 counts twice.** An out-of-scope message sent to a queue raises T2 and also counts as a misroute in T3 and T5.
- **T1 counts in three places.** A fraud miss raises T1 and is also a misroute in T3, and costs Rs 2,040 in T5.
- **"Send everything to a person" fails T4 and T5.** Its cost is exactly Rs 12,000, and the term says *below*.
- **The frozen test's mix differs from validation:** 8.9% out-of-scope against 4.8%, and 7.1% fraud against 7.6%.

---

## 4. The PRD's metrics

From `docs/PRD.md`. These are the team's own proposals, not client requirements.

### 4.1 Success targets on validation: stricter than the bank's limits

`docs/PRD.md`, "Success measures". The reason given: the limits are judged once on a frozen test with a different mix, and a pass by a hair could be luck.

| Term | Bank's limit, scaled to validation | **PRD target on validation** |
|---|---|---|
| T1 fraud | ≤ 2 of 160 | **≤ 2 of 160** (1.25%) |
| T2 out-of-scope | ≤ 10 of 100 | **≤ 8 of 100** |
| T3 misroutes | ≤ 3% | **≤ 2.5%** |
| T4 auto-routed | ≥ 70% | **≥ 72.5%** |
| T5 cost | < Rs 12,000 | **≤ Rs 10,000** |

### 4.2 "Evidence that would change the decision": the PRD's refusal rules

`docs/PRD.md:88–92`. These are **looser** than the PRD's own targets in 4.1.

| # | Rule | Set |
|---|---|---|
| E1 | Refuse to ship if **more than 2 of 160** validation fraud messages go to a non-fraud queue, **or more field A fraud misses than the DEC-014 setup's 3 of 90** (relative; until 11 Dec it read "more than 3%", that is more than 2). Against the bank's own rate (1 of 90) every model fails, and that is reported as a limitation | Validation and field A |
| E2 | Refuse to ship if **more than 10%** of out-of-scope messages are auto-routed on validation | Validation |
| E3 | Don't claim the client's third claim if misroutes among auto-routed on field B are **more than double** the validation rate ("a warning, not proof" with 43 messages) | Field B |

### 4.3 Guardrails: behaviour, not numbers

`docs/PRD.md`, "Guardrails".

| Condition | Required behaviour | Status |
|---|---|---|
| Empty or whitespace-only message | HUMAN | Implemented by `src/predict.py`; covered by `tests/test_predict.py` |
| Not about banking | HUMAN, because the top queue falls below the threshold | Measured through T2 |
| Top queue probability below the threshold | HUMAN | Implemented in `route_row` and `route()` |
| P(FRAUD) at least 0.1 while the top queue is not FRAUD | HUMAN, never a non-fraud queue | Implemented: `to_human` at 0.1 in `src/settings.py` since DEC-014 (was `to_fraud` at 0.3, sending to FRAUD) |
| Nonsense such as `asdfgh` | HUMAN | Covered by `tests/test_predict.py` |
| Saved model missing | Stop with a message; never guess | Implemented by `load_bundle()` in `src/predict.py` |

---

## 5. What the code actually checks

### 5.1 The scorer: `client/accept.py`

| Command | Measures | Output |
|---|---|---|
| `score` | Counts, cost and the five verdicts on any labelled file | `results/val/*.json`, `results/field/*.json` |
| `test` | The same on the frozen test, after checking its SHA-256. Logs every run with the commit and whether the tree was clean | `results/final/*.json`, `results/test_runs.log` |
| `leaks` | Validation texts found in training (must be 0); field A and field B texts in training (must be 0); repeated texts in training (reported); training texts also in the frozen test (reported) | Console; saved in `results/leak_check_output.txt` |
| `agree` | Field B agreement between the two labellers: percent agreement and **Cohen's kappa** | Console |

### 5.2 Choosing an operating point: `src/sweep.py` and `src/grid.py`

Both route validation at every combination of threshold and fraud rule, score each with the client's `metrics()`, and mark it as passing only if it meets **the bank's five limits scaled to validation** (not the PRD's stricter targets).

| | `src/sweep.py` (baseline) | `src/grid.py` (94 models) |
|---|---|---|
| Thresholds | 0.30 to 0.95, step 0.05 (14) | 0.10 to 0.95, step 0.05 (18) |
| Fraud rules | `none`; `to_fraud` 0.2, 0.3, 0.4; `to_human` 0.1, 0.2, 0.3 (7) | Same 7 |
| Points per model | 98 | 126 |
| Pass rule | All five bank limits on validation | Same (`passes()`). Cross-checked against the client's `verdicts()` on all 11,844 points: 0 disagreements |
| Picks | The cheapest passing point | The cheapest passing point per model |
| Out-of-scope class | — | In the 12 `intent_oos` runs: HUMAN whenever P(`OUT_OF_SCOPE`) beats the top queue |

### 5.3 Choosing a model: `src/grid.py`

| Rule | Value | Where |
|---|---|---|
| Must pass all five terms on validation | at its own cheapest point | `score_model`, `passes()` |
| **Field A reject rule:** fraud messages sent to a wrong queue on field A, at the model's validation point | **at most 3 of 90** (DEC-014: the best any run-1 model reached; run 1 used 5, the DEC-007 setting's result) | `FIELD_A_MAX_FRAUD_MISSED`, `src/grid.py:58` |
| Ranking | Validation cost per 1,000 | `pick_best` |
| Tie band | Within **Rs 200** per 1,000 of the cheapest counts as tied | `TIE_BAND` |
| Tie-break | Simplest: no lemma, fewer feature types, smaller C, no out-of-scope class, no class weights, no calibration | `simplicity()` |

### 5.4 Data checks: `src/data.py` and `client/build_data.py`

| Check | Must be |
|---|---|
| Intents with no queue, or duplicated in the map | 0 |
| Train and validation text overlap after normalising | 0 |
| `oos_val.csv` | exactly 100 rows, all `OUT_OF_SCOPE`, none empty |
| `oos_val` overlap with Banking77 validation | 0 |
| Raw downloads, `frozen_test.csv` and `field_a.csv` | match the client's SHA-256 |

---

## 6. Every other metric we measure or must report

| Metric | What it is | Where it comes from | Why it is there | Current value |
|---|---|---|---|---|
| **Intent accuracy** | Predicted intent = true intent, on the 2,000 Banking77 validation rows (out-of-scope excluded) | Step 6 of `src/baseline.py`; refits in `context/baseline/grid_run_1.md` | **Client's claim 2:** "a vendor quoted 93% on the 77 intents". Not the bank's metric and not used for ranking | Baseline 88.2%, pick 89.2%, best 90.1%. **None reaches 93%** |
| **Training intent accuracy** | Predicted intent = true intent on the rows each grid model was fitted on (training, plus the out-of-scope training rows in the 12 `intent_oos` runs) | `train_intent_acc` in `results/val/grid/models.csv`, from `fit_one` in `src/grid.py`; beside it, `val_intent_acc` (the Banking77 part of validation, as above) | Shows how closely each setup fits its training data. Reported only, never used to rank | All 94 models: 96.6% to 100% (median 99.75%), against 87.1% to 90.85% on validation. Pick 98.4% (validation 89.25%); closest alternative 98.94% (90.0%); baseline setup 99.91% (88.25%); validation-cheapest 100% (90.1%). 29 models reach at least 99.9%. Raising C pushes training accuracy from 98.8% (C = 3) to 99.95% (C = 80) on average, while validation stays at 89.4% to 89.8% |
| **Keyword router misroute rate** | T3 for the bank's own router | `results/val/keyword.json` | **Client's claim 1:** "about one message in five lands in the wrong queue" | 22.5% on validation: **supports the claim** |
| **Field A automation against validation** | T4 on field A compared with T4 on validation | `results/field/a_*.json`, `results/val/grid/models.csv` | **Client's claim 3:** "our customers write the same way as your data" | About 54% on field A against 83–87% on validation: **evidence against the claim** |
| **Field B agreement** | Percent agreement and Cohen's kappa between `label_1` and `label_2` | `accept.py agree` | Requirement R6: the agreement figure goes in the README | 30 of 43 (70%), kappa 0.64 |
| **Field B misroutes against validation** | Misroutes among auto-routed on B, divided by the same on validation | PRD rule E3 | Tests claim 3 on real writing | 16.7% (2 of 12) against 1.32%: 12.7 times, so **E3 is triggered** |
| **Train and validation loss per epoch** | Cross-entropy for the neural model | Merged `src/neural.py`; training log and curve under `results/val/neural/` | Requirement R3, with a stopping rule written before training | Measured for the selected ensemble; see DEC-016 and `context/Neural/README.md` |
| **Frozen-test runs on record** | Lines in `results/test_runs.log` | `accept.py test` | Many runs, or runs before Thu 10 Dec, signal tuning on the test | 2 (one per system, 11 Dec) |
| **Passing points per model** | How many of the 126 points pass all five terms | `n_pass` in `results/val/grid/models.csv` | Separates a robust model from one that passes at a single point | In `models.csv`; the DEC-014 baseline sweep: 43 of 98 |
| **Margin to each limit** | Distance between a result and its limit | `context/baseline/grid_run_1.md` | A pass by a hair can be luck | Pick: fraud 0 against 2, out-of-scope 4 against 10, misroutes 1.3% against 3%, auto 86.8% against 70% |
| **Out-of-scope interval** | A likely range for the true out-of-scope leak rate, given the count on 100 messages | `context/baseline/grid_run_1.md` section 2.2 | 100 messages is coarse | 4 of 100 ≈ 1.6% to 9.8%, so 5 to 30 of 300 on the frozen test |
| **Proposed out-of-scope margin rule** | At most 4 of 100 on validation (3 for real margin) | `context/baseline/grid_run_1.md` | Keeps the frozen-test risk at or under the limit | A proposal; not in code |
| **Mean confidence** | Average top-queue probability on each set | `context/baseline/grid_run_1.md` finding 3 | A model that becomes unsure on unfamiliar text hands over instead of misrouting | Pick: 0.81 on validation, 0.57 on field A, 0.31 on out-of-scope |
| **Cost breakdown** | Cost split into misroutes, hand-overs and fraud misses | Formula in section 2 | Shows what drives the cost | Pick on field A: fraud misses Rs 6,000 of Rs 8,512 (70%) |
| **Features, training time** | `n_features`, `seconds` per model | `results/val/grid/models.csv` | Simplicity and practicality | Pick: 18,966 features |
| **Repeated texts and frozen overlap** | Duplicates inside training; training texts also in the frozen test | `accept.py leaks` | Data audit; reported as a limitation (DEC-001) | 19 training texts also appear in the frozen test |

---

## 7. Every system against every bar

On **validation** (2,100 messages):

| System | T1 fraud (of 160) | T2 out-of-scope (of 100) | T3 misroutes | T4 auto-routed | T5 cost per 1,000 | Bank's 5 terms | PRD targets |
|---|---|---|---|---|---|---|---|
| Everything to a person | 0 | 0 | — | 0% | Rs 12,000 | **Fail** (T4, T5) | Fail |
| Keyword router | **64** | 2 | **22.5%** | 74.9% | **Rs 70,693** | **Fail** (T1, T3, T5) | Fail |
| First setting, DEC-007 (word 1–2, C = 10, 0.55, `to_fraud` 0.3) | 0 | 5 | 1.3% | 83.1% | Rs 2,448 | Pass | Pass |
| **Baseline since DEC-014: the grid pick** (char 2–5, C = 5, 0.50, `to_human` 0.1) | 0 | 4 | 1.3% | 86.8% | Rs 2,046 | Pass | Pass |
| **Neural ensemble, DEC-016** (two networks plus 25% TF-IDF blend; threshold 0.625) | 0 | 5 | 1.65% | 89.2% | Rs 1,881.90 | Pass | Pass |
| Closest alternative (word 1 + char 2–5, C = 3) | 0 | 4 | 0.8% | 86.2% | Rs 1,943 | Pass | Pass |
| Validation-cheapest (word 1–2 + char 2–5, C = 80) | 0 | **10** | 1.8% | 91.6% | Rs 1,659 | Pass, at the T2 limit | **Fail** (T2 above 8) |

On **field sample A** (360 messages, 90 fraud, no out-of-scope):

| System | T1 fraud (of 90) | T3 misroutes | T4 auto-routed | T5 cost per 1,000 | Bank's terms (T1: ≤ 1 of 90) | PRD E1 (≤ 3, relative, DEC-014) | Grid rule (≤ 3 since DEC-014; was ≤ 5) |
|---|---|---|---|---|---|---|---|
| Keyword router | **26** | 11.5% | 72.5% | Rs 151,078 | Fail (T1, T3, T5) | Fail | Fail |
| First setting, DEC-007 | **5** | 9.0% | 46.1% | Rs 35,911 | **Fail** (T1, T3, T4, T5) | **Fail** | **Rejected** (passed the old ≤ 5) |
| **Baseline since DEC-014: grid pick** | **3** | 6.7% | 53.9% | Rs 23,644 | **Fail** (T1, T3, T4, T5) | Pass | Pass |
| Neural ensemble, DEC-016 | 0 | **6.97%** | **67.8%** | Rs 5,755.56 | **Fail** (T3, T4) | Pass | Pass |
| Closest alternative | 3 | 5.9% | 52.2% | Rs 23,622 | Fail (all four) | Pass | Pass |
| Validation-cheapest | **16** | 14.1% | 68.9% | Rs 96,511 | Fail (all four) | Fail | **Rejected** |

**Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

**Best any of the 94 grid models reaches on field A:** 2 fraud misses (bank limit 1), 5.9% misroutes (limit 3%), Rs 18,822 (limit Rs 12,000). 15 models reach 70% auto-routed, and every one of them misses 10 to 20 fraud messages.

On **field sample B** (43 messages, 5 fraud, 5 out-of-scope), the saved DEC-014 model and the selected neural ensemble have both been scored (`results/field/b_baseline.json`, `results/field/b_neural.json`). The neural model was not part of the `v1-freeze` run.

| System | T1 fraud (of 5) | T2 out-of-scope (of 5) | T3 misroutes | T4 auto-routed | T5 cost per 1,000 | Bank's terms |
|---|---|---|---|---|---|---|
| Keyword router | **2** | 0 | **36.8%** (7 of 19) | **44.2%** (19 of 43) | **Rs 106,233** | **Fail** (T1, T3, T4, T5) |
| **Baseline since DEC-014** | **1** | 0 | **16.7%** (2 of 12) | **27.9%** (12 of 43) | **Rs 57,023** | **Fail** (T1, T3, T4, T5) |
| Neural ensemble (DEC-016) | **1** | 0 | **12.5%** (2 of 16) | **37.2%** (16 of 43) | **Rs 55,906.98** | **Fail** (T1, T3, T4, T5) |

The one fraud miss is Rs 46,512 of the Rs 57,023; without it the cost would be Rs 10,512. With 43 messages one error moves T5 by Rs 930 (misroute), Rs 279 (hand-over) or Rs 47,442 (a fraud message in a wrong queue, with its misroute).

On the **frozen test** (3,380 messages, 240 fraud, 300 out-of-scope), run once per system:

| System | T1 fraud (of 240) | T2 out-of-scope (of 300) | T3 misroutes | T4 auto-routed | T5 cost per 1,000 | Bank's terms |
|---|---|---|---|---|---|---|
| Keyword router | **84** | 9 | **22.6%** (547 of 2,418) | 71.5% (2,418) | **Rs 59,593** | **Fail** (T1, T3, T5) |
| **Baseline since DEC-014** | **0** | 22 | 1.6% (45 of 2,809) | 83.1% (2,809) | Rs 2,560 | **Pass** |

Both runs were made on Fri 11 Dec at 11:41 IST at commit `7925890`. The log marks them "dirty" because Git held old Windows line endings for `data/frozen_test.csv` in its cache; the file matched the committed bytes. The local `v1-freeze` tag points to `7925890`; remote publication could not be verified from this checkout. Source: `results/final/{keyword,baseline}.json`. The neural ensemble was merged afterward and has validation and Field A/B results, but no frozen-test result.

### Confusion matrices

Each table crosses the true queue (rows) with the routing decision (columns). `python src/confusion.py` regenerates them from the saved per-message predictions, set against the gold `queue` column. It writes `results/val/{keyword,baseline}_confusion.{csv,png}` `results/field/a_{keyword,baseline}_confusion.{csv,png}` and `results/field/b_{keyword,baseline}_confusion.{csv,png}`, and stops if its counts differ from `metrics()`. **Bold** marks a correct auto-route, `·` is zero, and the HUMAN column is the hand-overs. In every table, `auto`, `mis`, `fraud_missed` and `oos_auto` match the scorer's JSON for that file exactly.

How to read the bank's terms off a table:

- **T1** is the FRAUD row outside the FRAUD and HUMAN columns.
- **T2** is the OUT_OF_SCOPE row outside HUMAN.
- **T3's `mis`** is every off-diagonal cell outside HUMAN.
- **T4's `auto`** is the grand total minus the HUMAN column.

Since DEC-014 the baseline files hold the grid pick, so its matrices are below. The matrices of the first setting (DEC-007) are kept for comparison; they come from the baseline files as committed at `7b03258`. The **other grid models are not shown**: `src/grid.py` saves only aggregate counts per point (`results/val/grid/points.csv`), not per-message predictions.

#### Validation: baseline since DEC-014, the grid pick (n = 2,100)

Source: `results/val/baseline.csv`. auto 1,822, mis 24, fraud_missed 0, oos_auto 4.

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

#### Field A: baseline since DEC-014, the grid pick (n = 360)

Source: `results/field/a_baseline.csv`. auto 194, mis 13, fraud_missed 3, oos_auto 0. Field A has no TOPUPS, CASH or out-of-scope messages, so those rows are left out.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **35** | 1 | · | 1 | · | 1 | · | 52 | 90 |
| CARDS | · | **118** | · | 1 | · | 3 | · | 58 | 180 |
| CHARGES | · | · | **15** | · | · | · | · | 15 | 30 |
| TRANSFERS | · | · | · | **13** | · | · | · | 17 | 30 |
| ACCOUNT | 1 | 1 | · | 3 | 1 | · | · | 24 | 30 |
| **Total** | 36 | 120 | 15 | 18 | 1 | 4 | 0 | 166 | 360 |

#### Field B: baseline since DEC-014 (n = 43)

Source: `results/field/b_baseline.csv`. auto 12, mis 2, fraud_missed 1, oos_auto 0. The two misroutes are B34 (TRANSFERS sent to TOPUPS) and B40 (FRAUD sent to CARDS).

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

#### Field B: keyword router (n = 43)

Source: `results/field/b_keyword.csv`. auto 19, mis 7, fraud_missed 2, oos_auto 0.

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

#### Validation: first setting, DEC-007 (n = 2,100)

Source: `results/val/baseline.csv` at commit `7b03258`. auto 1,745, mis 22, fraud_missed 0, oos_auto 5.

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

#### Validation: keyword router (n = 2,100)

Source: `results/val/keyword.csv`. auto 1,572, mis 353, fraud_missed 64, oos_auto 2.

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

#### Field A: first setting, DEC-007 (n = 360)

Source: `results/field/a_baseline.csv` at commit `7b03258`. auto 166, mis 15, fraud_missed 5, oos_auto 0. Field A has no TOPUPS, CASH or out-of-scope messages, so those rows are left out.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **38** | 1 | 1 | 3 | · | · | · | 47 | 90 |
| CARDS | · | **94** | · | 3 | 1 | · | · | 82 | 180 |
| CHARGES | · | 1 | **11** | · | · | · | · | 18 | 30 |
| TRANSFERS | · | · | · | **8** | · | · | · | 22 | 30 |
| ACCOUNT | · | 1 | · | 3 | 1 | · | · | 25 | 30 |
| **Total** | 38 | 97 | 12 | 17 | 2 | 0 | 0 | 194 | 360 |

#### Field A: keyword router (n = 360)

Source: `results/field/a_keyword.csv`. auto 261, mis 30, fraud_missed 26, oos_auto 0.

| True ↓ / Predicted → | FRAUD | CARDS | CHARGES | TRANSFERS | TOPUPS | ACCOUNT | CASH | HUMAN | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FRAUD | **22** | 23 | 3 | · | · | · | · | 42 | 90 |
| CARDS | · | **166** | · | 2 | · | · | · | 12 | 180 |
| CHARGES | · | 1 | **29** | · | · | · | · | · | 30 |
| TRANSFERS | · | · | · | **14** | · | · | · | 16 | 30 |
| ACCOUNT | 1 | · | · | · | · | · | · | 29 | 30 |
| **Total** | 23 | 190 | 32 | 16 | 0 | 0 | 0 | 99 | 360 |

**What the matrices show:**

- **Grid pick (baseline since DEC-014):**
  - On validation it hands over 278 messages against 355 for the first setting, for 2 more misroutes (24 against 22).
  - `to_human` sends its 28 doubtful fraud messages to HUMAN (the first setting's `to_fraud` sent more to FRAUD), and no fraud message reaches a wrong queue.
  - On field A its 3 fraud misses go to CARDS, TRANSFERS and ACCOUNT, all CLINC150 `freeze_account` messages; still none of the 30 ACCOUNT messages is routed correctly.
- **First setting (DEC-007) on validation:**
  - Its errors are mostly hand-overs, not misroutes: 355 hand-overs against 22 misroutes.
  - Its 13 doubtful fraud messages all go to HUMAN, none to a wrong queue.
  - Six non-fraud messages are sent *to* FRAUD (3 CHARGES, 2 CASH, 1 out-of-scope). Each costs only Rs 40.
- **First setting (DEC-007) on field A:**
  - The 5 fraud misses go to TRANSFERS (3), CARDS (1) and CHARGES (1).
  - Not one of the 30 ACCOUNT messages is routed correctly: 25 go to HUMAN and 5 to wrong queues.
  - More than half of all messages (194 of 360) go to HUMAN, which is why T4 fails.
- **Keyword router:**
  - Fraud leaks into CASH (28), CARDS (21) and CHARGES (13) on validation, and into CARDS (23) on field A.
  - On validation, CHARGES is its weakest queue: 54 of its messages go to TRANSFERS and 56 to CASH.

---

## 8. Where the sources disagree

| # | Conflict | Sources | See |
|---|---|---|---|
| 1 | **Field A fraud limit:** 1 (the bank's rate), 2 (PRD and DEC-007's 3%), 5 (the grid) | `accept.py`, `docs/PRD.md:90`, `docs/DECISIONS.md:77`, `src/grid.py:57` | **Resolved 11 Dec by DEC-014:** relative rule of at most 3 for choosing models (PRD E1 and `src/grid.py:58`); the bank's rate (1 of 90) is reported, and no model meets it |
| 2 | **The PRD's targets and its refusal rules differ.** Since the 11 Dec revision they agree on fraud (2 of 160) but not on out-of-scope (target 8 of 100, refusal 10 of 100) | `docs/PRD.md` "Success measures" against "Evidence that would change the decision" | The PRD now says a target is an aim and a refusal rule is a hard stop |
| 3 | **The code passes a point on the bank's limits, not the PRD's targets.** A setup at 10 of 100 out-of-scope passes the grid but misses the PRD target of 8 | `src/sweep.py`, `src/grid.py` `passes()` against `docs/PRD.md` | Decide whether the grid should enforce the PRD targets, or the proposed at-most-4 rule (`issues.md` C5) |
| 4 | **The grid ranks on cost but does not check the PRD's cost target.** All candidates are far below Rs 6,000 on validation, so it does not matter today | `src/grid.py` against `docs/PRD.md` | No action needed now |
| 5 | **The fraud guardrail's wording assumes `to_fraud`.** The PRD says "FRAUD queue, never a non-fraud queue"; the grid's pick uses `to_human`, which sends fraud-looking messages to HUMAN | `docs/PRD.md` guardrails against the pick | **Resolved 11 Dec:** the PRD guardrail now reads HUMAN under `to_human` (DEC-014) |
| 6 | **Intent accuracy is reported but measures something different.** It is out of 2,000 intents, while every bank term is out of 2,100 routing decisions. Not a bug, but easy to misread | `src/baseline.py` step 6 | State it beside every intent-accuracy figure |

---

## 9. Change log

Every change anywhere in the repo that affects a metric is appended here, newest last. That covers a limit, a target, a definition, how a metric is computed, which data it is measured on, or a reported value. Each entry gives:

- the date;
- what changed, with the old and new value;
- the file and line where it changed;
- which sections of this page were updated to match.

Entries are never edited or deleted; a correction is a new entry.

| Date | What changed (old → new) | Where | Sections of this page updated |
|---|---|---|---|
| Wed 9 Dec 2026 | Page created from `client/accept.py`, `docs/PRD.md`, `src/sweep.py`, `src/grid.py`, `src/data.py` and the result files | — | All |
| Wed 9 Dec 2026 | Baseline result files re-scored from a checkout of `bd643c3`. Commit stamp `69757fe` → `bd643c3`; **every metric value unchanged** | `results/val/baseline.json`, `results/field/a_baseline.json` | None needed (values unchanged) |
| Wed 9 Dec 2026 | DEC-007's evidence references corrected: commit `544836c` → `2525b4a`; result file `results/val/sweep/baseline_t0.55_to_fraud0.30.json` (missing) → `results/val/baseline.json` and `results/val/baseline_sweep.csv`. No values changed | `docs/DECISIONS.md:65`, `:67` | None needed |
| Wed 9 Dec 2026 | Field A's role restated wherever the pick's field A numbers are reported: it rejected 71 of 94 models and filtered the stage 2 seeds, so it is not an independent test of the pick | `context/baseline/data_flow.md`, `context/baseline/grid_run_1.md`, `context/baseline/baseline_grid.md`, `private/baseline_summary.md` | 7 (note under the field A table) |
| Thu 10 Dec 2026 | Confusion matrices added (new reported view; no limit, definition or value changed). Built from the saved predictions for the baseline and the keyword router on validation and field A. Each one's `auto`, `mis`, `fraud_missed` and `oos_auto` match the scorer's JSON | `results/val/{baseline,keyword}.csv`, `results/field/a_{baseline,keyword}.csv` | 7 ("Confusion matrices") |
| Thu 10 Dec 2026 | Confusion matrices now produced by a script instead of by hand: `src/confusion.py` (tested in `tests/test_confusion.py`). Output is identical to the tables above; no value changed | `src/confusion.py`; output in `results/val/*_confusion.*`, `results/field/a_*_confusion.*` | 7 ("Confusion matrices") |
| Fri 11 Dec 2026 | Training intent accuracy added for every grid model (new reported metric; no limit, definition or ranking changed). New columns `train_intent_acc` and `val_intent_acc` in `models.csv`. The 94 models were refitted to fill them in, and every existing column in the file is unchanged. Refitted validation intent accuracy matches the earlier figures (baseline setup 88.25, pick 89.25, alternative 90.0, validation-cheapest 90.1) | `src/grid.py` (`fit_one`, `backfill_accuracy`); `results/val/grid/models.csv`; log in `results/val/grid/run_acc.log` | 6 ("Training intent accuracy") |
| Fri 11 Dec 2026 | Training intent accuracy carried into the other baseline docs (no value, limit or ranking changed). Added as a row in the four-setup comparison tables (original baseline 99.91%, pick 98.4%, alternative 98.94%, validation-cheapest 100%), with the 96.6%–100% range and the C trend. The neural plan now also logs training intent accuracy each epoch and reports it at the stopping epoch, for comparison with the grid | `context/baseline/data_flow.md` (sections 4, 5.3, 7), `grid_run_1.md` (section 3, finding 11), `baseline_grid.md` (sections 6, 9.6), `pipeline_overview.md` (blocks 5, 10), `issues.md`, `baseline_choice.md` (section 3), `neural_plan.md` (sections 5, 7) | 6 (no change; already holds the row) |
| Fri 11 Dec 2026 | **Baseline switched to the grid pick (DEC-014).** Setup word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3 → character 2–5-grams, C = 5, threshold 0.50, `to_human` 0.1. Validation: cost Rs 2,447.62 → Rs 2,045.71; out-of-scope auto-routed 5 → 4 of 100; misroutes 1.26% → 1.32% (22 → 24); auto-routed 83.1% → 86.8%; fraud missed 0 → 0; hand-overs 355 → 278; intent accuracy 88.2% → 89.2%. Field A: fraud missed 5 → 3 of 90; cost Rs 35,911 → Rs 23,644; auto-routed 46.1% → 53.9%; misroutes 9.0% → 6.7%. Sweep: passing points 38 → 43 of 98. Every new value equals the grid's row for this setup in `models.csv` | `src/settings.py:32-43`; `results/val/baseline*.{csv,json,png}`, `results/val/baseline_sweep.csv`, `results/val/tradeoff.png`, `results/field/a_baseline*`; `docs/DECISIONS.md` DEC-014 | 4.3, 7 (both tables, confusion matrices) |
| Fri 11 Dec 2026 | **Field A fraud rule (issue A1).** Grid reject rule 5 → 3 of 90 (`FIELD_A_MAX_FRAUD_MISSED`); PRD refusal rule E1 "more than 3% of 90" (more than 2) → more than the DEC-014 setup's 3 of 90, stated as relative; the bank's rate (1 of 90) is reported, not used to choose. Models kept by the grid rule: 23 → 7; the top two are unchanged | `src/grid.py:58`; `docs/PRD.md:90`; `docs/DECISIONS.md` DEC-014 | 4.2, 5.3, 7 (field A table), 8 (rows 1 and 5) |
| Fri 11 Dec 2026 | **Confidence column (issue C2).** `confidence` in the predictions files was the top queue's probability for every message → the probability of the queue actually chosen (P(FRAUD) after a fraud override; the top queue's probability for HUMAN). Scoring ignores this column, so no term changed. `src/predict.py` now uses the same function | `src/baseline.py` (`chosen_confidence`), `src/predict.py` | None needed (no term changed) |
| Fri 11 Dec 2026 | **Validation size recorded (DEC-008).** No value changed: the decision log now records that validation is 2,100 messages (2,000 Banking77 + 100 out-of-scope), which every metric already used | `docs/DECISIONS.md` DEC-008 | None needed |
| Fri 11 Dec 2026 | **Training-set metrics added** (new reported values; no limit, definition or validation value changed). DEC-014 baseline on `data/splits/train.csv`: 0 of 639 fraud missed, 0.25% misroutes, 96.9% auto-routed, Rs 471 per 1,000; intent accuracy 98.40% and log loss 0.2794 on training against 89.25% and 0.5646 on the Banking77 part of validation. Keyword router on training: 209 of 639 fraud missed, 22.9% misroutes, 77.4% auto-routed, Rs 62,044. All metrics for every system and set gathered in `context/final_metrics.md` | `src/train_metrics.py` (new); `results/train/{baseline,keyword}.{csv,json}`, `results/train/baseline_fit.json`, `results/train/*_confusion.*` | None (collected in `context/final_metrics.md`) |
| Fri 11 Dec 2026 | **Field sample B scored for the first time** (new reported values; no limit, definition, setting or earlier value changed). Saved DEC-014 model, no retraining: 43 messages, 1 of 5 fraud missed, 0 of 5 out-of-scope auto-routed, 2 of 12 misroutes (16.7%), 27.9% auto-routed, Rs 57,023 per 1,000; fails T1, T3, T4, T5. Labeller agreement 30 of 43 (70%), kappa 0.64. **PRD rule E3 and DEC-014's reopen trigger on the misroute rate are met** (16.7% against 1.32% on validation) | `src/field_b.py` (new), `src/settings.py` (`FIELD_B`), `src/confusion.py` (`RUNS`); `data/field_b.csv` from `dev` at `3662c6a`; `results/field/b_baseline*`; `results/leak_check_output.txt`; `README.md`, `docs/DECISIONS.md` DEC-014 | 3 (field B column), 6, 7 (field B table and matrix) |
| Fri 11 Dec 2026 | **Keyword router scored on field sample B** (new reported values only): 2 of 5 fraud missed, 7 of 19 misroutes (36.8%), 44.2% auto-routed, 0 of 5 out-of-scope, Rs 106,233 per 1,000. Validation and field A values unchanged | `src/keyword_router.py`, `src/confusion.py` (`RUNS`); `results/field/b_keyword*` | 7 (field B table and matrix) |
| Fri 11 Dec 2026 | **Page brought into line with the PRD targets revised on 11 Dec** (this page still showed the first ones): fraud ≤ 1 → ≤ 2 of 160, out-of-scope ≤ 7 → ≤ 8 of 100, misroutes ≤ 2% → ≤ 2.5%, auto-routed ≥ 75% → ≥ 72.5%, cost ≤ Rs 6,000 → ≤ Rs 10,000. No system's pass or fail in section 7 changes | `docs/PRD.md` "Success measures" | 4.1, 7, 8 (rows 2 and 3) |
| Fri 11 Dec 2026 | **Frozen test run, once each** (new reported values; no limit, definition or setting changed). Keyword router: 84 of 240 fraud missed, 9 of 300 out-of-scope, 22.6% misroutes, 71.5% auto-routed, Rs 59,593, fails T1, T3, T5. DEC-014 baseline: 0 of 240, 22 of 300, 1.6%, 83.1%, Rs 2,560, passes all five. Run at `7925890`, before any `v1-freeze` tag and before the error-sheet change. **Any later change to either system is made after seeing the test and must be reported so** | `src/final.py`; `results/final/*`; `results/test_runs.log`; `README.md` | 6, 7 |
| Fri 11 Dec 2026 | Baseline result files re-stamped by rerunning `src/baseline.py` on a clean tree: commit `7b03258` → `0516186`. **Every metric value unchanged** | `results/val/baseline.json`, `results/field/a_baseline.json` | None needed |
