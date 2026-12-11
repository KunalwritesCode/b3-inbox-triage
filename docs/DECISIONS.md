# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-000 | Example | Cap message length at 64 tokens | Example | Example |
| DEC-001 | 7 Dec 2026 | Keep repeated messages and prevent split leakage | Data and Evaluation Owner | Pending |
| DEC-007 | 8 Dec 2026 | Baseline operating point: threshold 0.55 with the fraud rule `to_fraud` at 0.3 (DRAFT; superseded by DEC-014) | Product and Field Owner with the Baseline and Operating-Point Owner | Pending |
| DEC-008 | 8 Dec 2026 (written 11 Dec) | Add the 100 out-of-scope messages of `data/oos_val.csv` to validation (2,000 to 2,100 rows) | Data and Evaluation Owner | Pending |
| DEC-009 | 11 Dec 2026 | Neural training and comparison protocol | Neural Model Owner | Pending |
| DEC-010 | 11 Dec 2026 | Defer competing low-probability fraud signals | Neural Model Owner | Pending |
| DEC-011 | 11 Dec 2026 | Send account-lock requests for human review | Neural Model Owner | Pending |
| DEC-012 | 11 Dec 2026 | Retain the lowest-cost qualifying neural workflow | Neural Model Owner | Pending |
| DEC-014 | 11 Dec 2026 | Baseline is the grid's pick: character 2–5-grams, C = 5, threshold 0.50 with `to_human` at 0.1; field A fraud rule for choosing models is relative (at most 3 of 90) | Baseline and Operating-Point Owner | Pending |
| DEC-015 | 11 Dec 2026 | Compare hidden depth and dropout | Neural Model Owner | Pending |
| DEC-016 | 11 Dec 2026 | Select the queue-and-intent ensemble | Neural Model Owner | Pending |

Current review status, 11 Dec: DEC-014 remains open for teammate review. Its field B trigger has been met: 2 of 12 auto-routed messages are misrouted (16.7%) against 1.32% on validation. DEC-016 now records the merged ensemble's lower validation cost and field A/B results; the team has not recorded a follow-up decision replacing or revising DEC-014. See `context/baseline/issues.md` N3 and `context/final_metrics.md`.

Numbering: DEC-002 to DEC-006 were never used. DEC-009 to DEC-012 record the current neural rebuild. DEC-013 remains reserved from the earlier neural work in pull request #19.

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day>, <name>. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it>.

### DEC-001 Keep repeated training messages and prevent split leakage

- **Date and owner:** 7 Dec 2026, Data and Evaluation Owner. **Reviewed by:** Pending teammate review in pull request.
- **P, Partition:** Banking77 training dataset, `data/raw/banking77_train.csv`. Split not yet created. Duplicate analysis is recorded in `results/data_inspection_report.txt`.
- **R, Reference first:** Original training data: 10,003 messages. Normalization rule: lowercase, remove punctuation, collapse repeated spaces and trim leading/trailing spaces.
- **O, One change:** Keep repeated messages in the original dataset, but ensure that normalized duplicates are kept on the same side when the train/validation split is created.
- **V, Verified where we did not tune:** Duplicate analysis in `results/data_inspection_report.txt`, produced by `client/inspect_data.py`: 20 rows belong to repeated message groups, representing 10 unique normalized messages. Conflicting intents: 0. The official leakage check passed: zero train/validation overlaps and zero Field Sample A overlaps. There are 19 training/frozen-test text overlaps, including one label conflict (ACCOUNT vs OUT_OF_SCOPE). This is recorded as a known limitation. Field Sample B agreement checking remains pending because the file has not yet been received.
- **Alternatives eliminated:** Drop all repeated messages (not selected because no conflicting labels were found); merge repeated messages (not selected because it would alter the original dataset); allow repeated messages to appear on both sides of the split (not selected because it could cause data leakage).
- **E, Explain and record:** Keep the original repeated examples because no conflicting labels were found. Prevent the same normalized message from appearing in both training and validation data so that evaluation is not inflated by repeated examples.
- **What would change this decision:** Evidence of conflicting labels, or validation and frozen-test leakage that requires a revised data-handling decision.

## Initial Data Splitting Plan

- **Source dataset:** `data/raw/banking77_train.csv`
- **Total source records:** 10,003 messages.
- **Training set:** 80% of the data.
- **Validation set:** 20% of the data.
- **Random seed:** 42, to make the split reproducible.
- **Splitting approach:** Keep messages with the same normalised text together so that duplicates do not appear in both training and validation sets.
- **Duplicate handling:** Retain repeated messages in the original dataset, as recorded in DEC-001.
- **Data leakage prevention:** Run the supplied leakage check using `client/accept.py` after creating the split.
- **Expected output files:**
  - `data/splits/train.csv`
  - `data/splits/val.csv`

**Status:** Completed and verified. Generated using StratifiedGroupKFold (80/20, seed 42), stratified by queue and grouped by the client acceptance normalisation. Training: 8,003 rows; validation: 2,000 rows. The official leakage check confirmed zero train/validation overlap.

### DEC-007 Baseline operating point: threshold 0.55, fraud rule `to_fraud` at 0.3 (DRAFT until the numbers are rerun on the corrected split and field sample A is scored)

Numbering: `src/keyword_router.py` already cites DEC-006, so this takes DEC-007. Renumber if the number is taken when this is merged.

- **Date and owner:** Tue 8 Dec 2026, Product and Field Owner with the Baseline and Operating-Point Owner. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** validation messages in `data/splits/val.csv` (2,000) plus the 100 messages of `data/oos_val.csv` given ids `oos_val_000` to `oos_val_099`: 2,100 messages, 160 of them fraud and 100 out-of-scope. Without the 100 out-of-scope messages the out-of-scope term cannot be measured (see DEC-008 in the Data Owner's pull request). Baseline trained on `data/splits/train.csv` (8,003 messages), code at commit 2525b4a (`src/baseline.py`, `src/settings.py` and `src/sweep.py` are unchanged from there through bd643c3, the commit stamped in `results/val/baseline.json`).
- **R, Reference first:** the default in `src/settings.py`, threshold 0.50 and no fraud rule: 84.5% auto-routed, 1.4% misroutes, 1 of 160 fraud auto-routed to a wrong queue, 7 of 100 out-of-scope auto-routed, Rs 3,267 per 1,000 (`results/val/baseline_sweep.csv`, row threshold 0.50, rule none).
- **O, One change:** threshold 0.55 and fraud rule `to_fraud` at probability 0.3: 83.1% auto-routed, 1.3% misroutes, 0 of 160 fraud auto-routed to a wrong queue, 5 of 100 out-of-scope auto-routed, Rs 2,448 per 1,000 (`results/val/baseline.json` for this point; every swept point is in `results/val/baseline_sweep.csv`).
- **V, Verified where we did not tune:** field sample A (360 messages, 90 of them fraud) is scored on Wed 9 Dec in `results/field/a_baseline.json`. <fill in the numbers, then remove DRAFT from the title>
- **Alternatives eliminated:**
  1. Threshold 0.40, no rule: 5 of 160 fraud missed, 14 of 100 out-of-scope auto-routed, 2.7% misroutes, Rs 6,910. Fails the fraud and out-of-scope terms.
  2. Threshold 0.80, no rule: only 60.1% auto-routed, which fails the 70% term; Rs 4,851.
  3. Threshold 0.70, no rule: 70.0% auto-routed, no margin over the 70% limit; Rs 3,728.
  4. Threshold 0.45, rule `to_human` at 0.1: cheapest at Rs 2,385, but 2.1% misroutes and 10 of 100 out-of-scope auto-routed, which is exactly the limit and leaves no margin.
  5. Threshold 0.55, no rule: Rs 2,554 with the same 0 of 160 fraud missed; the fraud rule saves Rs 106 per 1,000 and gives the fraud desk the messages it should see.
  (All from `results/val/baseline_sweep.csv`.)
- **E, Explain and record:** the top operating points are within Rs 170 of each other (Rs 2,385 to Rs 2,554), so the choice goes to the point that keeps a margin on all five terms: fraud 0 of 160 against a limit of 2, out-of-scope 5 of 100 against 10, misroutes 1.3% against 3%, auto-routed 83.1% against 70%, cost Rs 2,448 against Rs 12,000. The cost model says to hand a message over once the system is more than 30% likely to be wrong, and almost always when it could be fraud (Rs 2,040 if wrong), which the fraud rule encodes.
- **What would change this decision:** more than 2 of 160 validation fraud messages, or more than 3% of the 90 fraud messages in field sample A, going to a non-fraud queue at this point; more than 10 of 100 out-of-scope messages auto-routed; a different split from the Data Owner; or the PyTorch model beating Rs 2,448 per 1,000 at its own threshold with the same margins.

### DEC-008 Add 100 out-of-scope messages to validation

Written on 11 Dec for a change made on 8 Dec (commit `efc0a4d`). DEC-001's status line ("validation: 2,000 rows") describes the Banking77 part only; read it with this entry.

- **Date and owner:** 8 Dec 2026, Data and Evaluation Owner (entry drafted by the Baseline and Operating-Point Owner from `src/data.py`; the owner confirms it). **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv`, built by `src/data.py`. Training `data/splits/train.csv` (8,003 rows) is unchanged.
- **R, Reference first:** validation of 2,000 Banking77 messages, 0 out-of-scope. The bank's out-of-scope term (at most 30 of 300 auto-routed on the frozen test) cannot be measured on it.
- **O, One change:** append the 100 CLINC150 messages of `data/oos_val.csv`, with ids `oos_val_0001` to `oos_val_0100`, queue `OUT_OF_SCOPE` and category `out_of_scope` (`add_oos_to_validation()` in `src/data.py`). Validation becomes 2,100 rows: 160 fraud, 100 out-of-scope (4.8%, against 8.9% in the frozen test, 300 of 3,380).
- **V, Verified:** `src/data.py` refuses the file unless it has exactly 100 rows, all `OUT_OF_SCOPE`, none matching a Banking77 validation message after normalisation. `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`: 0 validation rows in training, 0 field A rows in training. The three out-of-scope sets (`oos_train`, `oos_val`, the 300 in the frozen test) do not overlap (`context/baseline/data_flow.md` section 3).
- **Alternatives eliminated:** (1) keep validation without out-of-scope messages: the out-of-scope term is then first measured on the frozen test, where it cannot be tuned for; (2) split `data/oos_train.csv` between training and validation: leaves no out-of-scope messages for the `intent_oos` training runs; (3) add the messages to match the frozen test's 8.9% share: needs about 195, and only 100 were supplied for validation.
- **E, Explain and record:** add them. The term becomes measurable before the frozen test, at the price of a small sample: 4 of 100 on validation is consistent with roughly 5 to 30 of 300 on the frozen test, so out-of-scope counts are reported with that caveat (`docs/PRD.md`, risks).
- **What would change this decision:** the bank supplying more labelled out-of-scope messages, which would go to validation to bring its share nearer 8.9%.

### DEC-009 Neural experiment protocol, 11 December 2026

Use the committed 8,003 training and 2,100 validation rows. Fit vocabulary and
weights on training only. Start with a word mean, then add character n-grams
because the grid's character model handled word variants better. Keep the
77-intent objective for that comparison. If out-of-scope routing limits the
result, a 78-class run may additionally use the designated 100 OOS training rows.

Use seed 42, Adam, cross-entropy and the settings in `src/settings.py`. Stop
after five epochs without a cumulative improvement of 0.001, cap at 45 epochs,
and restore the epoch with the lowest validation loss. Run a separate
100-message fitting check before full training. Select routing points on
validation with the unchanged scorer and record every run. Compare with the
freshly verified grid pick at Rs 2,045.71 per 1,000, zero fraud misroutes and
four OOS auto-routes. Use Field A after policy selection and reserve the
official frozen test for the team's logged evaluation.

The word and character 77-intent runs both failed on OOS. The 78-class
character run passed all terms at Rs 2,363.81, with ten OOS auto-routes.
A fourth fit keeps the same 78 classes and changes the character mean to
TF-IDF pooling. The training vocabulary determines inverse document frequency.
For both 78-class runs, the policy grid also tests an OOS cutoff and a minimum
individual intent probability to catch uncertainty obscured by queue sums.

The weighted fit lowered OOS auto-routes to two, with zero fraud misroutes.
It cost Rs 2,321.90 because it handed 363 messages to a person. Test one
more fit with a character logistic prior learned on the same training texts,
held fixed while the PyTorch model learns a correction from scratch. Use the
same stopping rule and validation sweep. Record this as a warm-start model so
the comparison distinguishes it from the networks trained from scratch.

### DEC-010 Review low-probability fraud signals, 11 December 2026

The weighted model passed safety but its original sweep handed off 363
messages. An exploratory validation search suggested a fraud review threshold
of 0.05 can let the model auto-route more cases while preserving zero fraud
misroutes. Verify this with the official scorer on the frozen weighted and
warm-start weights. Sweep queue thresholds 0.50 to 0.975 in steps of 0.025,
add HUMAN rules at 0.01, 0.02, 0.03, 0.05 and 0.075, and measure the same
five terms with the OOS and intent cutoffs documented in the sweep CSV.
Choose by cost subject to all five checks, zero fraud misroutes and no more
than four OOS auto-routes. Keep the original sweeps for comparison.

### DEC-011 Hand account-lock requests to a person, 11 December 2026

The weighted model at threshold 0.65, HUMAN when a competing fraud score
reaches 0.05, and OOS cutoff 0.01 won on validation at Rs 1,872.38. On Field A
it sent 12 fraud messages to non-fraud queues. All 12 carry the client's
`freeze_account` intent, a gap already documented in the baseline review.
Before scoring again, specify one handoff rule for messages containing both
the word "account" and a freeze, lock, block, suspend, restrict, or disable
word. Keep an existing FRAUD route. Keep the same checkpoint and probabilities.
Field A informed the change and its follow-up score is diagnostic.

The final validation point passed all five terms at Rs 1,878.10 per 1,000,
down Rs 167.61 (8.2%) from the grid baseline. It handed off one additional
validation message compared with the unguarded point, and retained zero fraud
misroutes and four OOS auto-routes. The final validation score is in
`results/val/neural.json`. On Field A, fraud misroutes fell from 12 to 9 of
90 and cost fell from Rs 73,144.44 to Rs 56,011.11. The guard leaves material
field risk. The saved neural checkpoint is the validation and demo candidate.
The Field A evidence does not support replacing the grid baseline in use.

| Validation alternative | Queue threshold | Fraud review | OOS cutoff | Automation | Misroutes | Fraud misses | OOS auto-routes | Rs per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Weighted, before account guard | 0.65 | 0.05 | 0.01 | 90.4% | 2.00% | 0 | 4 | 1,872.38 |
| Lower OOS cutoff, before guard | 0.65 | 0.05 | 0.005 | 90.0% | 1.90% | 0 | 2 | 1,880.00 |
| Higher queue threshold, before guard | 0.75 | 0.05 | 0.01 | 88.9% | 1.55% | 0 | 3 | 1,889.52 |
| Higher queue threshold, before guard | 0.70 | 0.05 | 0.01 | 89.6% | 1.81% | 0 | 4 | 1,893.33 |
| **Saved weighted model with account guard** | **0.65** | **0.05** | **0.01** | **90.4%** | **2.00%** | **0** | **4** | **1,878.10** |

Alternatives come from `results/val/neural/weighted_tuned/sweep.csv`.
`docs/NEURAL_ERROR_SHEET.csv` lists the 30 highest-confidence validation misroutes
from the unguarded point, ordered by decreasing confidence then ID. Cause
tags, notes, and reviewer names are pending the team's independent review.
The account-lock rule came from the Field A failure pattern.

### DEC-012 Keep one neural training workflow, 11 December 2026

Compare a word mean, a TF-IDF-weighted character model, and a combined model
with dropout at 0.30 and 0.45. Every run used seed 42, the same 8,103 training
rows including designated OOS examples, 78 output classes, the same loss and
early stopping, and the same 2,100 validation IDs. Vocabulary and TF-IDF
weights came from training. The earlier 100-row fit check reached 99%.

The client scorer checked 1,540 policies per run. The grid crossed 20 queue
thresholds from 0.50 to 0.975, 11 fraud rules and seven OOS cutoffs. The
account-lock handoff applied to every candidate. We ranked passing policies
by cost, requiring zero fraud misroutes and at most four OOS auto-routes to
qualify. The word model row shows its lowest-cost client pass because no
policy met the tighter OOS target.

| Model | Banking intent accuracy | Automation | Misroutes among automated | Fraud misroutes | OOS auto-routes | Rs per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Word mean | 86.85% | 85.24% | 1.84% | 0 | 10 | 2,400.00 |
| TF-IDF characters | 86.40% | 82.14% | 1.22% | 0 | 4 | 2,542.86 |
| Combined, dropout 0.45 | 87.35% | 88.67% | 1.88% | 0 | 4 | 2,026.67 |
| **Combined, dropout 0.30** | **88.00%** | **90.38%** | **2.00%** | **0** | **4** | **1,878.10** |

The combined model at dropout 0.30 had the lowest qualifying cost, Rs 167.61
below the grid baseline. It also reproduced the previously saved operating
point. The higher-dropout run had lower cross-entropy, but its routing cost
was Rs 148.57 higher. Full comparison rows and selected thresholds are in the
[neural experiment record](../context/Neural/README.md).

Keep the winning checkpoint, canonical predictions and scorer JSON, training
curve, threshold chart, and Field A before-and-after scores. Earlier
experiment outputs cited in DEC-009 through DEC-011 were consolidated into
the decision tables and removed from the project. The Field A check remains
diagnostic and still fails with nine fraud misroutes. Field B and the official
frozen-test run are pending.

### DEC-014 Baseline features and operating point from the staged grid; field A fraud rule

Supersedes DEC-007, which stays as the record of the first setting. Draft in `context/baseline/baseline_grid.md` section 9.8.

- **Date and owner:** 11 Dec 2026, Baseline and Operating-Point Owner. **Reviewed by:** <Product and Field Owner, co-owner of DEC-007>, in pull request <#n>.
- **P, Partition:** validation `data/splits/val.csv` (2,100 messages: 2,000 Banking77 plus the 100 out-of-scope added by DEC-008; 160 fraud). Trained on `data/splits/train.csv` (8,003 messages). Field sample A `data/field_a.csv` (360 messages, 90 fraud). Results written by `python src/baseline.py`, `python src/sweep.py` and `python src/chart.py` with the values now in `src/settings.py`; the grid's numbers are in `results/val/grid/models.csv`.
- **R, Reference first:** the original baseline of DEC-007 (word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3): Rs 2,447.62 per 1,000 on validation, 0 of 160 fraud missed, 5 of 100 out-of-scope auto-routed, 1.3% misroutes, 83.1% auto-routed; field A 5 of 90 fraud missed, Rs 35,911 (`results/val/baseline.json` and `results/field/a_baseline.json` as committed before this entry).
- **O, One change:** character 2–5-grams instead of word 1–2-grams, C = 5, at threshold 0.50 with `to_human` at 0.1 (a message whose fraud probability is at least 0.1 but whose top queue is not FRAUD goes to a person). Validation: Rs 2,045.71 per 1,000, 0 of 160 fraud missed, 4 of 100 out-of-scope auto-routed, 1.32% misroutes, 86.8% auto-routed, intent accuracy 89.2% (`results/val/baseline.json`; identical to the grid's row `s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none` in every column). 43 of 98 swept operating points pass all five terms (`results/val/baseline_sweep.csv`).
- **V, Verified where we did not tune:** field A: 3 of 90 fraud missed, 53.9% auto-routed, 6.7% misroutes, Rs 23,644 per 1,000 (`results/field/a_baseline.json`). It fails four terms on field A, as every one of the 94 grid models does. **Field A is not an independent test of this pick:** the grid used it to reject models and to choose which stage 1 setups went on to stage 2, so these numbers are somewhat optimistic. Field sample B is the next honest check.
- **Field A fraud rule (issue A1).** Three limits were in use: 1 of 90 (the bank's frozen-test rate, 4 of 240, applied to field A), 2 of 90 (3%, `docs/PRD.md`, DEC-007) and 5 of 90 (`src/grid.py`, "no worse than the original"). Of the 94 grid models, 0 miss at most 1, 1 misses at most 2, 7 at most 3 and 23 at most 5. The two uses are now separate:
  1. *Choosing models:* a relative check. `FIELD_A_MAX_FRAUD_MISSED` in `src/grid.py` goes from 5 to 3, the best any model reached. Run 1 used 5; both leave the same two setups at the top.
  2. *What we tell the bank:* field A is reported against the bank's rate, 1 of 90. No model meets it. Every miss of the pick is a CLINC150 `freeze_account` message ("freeze my account"), a meaning Banking77 has no intent for (issue C3). This is a known limitation, not a pass.
  A limit of 2 was rejected: it keeps one model (lemma, word 1-grams, C = 80), Rs 3,621 on validation with 7 of 100 out-of-scope auto-routed, chosen on a single fraud message.
- **Alternatives eliminated** (all from `results/val/grid/models.csv`, validation cost per 1,000):
  1. Word 1-grams plus character 2–5-grams, C = 3, at 0.55 with `to_human` 0.2: Rs 1,942.86, 0.83% misroutes, 4 of 100 out-of-scope, intent accuracy 90.0%; field A 3 of 90 fraud missed, Rs 23,622. Rs 103 cheaper (about 5 misroutes on 2,100 messages, inside the noise of one split) but needs a second vectorizer. **This is a judgement call:** the simplicity rule (P7) decides it. Kept as `--preset grid_alt`.
  2. Word 1–2-grams plus character 2–5-grams, C = 80: Rs 1,659.05, the cheapest on validation, but 16 of 90 fraud missed on field A (Rs 96,511) and 10 of 100 out-of-scope, exactly at the limit.
  3. Balanced class weights (12 setups): Rs 1,823 to Rs 1,949, but 9 to 13 of 90 fraud missed on field A.
  4. Sigmoid calibration of the pick: Rs 2,407.62, 8 of 90 fraud missed on field A.
  5. Lemmatized word 1–2-grams plus character 3–5-grams, C = 5: Rs 1,954.29, but 8 of 100 out-of-scope auto-routed and 5 of 90 fraud missed on field A.
  6. The original setup at its own cheapest passing point (0.45, `to_human` 0.1): Rs 2,384.76, but 2.05% misroutes and 10 of 100 out-of-scope, no margin.
- **E, Explain and record:** ship the pick. Rs 402 per 1,000 cheaper than DEC-007 on validation, with margin on every term (fraud 0 of 160 against 2; out-of-scope 4 of 100 against 10; misroutes 1.32% against 3%; auto-routed 86.8% against 70%), a third cheaper on field A with 3 fraud misses instead of 5, one vectorizer and no new dependency. `to_human` beats `to_fraud` for 75 of 94 grid models: a fraud-looking message sent to a person costs Rs 12, a wrong FRAUD route Rs 40.
- **What would change this decision:** more than 2 of 160 validation fraud messages or more than 10 of 100 out-of-scope messages auto-routed at this point; field sample B showing more fraud misses or more than double the validation misroute rate; the 30-error reading pointing at a cause character n-grams cannot address; or the neural model beating Rs 2,046 per 1,000 at its own operating point with the same margins.
- **Field sample B, scored 11 Dec (after this decision):** 1 of 5 fraud missed, 0 of 5 out-of-scope auto-routed, 2 of 12 misroutes (16.7%), 27.9% auto-routed, Rs 57,023 per 1,000 (`results/field/b_baseline.json`). **The misroute trigger above is met:** 16.7% is more than double validation's 1.32%. The decision is therefore **open for review**; 12 auto-routed messages are a small sample (PRD evidence rule 3). The fraud-miss trigger has not been checked, because only this setup has been scored on field B, and no setting is to be tuned on it.
- **Frozen test, run once on 11 Dec at `7925890`:** 0 of 240 fraud missed, 22 of 300 out-of-scope auto-routed, 1.6% misroutes, 83.1% auto-routed, Rs 2,560 per 1,000; passes all five terms (`results/final/baseline.json`). This is a report of the decision, not a reason to retune it: any later change to this setup is made after seeing the test and must say so.

### DEC-015 Compare hidden depth and dropout, 11 December 2026

Keep the existing data, embeddings, seed 42, Adam settings, and stopping rule
from DEC-009 and DEC-012. Train each variant from scratch. First compare the
96-unit reference, 96–48, and 96–48–24 at dropout 0.30. Then try 0.00, 0.15,
and 0.45 on the reference and on the best deeper configuration, 96–48. Place
dropout before the output layer in every run. Check the same 1,540 routing
policies on the 2,100 validation IDs for every fit, keeping the account-lock guard.
Rank by client cost among policies that pass all five terms with zero fraud
misroutes and no more than four OOS auto-routes.

| Hidden units | Dropout | Validation loss | Fraud misroutes | OOS auto-routes | Rs per 1,000 |
|---|---:|---:|---:|---:|---:|
| **96** | **0.30** | **0.5227** | **0** | **4** | **1,878.10** |
| 96 | 0.00 | 0.5499 | 0 | 3 | 2,405.71 |
| 96 | 0.15 | 0.5262 | 0 | 3 | 2,201.90 |
| 96 | 0.45 | 0.5156 | 0 | 4 | 2,026.67 |
| 96–48 | 0.30 | 0.6718 | 0 | 4 | 2,975.24 |
| 96–48 | 0.00 | 0.7093 | 1 | 8 | 3,760.00 |
| 96–48 | 0.15 | 0.6799 | 0 | 4 | 3,099.05 |
| 96–48 | 0.45 | 0.6525 | 0 | 1 | 2,622.86 |
| 96–48–24 | 0.30 | 0.8471 | 0 | 3 | 3,449.52 |

The 96–48 run with zero dropout had no policy that met our tighter safety
target. The table shows its cheapest policy that passed the client terms.
The best two-layer run cost Rs 744.76 more than the reference and automated
80.5% of validation messages versus 90.4%. Retain the reference. Its rerun
reproduced the saved weights, policy, and all validation predictions.

The [neural experiment record](../context/Neural/README.md) contains the nine
runs, selected routing settings, and Field A results.

The original 40-message Field B sample was scored after validation selection. The saved model misrouted
2 of 5 fraud messages and auto-routed 0 of 5 OOS messages. It automated 14 of
40 messages, with 5 misroutes among those 14. The client scorer reports Rs
112,800 per 1,000 and four failed terms in `results/field/b_neural.json`.
Field B remains evaluation evidence. Its labels did not select the model or
threshold. These results do not support deployment.

### DEC-016 Select the queue-and-intent ensemble, 11 December 2026

- **Partition and reference.** Keep the project splits. The 8,103 training rows include 100 designated OOS examples. Use grouped inner validation for stopping, project validation for the policy, and Fields A and B for scoring. The grid costs Rs 2,045.71 per 1,000 on validation (`results/val/baseline.json`).
- **Selection.** Keep one dual-head workflow with seed 42 and 43 weights in `models/neural.pt`. Use queue threshold 0.625, fraud review at 0.05, the account guard, and a 25% blend with `models/baseline.pkl`. On validation, OOS cutoffs 0.04 and 0.02 both auto-routed 10 OOS messages and cost Rs 1,897.14 and Rs 1,937.14 respectively. The 0.005 cutoff auto-routed five at Rs 1,939.05. Choose 0.01, with five OOS auto-routes, zero fraud misroutes, 1.65% misroutes among automated, 89.24% automation, and Rs 1,881.90 per 1,000 (`results/val/neural.json`).
- **Field verification.** Field A costs Rs 5,755.56 with 0/90 fraud misroutes and fails automation and misroute rate. The 43-row Field B costs Rs 55,906.98 with 1/5 fraud misroutes and fails four terms (`results/field/a_neural.json`, `results/field/b_neural.json`). The ensemble is the neural demo and validation candidate. The official neural frozen-test run remains pending.
- **Reproduce.** Run `python src/neural.py train` with the data and baseline from the branch containing `9855f60`. The training log and curve are under `results/val/neural/`.
