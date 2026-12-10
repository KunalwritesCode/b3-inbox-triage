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
| DEC-007 | 8 Dec 2026 | Baseline operating point: threshold 0.55 with the fraud rule `to_fraud` at 0.3 (DRAFT) | Product and Field Owner with the Baseline and Operating-Point Owner | Pending |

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
`docs/ERROR_SHEET.csv` lists the 30 highest-confidence validation misroutes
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
was Rs 148.57 higher. Full comparison rows, selected thresholds, and the
number of qualifying points are in `results/val/neural/comparison.csv`.

Keep the winning checkpoint, canonical predictions and scorer JSON, training
curve, threshold chart, and Field A before-and-after scores. Earlier
experiment outputs cited in DEC-009 through DEC-011 were consolidated into
the decision tables and removed from the project. The Field A check remains
diagnostic and still fails with nine fraud misroutes. Field B and the official
frozen-test run are pending.
