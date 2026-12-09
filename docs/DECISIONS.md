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
