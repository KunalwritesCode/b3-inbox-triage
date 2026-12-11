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
| DEC-014 | 11 Dec 2026 | Baseline is the grid's pick: character 2–5-grams, C = 5, threshold 0.50 with `to_human` at 0.1; field A fraud rule for choosing models is relative (at most 3 of 90) | Baseline and Operating-Point Owner | Pending |

Current review status, 11 Dec: DEC-014 remains open for teammate review. Its field B trigger has been met: 2 of 12 auto-routed messages are misrouted (16.7%) against 1.32% on validation. No follow-up decision is recorded yet; see `context/baseline/issues.md` N3.

Numbering: DEC-002 to DEC-006 were never used. DEC-009 to DEC-013 are the Neural Model Owner's entries in pull request #19.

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
