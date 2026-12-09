# Data audit

Owner: Data and Evaluation Owner. Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.


## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---:|---|---|
| Banking77 train | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv | CC BY 4.0 | 10,003 | Reuse, share and adapt with attribution and licence notice | Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders |
| Banking77 test | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv | CC BY 4.0 | 3,080 | Reuse, share and adapt with attribution and licence notice | Casanueva et al. (2020), Efficient Intent Detection with Dual Sentence Encoders |
| CLINC150 | https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json | CC BY 3.0 Unported | 23,700 | Reuse, share and adapt with attribution, licence notice and indication of changes | Larson et al. (2019), An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction |

- Did `client/build_data.py` report that every file matches the client's copy?

  Yes. All three downloaded source files passed their SHA-256 checks. The generated `frozen_test.csv` and `field_a.csv` also matched the client's reference copies. The terminal confirmed:
  - `frozen_test.csv`: matches the client's copy (3,380 rows).
  - `field_a.csv`: matches the client's copy (360 rows).

- Copies of these datasets exist on other sites. Why does the source you use matter?

  The original source establishes the dataset's provenance, licence, version and integrity. Copies on other websites may have been modified, reformatted or split differently. Using the specified source and checking its SHA-256 hash helps ensure that our team uses the same data as the client.

## 2. Counts and balance

### Banking77 training message counts by queue

Source script: `client/inspect_data.py`
Official mapping: `client/intent_to_queue.csv`

| Queue | Training messages |
|---|---:|
| CHARGES | 2560 |
| CARDS | 2390 |
| TRANSFERS | 1409 |
| TOPUPS | 1188 |
| ACCOUNT | 1013 |
| FRAUD | 799 |
| CASH | 644 |
| Total | 10003 |

All Banking77 training intents were mapped successfully.
Unmapped Banking77 intents: 0.

### Five smallest intents

| Intent | Messages | Queue |
|---|---:|---|
| contactless_not_working | 35 | CARDS |
| virtual_card_not_working | 41 | CARDS |
| card_acceptance | 59 | CARDS |
| card_swallowed | 61 | CASH |
| lost_or_stolen_card | 82 | FRAUD |

### Five largest intents

| Intent | Messages | Queue |
|---|---:|---|
| card_payment_fee_charged | 187 | CHARGES |
| direct_debit_payment_not_recognised | 182 | FRAUD |
| balance_not_updated_after_cheque_or_cash_deposit | 181 | TOPUPS |
| wrong_amount_of_cash_received | 180 | CASH |
| cash_withdrawal_charge | 177 | CHARGES |

### Queue mix of training data compared with frozen test

Source: `results/data_inspection_report.txt`

| Queue | Training count | Frozen test count | Training % | Frozen test % |
|---|---:|---:|---:|---:|
| ACCOUNT | 1013 | 360 | 10.13 | 10.65 |
| CARDS | 2390 | 840 | 23.89 | 24.85 |
| CASH | 644 | 200 | 6.44 | 5.92 |
| CHARGES | 2560 | 680 | 25.59 | 20.12 |
| FRAUD | 799 | 240 | 7.99 | 7.10 |
| OUT_OF_SCOPE | 0 | 300 | 0.00 | 8.88 |
| TOPUPS | 1188 | 360 | 11.88 | 10.65 |
| TRANSFERS | 1409 | 400 | 14.09 | 11.83 |
| Total | 10003 | 3380 | 100.00 | 100.00 |

Observations:
- CHARGES has a larger share in training than in the frozen test.
- CARDS has a similar share in both datasets.
- OUT_OF_SCOPE represents 8.88% of the frozen test and has no Banking77 training examples.
- CASH is the smallest training queue at 6.44%.
- Queue distribution differences should be considered during evaluation.

### Smallest queue and potential model impact

CASH is the smallest queue with 644 training messages.
A smaller queue may give a model fewer examples to learn from and may make its predictions less reliable. This needs to be checked during evaluation.

## 3. Message length

Source script: `client/inspect_data.py`  
Source dataset: `data/raw/banking77_train.csv`  
Measurement: Number of words, counted using Python's `split()` method.

### Message length statistics

| Measure | Result |
|---|---:|
| Shortest message | 2 words |
| Median message length | 10 words |
| 95th percentile | 29 words |
| Longest message | 79 words |

### Five shortest messages reviewed

| Message | Intent | Word count |
|---|---|---:|
| Cancel Transaction | cancel_transfer | 2 |
| passcode retrieval | passcode_forgotten | 2 |
| Lost password | passcode_forgotten | 2 |
| pending transaction? | pending_card_payment | 2 |
| Transfer declined. | declined_transfer | 2 |

### Five longest messages reviewed

| Intent | Word count | Main content |
|---|---:|---|
| unable_to_verify_identity | 79 | Verification results, image clarity, age and residency requirements |
| transfer_fee_charged | 78 | Student studying abroad asking about unexpected fees |
| unable_to_verify_identity | 75 | Verification results and document photo requirements |
| unable_to_verify_identity | 70 | Verification failure, image quality and eligibility requirements |
| unable_to_verify_identity | 70 | Verification results, document readability and account eligibility |

### System behaviour for different message lengths

- **Very short messages:** The system should classify them when the intent is clear. If there is insufficient context or the prediction is uncertain, it should request clarification or send the message for human review.
- **Long messages:** The system should consider the complete message and identify the main customer request. It should not classify a message based only on its length or an isolated keyword.
- **Empty messages:** The system should not assign an arbitrary queue. It should request a valid message or send it for human review.

The five shortest and five longest messages were reviewed. Short messages can be ambiguous, while long messages can contain several details and require the system to identify the main request.

## 4. Repeats and conflicts

Source script: `client/inspect_data.py`  
Source dataset: `data/raw/banking77_train.csv`

### Text normalisation rule

Before comparing messages, the script:
- Converts all text to lowercase.
- Removes punctuation.
- Replaces repeated whitespace with a single space.
- Removes leading and trailing spaces.

### Duplicate and conflict results

| Measurement | Result |
|---|---:|
| Rows belonging to repeated message groups | 20 |
| Unique normalized messages that repeat | 10 |
| Messages with conflicting intents | 0 |

No normalized message was found with two different intent labels.

### Decision on repeats and conflicts

Keep the repeated messages in the original training dataset because no conflicting labels were found. When creating training and validation splits, keep all occurrences of the same normalized message on the same side to prevent data leakage.

If conflicting labels are discovered in future data, flag them for manual review rather than silently changing or merging their labels.

## 5. Overlaps between sets

### Leakage checks

The official client leakage check was run using:

`python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`

**Results:**

| Check | Result | Status |
|---|---:|---|
| Validation messages also present in training | 0 | PASS |
| `field_a.csv` messages present in training | 0 | PASS |
| Repeated texts inside training | 24 | Recorded |
| Training messages also present in frozen test | 19 | Reviewed |

The client acceptance script reported: `Leak check passed`.

**Frozen-test overlap investigation**

The 19 overlaps were inspected using normalised text, matching the normalisation used by `client/accept.py`.

- 18 overlaps have matching queue labels between training and frozen test.
- 1 overlap has conflicting queue labels:
  - Training: `ACCOUNT`
  - Frozen test: `OUT_OF_SCOPE`
  - Message: "I need to update my address."

The overlapping examples are largely punctuation, spacing, or hyphenation variations.

**Decision:** Keep the frozen-test dataset unchanged. Do not remove or modify any frozen-test records. Retain the original training data and record the 19 overlaps as a known limitation. Flag the one conflicting label for review by the team.

**Evidence:** `client/inspect_frozen_overlap.py` and its terminal output. The official acceptance check was run using the supplied `client/accept.py` script.


### Training and validation split

The Banking77 training dataset was split using `StratifiedGroupKFold` from scikit-learn. After creating the Banking77 split, the designated 100 CLINC150 out-of-scope messages from `data/oos_val.csv` were added to the validation set.

| Setting | Value |
|---|---|
| Original Banking77 training dataset | 10,003 rows |
| Banking77 training set | 8,003 rows |
| Banking77 validation set | 2,000 rows |
| Additional CLINC150 OOS validation messages | 100 rows |
| **Final validation set** | **2,100 rows** |
| Training proportion of Banking77 data | Approximately 80% |
| Validation proportion of Banking77 data | Approximately 20% |
| Random seed | 42 |
| Stratification column | `queue` |
| Grouping rule | Normalised message text, using the same normalisation as `client/accept.py` |
| Repeated messages | Retained and kept together in the same split |

The Banking77 split was generated by `src/data.py`. The 100 designated CLINC150 OOS messages were subsequently added from `data/oos_val.csv`.

The final split files are saved to:

- `data/splits/train.csv`
- `data/splits/val.csv`

The final validation set contains 2,000 Banking77 messages and 100 CLINC150 out-of-scope messages. The OOS messages have `category` set to `out_of_scope` and `queue` set to `OUT_OF_SCOPE`.

The script's internal overlap check reported zero training-validation text overlap for the Banking77 split. The official client leakage check was subsequently run against the final 2,100-row validation file and reported:

- Validation messages also appearing in training: 0 (PASS).
- Field A messages appearing in training: 0 (PASS).
- Repeated texts inside training: 24.
- Training texts also appearing in frozen test: 19.
- Overall result: **Leak check passed**.

The 19 frozen-test overlaps are documented for review and have not been removed or altered.


**Reproducibility:** Run `python src/data.py` from the project root to regenerate the training and validation split files. The script automatically adds the designated 100 CLINC150 OOS messages from `data/oos_val.csv` to the validation set.

Expected output:
- Training file: `data/splits/train.csv` — 8,003 rows
- Validation file: `data/splits/val.csv` — 2,100 rows, including 100 OOS messages

Run the official leakage check using:

```powershell
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv
```

The official check output is saved in `results/leak_check_output.txt`. The latest check passed with zero training-validation text overlap and zero Field A overlap in training.


## 6. A 50-message read for label quality

### Sample and review method

Reviewed on 9 December 2026. Selected 50 rows without replacement from the 8,003 rows in `data/splits/train.csv`, using Python `random.Random(42).sample` in CSV row order. The source SHA-256 and sampling method are saved in `results/audit/label_review_50_metadata.json`. All 50 sampled IDs were reproduced successfully against the unchanged training file.

The user selected a queue or UNSURE before the assistant revealed each official label. The user then discussed the label and could retain or revise the choice. Initial answers, final answers, reasons and ambiguity notes are preserved separately in `results/audit/label_review_50.csv`. Counts are saved in `results/audit/label_review_50_summary.json`. Use `client/queues.md` and `client/intent_to_queue.csv` as the official references. No training labels or client files were changed.

**Status: both human reviews completed; second review completion confirmed by the user.** The first review is recorded in the evidence files below. The second reviewer's identity, per-message answers and any adjudication results have not been supplied in this workspace; completion is recorded from the user's confirmation. The assistant saw the official labels and is not an independent human reviewer. The counts below describe the first human review only and must not be presented as combined results or inter-rater agreement.

### Agreement with the official queue labels

| Verdict | Initial choice, before that message's label reveal | Final choice, after discussion |
|---|---:|---:|
| Agree | 31/50 (62%) | 41/50 (82%) |
| Disagree | 13/50 (26%) | 4/50 (8%) |
| Unsure | 6/50 (12%) | 5/50 (10%) |

Eleven choices changed during discussion. These are queue-level judgements, not a validation of all 77 fine-grained intent labels. Final agreement is influenced by the revealed labels and discussion; it is not independent inter-rater agreement, model accuracy or an estimate of the true label-error rate.

### Where the disagreements and uncertainty cluster

Numbers below refer to `review_order` in the review CSV.

| Message | Official queue | User's final choice | Finding |
|---|---|---|---|
| 11: suspected compromised PIN | CARDS | FRAUD | Potential safety mismatch: the bank prioritises possible fraud, while the official intent is routine `change_pin`. Requires team review. |
| 15: "multiple currencies is okay?" | CHARGES | CARDS | User interprets this as card use across countries; holding or exchanging currencies is also possible. Missing context, not a proven wrong label. |
| 34: supported ATMs | CASH | CARDS | User retains CARDS; the official queue definitions explicitly assign ATM support to CASH. This is a taxonomy disagreement, not established label corruption. |
| 40: card verification | TOPUPS | CARDS | Official intent is `verify_top_up`, but the message never mentions a top-up. Missing context or possible intent mismatch. |

Final UNSURE responses: messages 8, 10, 19, 28 and 43. These concern currency exchange/support, an unspecified delivery, an unspecified way to receive money, and cryptocurrency purchase without the beneficiary context assumed by its official intent. For 28, the user acknowledges TRANSFERS as the logical operational route while retaining uncertainty.

Other recurring boundaries are fees versus the underlying service (13, 20, 23, 30 and 50), cash/cheque loading versus transfers (45), and vague transaction/reversal requests (21, 36 and 41). On 50, the user changed CHARGES to CARDS because the request concerns getting additional cards; the fee-focused interpretation remains in the notes. Several messages support the queue more clearly than the precise intent, for example 37 and 46. All assistant concerns remain in the evidence even where the user accepts the queue.

### Implications for learning and reported accuracy

There is no defensible numerical accuracy ceiling from this review. Four retained disagreements do not establish four incorrect labels, and uncertainty does not establish an error. Do not infer a 92% maximum accuracy from the final 8% disagreement rate. A model may reproduce questionable dataset labels and score well against those same labels without satisfying the bank's operational intent.

The vendor's 93% intent-accuracy claim therefore needs its dataset, split, label definitions and evaluation conditions. This 50-message queue review cannot directly confirm or refute that claim. Evaluate routing with the client's five acceptance terms as well as intent accuracy. Escalate the PIN-compromise example and suspected context/intent mismatches for human adjudication; continue scoring against the unchanged official map. A formal mapping change request still needs the required supporting examples and cost analysis.

## 7. What the data lacks for an Indian bank

- List the words, payment systems, currency, languages and kinds of request an Indian customer would use that the training data does not contain. Count how often a few of them appear in training.
- How will field sample B test this gap, and what result would worry you?

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| | | |
