# Data flow: from raw sources to training, validation and the checks

How every message moves through the project: where it comes from, what goes into training, where the out-of-scope (OOS) messages go, what is checked while training, and what is measured on validation.

Historical view, state as of Wed 9 Dec 2026. Row counts and pipeline details below reflect the files and code at that point; later work added field sample B scoring, the DEC-014 baseline, and two frozen-test runs. For current outcomes see `context/final_metrics.md` and the root README.

---

## 0. The short version

Read this first if you read nothing else.

- **Two public sources, nothing else.** Every message in the project comes from **Banking77** (banking customer messages labelled with 77 intents) or **CLINC150** (messages from many domains, including banking and a large "out of scope" set). `client/build_data.py` downloads both and checks their hashes.
- **The bank maps intents to queues.** `client/intent_to_queue.csv` maps each of the 77 Banking77 intents to one of 7 queues: FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH. A message can also go to **HUMAN**, meaning a person reads it.
- **Only Banking77 *train* is split.** Its 10,003 messages are split once into:
  - **training**, 8,003 messages (80%), which the model learns from;
  - **validation**, 2,000 messages (20%), plus 100 CLINC150 out-of-scope messages added on top, giving 2,100.
- **Everything else is held out, not split.** Banking77 *test* plus 300 CLINC150 out-of-scope messages make the **frozen test** (3,380), which the bank scores at the end. 360 CLINC150 banking messages make **field sample A**. Neither is ever used for training.
- **The three held-out sets have three different jobs:**

| Set | Job | What it means in practice |
|---|---|---|
| **Validation** (2,100) | **Choose** | Pick the model's settings and its operating point: the threshold and the fraud rule |
| **Field sample A** (360) | **Reject** | Throw out a model that would be *less safe* than the current baseline on wording it has never seen. It is never used to pick a winner or a setting |
| **Frozen test** (3,380) | **Verdict** | The bank's acceptance score, run once at the end. Not touched so far |

- **Training** fits TF-IDF plus logistic regression on the 8,003 training messages. No score is computed on the training data itself; every number comes from the three held-out sets.

---

## 1. The whole flow in one picture

```mermaid
flowchart TD
    subgraph RAW["Raw sources (data/raw/, from client/build_data.py)"]
        B77TR["Banking77 train<br/>10,003 msgs, 77 intents"]
        B77TE["Banking77 test<br/>3,080 msgs"]
        CLINC["CLINC150 data_full.json"]
    end

    MAP["client/intent_to_queue.csv<br/>77 intents → 7 queues"]

    B77TR --> PREP["src/data.py<br/>map intent→queue, add ids,<br/>group repeated texts"]
    MAP --> PREP
    PREP -->|"StratifiedGroupKFold, fold 1 of 5<br/>seed 42, stratified by queue,<br/>grouped by normalised text"| SPLIT{ }
    SPLIT -->|"80%"| TRAIN["data/splits/train.csv<br/>8,003 msgs · 77 intents"]
    SPLIT -->|"20%"| VALB["Banking77 validation<br/>2,000 msgs"]

    CLINC -->|"oos_val (100)"| OOSV["data/oos_val.csv"]
    CLINC -->|"oos_train (100)"| OOST["data/oos_train.csv"]
    CLINC -->|"300 of oos_test"| FROZEN
    CLINC -->|"test, 12 mapped intents"| FA["data/field_a.csv<br/>360 msgs · 90 fraud"]
    B77TE --> FROZEN["data/frozen_test.csv<br/>3,380 msgs"]

    VALB --> VAL["data/splits/val.csv<br/>2,100 msgs = 2,000 + 100 OOS"]
    OOSV --> VAL

    TRAIN --> FIT["Fit TF-IDF + logistic regression<br/>(src/baseline.py, src/grid.py)"]
    OOST -.->|"only in grid stage 2<br/>'intent_oos' runs"| FIT

    FIT --> PROBS["77 intent probabilities<br/>→ summed into 7 queue probabilities"]
    PROBS --> ROUTE["Decision rule<br/>threshold + fraud rule → queue or HUMAN"]
    ROUTE --> SCOREV["Score on validation<br/>client/accept.py metrics()<br/>→ CHOOSE"]
    ROUTE --> SCOREA["Score on field A<br/>→ REJECT only"]
    FROZEN -.->|"not touched until v1-freeze"| FINAL["accept.py test<br/>bank's verdict"]
```

| File | Rows | Where it comes from | Role |
|---|---|---|---|
| `data/splits/train.csv` | 8,003 | 80% of Banking77 train | **Training** |
| `data/oos_train.csv` | 100 | CLINC150 `oos_train` | Not used by the baseline; optional 78th class in grid stage 2 |
| `data/splits/val.csv` | 2,100 | 20% of Banking77 train (2,000) + `oos_val` (100) | **Choosing** the model and operating point |
| `data/oos_val.csv` | 100 | CLINC150 `oos_val` | Already inside `val.csv` (ids `oos_val_0001`…) |
| `data/field_a.csv` | 360 | CLINC150 test, 12 banking intents mapped by the bank | **Rejecting** a model that is less safe on other people's wording |
| `data/frozen_test.csv` | 3,380 | All 3,080 Banking77 test + 300 CLINC150 `oos_test` | **The bank's verdict**; never used to choose |

---

## 2. What is chosen for training

Built by `src/data.py` from `data/raw/banking77_train.csv` (10,003 messages).

1. **Map every intent to a queue** with the bank's `client/intent_to_queue.csv`. The script stops if any intent has no queue or the map has a duplicate.
2. **Give every message an id** (`b77_00000` …).
3. **Normalise the text** (lower case, punctuation removed, single spaces) and report repeated messages.
4. **Split 80 / 20** with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, taking the first fold as validation:
   - **Stratified by queue**, so each of the 7 queues has the same share in both parts.
   - **Grouped by normalised text**, using the same normalisation as `client/accept.py leaks`. Repeated messages always land on the same side, so validation never contains a text the model saw in training.
   - The script then checks the overlap and **stops if it is not zero**.

**Training set** (`data/splits/train.csv`): 8,003 messages, all 77 intents, **no out-of-scope messages**.

| Queue | Train | Validation |
|---|---|---|
| CHARGES | 2,048 | 512 |
| CARDS | 1,912 | 478 |
| TRANSFERS | 1,127 | 282 |
| TOPUPS | 951 | 237 |
| ACCOUNT | 811 | 202 |
| FRAUD | 639 | 160 |
| CASH | 515 | 129 |
| OUT_OF_SCOPE | 0 | 100 |
| **Total** | **8,003** | **2,100** |

**What the model learns.** The label is the **intent** (`category`, 77 classes), not the queue. After prediction, a queue's probability is the **sum** of the probabilities of its intents. This keeps the finer distinctions Banking77 offers while routing to the bank's 7 queues.

---

## 3. What happens to the out-of-scope messages

The bank supplies three separate CLINC150 out-of-scope sets. They never overlap with each other or with the Banking77 data (checked after normalisation; see `context/baseline/grid_run_1.md` section 2.2).

| OOS set | Size | Where it goes | Why |
|---|---|---|---|
| `oos_train` | 100 | **Not in training** for the baseline. Used only in the 12 grid stage 2 runs labelled `intent_oos` | Training on it was tried as an alternative; none of those runs was picked |
| `oos_val` | 100 | **Appended to validation** by `src/data.py` with queue `OUT_OF_SCOPE`, category `out_of_scope` | Measures the bank's "out of scope auto-routed" term before the frozen test |
| `oos_test` (300 picked by SHA-256) | 300 | Inside `data/frozen_test.csv` | The bank's limit: at most 30 of 300 auto-routed |

**How out-of-scope is handled with no OOS class (the baseline and the current pick).** The model has no "out of scope" answer, so it must spread its probability over banking intents. On unfamiliar messages that spread makes the top queue's confidence low (mean 0.31 on OOS against 0.83 on banking messages for the pick), so the threshold sends them to HUMAN. The term is met **through low confidence**, not by recognising out-of-scope text.

**How it is handled in the `intent_oos` grid runs.** `oos_train` is added to training as a 78th class `OUT_OF_SCOPE`. At routing time, a message goes to HUMAN whenever P(OUT_OF_SCOPE) is higher than the best queue's probability (`route()` in `src/grid.py`).

**The scoring rule.** The client's scorer counts an OOS message as correct only when it is sent to **HUMAN**. Any queue counts as both an OOS leak and a misroute.

---

## 4. What is checked during training

**Training intent accuracy is recorded, but only reported.** Since 11 Dec 2026, `fit_one` in `src/grid.py` scores each grid model on the rows it was fitted on (`train_intent_acc` in `results/val/grid/models.csv`, beside `val_intent_acc` for the Banking77 part of validation). Across all 94 models it runs from 96.6% to 100% (median 99.75%), against 87.1% to 90.85% on validation: a gap of about 10 points everywhere. It never ranks or rejects a model. `src/baseline.py` does not compute it, and nothing runs cross-validation inside the training set. The model is fitted once on `train.csv`, and every number used for a choice comes from the held-out sets.

The checks that run on the way to training are about the data, not the model:

| Check | Where | What stops the run |
|---|---|---|
| Every intent has exactly one queue | `src/data.py` `load_queue_mapping`, `apply_queue_mapping` | Missing or duplicate intent |
| No text in both train and validation | `src/data.py` `create_train_validation_split` | Any overlap after normalisation |
| OOS validation file is exactly 100 rows, all `OUT_OF_SCOPE`, none empty | `src/data.py` `load_oos_validation_data` | Any deviation |
| OOS validation does not overlap Banking77 validation | `src/data.py` `combine_validation_data` | Any overlap |
| Validation, field A and frozen test vs training | `python client/accept.py leaks --train ... --val ...` | Validation or field A text found in training (frozen overlap is only reported; see DEC-001) |
| Raw downloads and built files match the client's copies | `client/build_data.py` (SHA-256) | Any hash mismatch |

**The model setup used in training** (`src/settings.py`, current baseline):

- TF-IDF on word 1–2-grams, `sublinear_tf=True`
- Logistic regression, `C = 10`, `max_iter = 3000`, `random_state = 42`
- Saved to `models/baseline.pkl`

The grid (`src/grid.py`) trains 94 variants of the same idea: preprocessing (none or lemmatised), six feature sets, six values of C, with or without the OOS class, class weights, `min_df`, and sigmoid calibration. Its pick (character 2–5-grams, `C = 5`, threshold 0.50, `to_human` 0.1) **is not yet in `src/settings.py`**; the settings still hold the original baseline.

---

## 5. What is measured on validation

Validation (`data/splits/val.csv`, 2,100 messages: 2,000 Banking77 + 100 OOS, 160 fraud) is the **only set used to choose**.

### 5.1 From probabilities to a decision

For each validation message:

1. The model gives 77 intent probabilities; these are summed into 7 queue probabilities (`get_queue_probs` in `src/baseline.py`).
2. **Top queue** = the queue with the highest probability; **confidence** = that probability.
3. The **decision rule** (`route_row` in `src/baseline.py`, `route` in `src/grid.py`):
   - `to_fraud`: if P(FRAUD) ≥ `FRAUD_RULE_P`, send to FRAUD.
   - `to_human`: if P(FRAUD) ≥ `FRAUD_RULE_P` but the top queue is not FRAUD, send to HUMAN.
   - Otherwise, if confidence < `THRESHOLD`, send to HUMAN.
   - Otherwise, send to the top queue.

Queue probabilities are saved to `results/val/baseline_probs.csv`, so operating points can be tried without retraining.

### 5.2 Choosing the operating point

`src/sweep.py` (baseline) and `score_model` in `src/grid.py` (every grid model) route validation at many operating points: thresholds from 0.10 (grid) or 0.30 (sweep) to 0.95 in steps of 0.05, crossed with 7 fraud rules (`none`; `to_fraud` 0.2/0.3/0.4; `to_human` 0.1/0.2/0.3). That is **126 points per model** in the grid.

Every point is scored with the **client's own `metrics()`** from `client/accept.py`, imported unchanged. A point **passes** only if it meets all five of the bank's terms, scaled to validation:

| Term | Bank's limit | On validation |
|---|---|---|
| Fraud sent to a wrong queue | ≤ 4 of 240 | ≤ 1.67% of 160 fraud |
| Out-of-scope auto-routed | ≤ 30 of 300 | ≤ 10 of 100 |
| Misroutes among auto-routed | ≤ 3% | ≤ 3% |
| Messages auto-routed | ≥ 70% | ≥ 70% |
| Cost per 1,000 messages | < Rs 12,000 | < Rs 12,000 |

Cost = (misroutes × Rs 40 + hand-overs × Rs 12 + fraud misses × Rs 2,000) ÷ messages × 1,000.

The **cheapest passing point** is the model's operating point. Each model gets its own, because confidence means different things to different models.

### 5.3 Accuracy measured on validation

| Measure | How | Current baseline | Grid pick |
|---|---|---|---|
| **Intent accuracy** | Predicted intent vs true intent on the 2,000 Banking77 rows only (OOS excluded, since the model has no OOS intent). Step 6 of `src/baseline.py` | 88.2% | 89.2% |
| Training intent accuracy | Same measure on the rows the model was fitted on. `train_intent_acc` in `results/val/grid/models.csv` (the current baseline's figure is the grid refit of the same setup). Reported only | 99.91% | 98.4% |
| Auto-routed | `auto / n` | 83.1% | 86.8% |
| Misroutes among auto-routed | `mis / auto` | 1.3% | 1.3% |
| Fraud missed (of 160) | Fraud sent to a non-fraud queue | 0 | 0 |
| OOS auto-routed (of 100) | OOS not sent to HUMAN | 5 | 4 |
| Cost per 1,000 | Client formula | Rs 2,448 | Rs 2,046 |

Results are written to `results/val/baseline.csv` and `.json`, `results/val/baseline_sweep.csv`, and `results/val/grid/models.csv` and `points.csv`.

Intent accuracy is reported because the vendor's 93% claim is about intents. The bank does not judge on it; it judges on the five terms. Training intent accuracy sits about 10 points above validation for every setup: the models nearly memorise `train.csv`, so a training score says little about held-out wording.

---

## 6. After validation: field sample A and the frozen test

| Set | Used to | Rule |
|---|---|---|
| **Field sample A** (360 msgs, 90 fraud, no OOS) | **Reject** only | At the model's best validation point, a model that misses more than 5 of 90 fraud messages (the current baseline's result) is dropped. Nothing is tuned on it. Full explanation in section 8. |
| **Frozen test** (3,380 msgs, 300 OOS) | The bank's verdict | Run once per system at the `v1-freeze` tag with `client/accept.py test`. Every run is logged to `results/test_runs.log`. Not touched so far. |

Every model, including the pick, fails the bank's terms on field A (pick: 3 of 90 fraud missed, 53.9% auto-routed, Rs 23,644 per 1,000). The validation passes therefore hold only for Banking77-style wording. See `context/baseline/grid_run_1.md` section 2.1. **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

---

## 7. Gaps worth knowing

1. **No cross-validation.** Training intent accuracy is now recorded (96.6% to 100%), but it is close to 100% for every setup and cannot separate them. Every choice rests on one 2,000 + 100 validation split. A different fold could move cost by a few hundred rupees (see the Rs 200 tie band in `context/baseline/grid_run_1.md`, P6).
2. **The OOS term rests on 100 messages.** 4 of 100 on validation is consistent with 5 to 30 of 300 on the frozen test, so the margin is thin.
3. **`oos_train` is unused in the chosen setup.** It is the only OOS data that could go into training; the 12 runs that used it were not picked.
4. **`src/settings.py` still holds the original baseline**, not the grid pick. Adopting the pick needs a `docs/DECISIONS.md` entry first, as the header of `settings.py` requires.

---

## 8. Field sample A: what it is and how it is used to reject a model

### 8.1 What it is

Field sample A (`data/field_a.csv`) is **360 banking messages written by different people from the Banking77 writers**. They are an early, cheap stand-in for real customer messages, which the bank cannot share.

**Where the messages come from.** `client/build_data.py` takes the CLINC150 **test** messages for 12 CLINC150 intents that the bank mapped to its queues in `client/field_a_map.csv`. There are 30 messages per intent:

| CLINC150 intent | Bank queue | Messages |
|---|---|---|
| `freeze_account` | FRAUD | 30 |
| `report_fraud` | FRAUD | 30 |
| `report_lost_card` | FRAUD | 30 |
| `card_declined`, `damaged_card`, `expiration_date`, `new_card`, `pin_change`, `replacement_card_duration` | CARDS | 180 (30 each) |
| `international_fees` | CHARGES | 30 |
| `transfer` | TRANSFERS | 30 |
| `account_blocked` | ACCOUNT | 30 |
| **Total** | | **360**, of which **90 are fraud** |

Examples: *"can you freeze my bank account"* (FRAUD), *"how long does it take for a credit card to be reissued and mailed to me"* (CARDS), *"i would like help moving money between accounts"* (TRANSFERS).

**Why it matters.** Validation comes from the *same* source as training: Banking77 messages, with the same writers, the same phrasing habits and the same intent definitions. A model can do well on validation just by learning Banking77's style. Field A asks a harder question: **does the model still work when someone else writes the message?**

**How it differs from the other sets:**

| | Training | Validation | Field sample A | Frozen test |
|---|---|---|---|---|
| Source | Banking77 train | Banking77 train + CLINC150 OOS | CLINC150 banking test messages | Banking77 test + CLINC150 OOS |
| Same writers as training? | — | Yes | **No** | Yes for Banking77 part |
| Size | 8,003 | 2,100 | 360 | 3,380 |
| Share that is fraud | 8% | 7.6% | **25%** | about 7% |
| Out-of-scope messages | 0 | 100 | **0** | 300 |
| Labels | 77 intents | 77 intents + OOS | 7 queues (via the bank's map) | 7 queues + OOS |
| Model learns from it? | **Yes** | No | No | No |
| Settings chosen on it? | No | **Yes** | No | No |
| Used to | Fit | Choose | **Reject** | Give the verdict |

`accept.py leaks` confirms that no field A message appears in training.

**What it cannot test.** It has no out-of-scope messages, so the out-of-scope term cannot be checked on it. It is 25% fraud, about three times the frozen test's share, so each fraud miss weighs far more in its cost.

### 8.2 Training, tuning and rejecting are three different things

| Activity | What changes because of the data | Data used | Effect on the model |
|---|---|---|---|
| **Training** | The model's **weights** (which words point to which intent) | `train.csv` only | The model learns from these messages |
| **Tuning** (choosing) | The **settings**: features, C, threshold, fraud rule. The cheapest setting that passes all five terms wins | `val.csv` only | Picks *which* model and *which* operating point |
| **Rejecting** | **Nothing about the model.** A candidate is either kept on the list or removed from it | `field_a.csv` | A yes/no filter. It never ranks the survivors, but it does narrow the search (see below) |

Field A is **not** used for training: the model never sees its messages or labels while fitting.

Field A is **not** used for tuning either:

- The operating point (threshold and fraud rule) is chosen on validation **before** field A is looked at. Field A is then scored **at that same point**. We never search for the threshold that does best on field A.
- Among the models that survive, the winner is the **cheapest on validation**, not the best on field A.
- The rejection bar is fixed in advance: **the current baseline's own field A result**, not a number picked after seeing the grid.
- **One exception, and it matters.** The same filter runs *before* stage 2 of the grid: the 3 stage 1 setups that seed stage 2 are the cheapest on validation **among those that passed the field A check** (`qualifying()` in `src/grid.py`). So field A also steered which part of the design space was searched further. It never ranked anything, but it did shape the search.

**Why this distinction matters.** If field A were used to choose, for example "pick the model with the fewest field A fraud misses", it would become a second validation set. Its numbers would then be biased upwards, because we would have picked whatever happened to suit those 360 messages, and we would have **no honest check left** on other people's wording. Using it only to throw out clearly worse models keeps most of its value as an independent check. It is not perfectly clean: any set you look at repeatedly leaks a little into your decisions. That is why it is used for one coarse yes/no rule and nothing more.

**Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

### 8.3 Exactly how a model is rejected

The rule is in `qualifying()` in `src/grid.py`, with `FIELD_A_MAX_FRAUD_MISSED = 5`. For each of the 94 grid models:

1. **Train** the model on `train.csv`.
2. **Find its operating point on validation.** Score all 126 combinations of threshold and fraud rule with the client's `metrics()`, and keep the cheapest one that passes all five terms. If none passes, the model is out already.
3. **Score field A at that same operating point**, with the same client `metrics()`. Count the **fraud messages sent to a wrong queue** (sending one to HUMAN or FRAUD is not a miss).
4. **Reject the model if it misses more than 5 of the 90 fraud messages.** 5 is what the current baseline (word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3) misses on field A. A new model must not be *less safe* on unfamiliar wording than what we already have.
5. **Among the models still standing**, rank by validation cost. Setups within Rs 200 per 1,000 count as tied, and the simplest of the tied ones wins.

**Why fraud misses, and only fraud misses?** Fraud in a wrong queue is the bank's red line and its most expensive error (Rs 2,000 extra each). The other field A numbers (automation, misroutes, cost) are reported for every model but do not decide anything.

**Why "no worse than the baseline" rather than the bank's own limit?** Scaled to 90 fraud messages, the bank's limit is at most 1 miss. **No model of the 94 meets it** (the best misses 2), so applying it would reject everything. The rule is therefore relative: it stops a new model from going backwards, but it does not certify any model as good enough on other people's wording.

### 8.4 What the rejection rule actually did

| | Models |
|---|---|
| Trained | 94 |
| Passed all five terms on validation | 94 |
| **Rejected on field A** (more than 5 of 90 fraud missed) | **71** |
| Survived, and ranked by validation cost | 23 |

The rejection changed the answer. **The cheapest models on validation were all rejected:**

| Model | Validation cost per 1,000 | Field A fraud missed (of 90) | Result |
|---|---|---|---|
| word 1–2 + char 2–5, C = 80 | **Rs 1,659** (cheapest of all 94) | 16 | Rejected |
| word 1–2 + char 2–5, C = 40 | Rs 1,699 | 16 | Rejected |
| word 1–2 + char 2–5, C = 20 | Rs 1,710 | 16 | Rejected |
| Current baseline: word 1–2, C = 10 | Rs 2,448 | 5 | The bar |
| **Pick: char 2–5, C = 5** | Rs 2,046 | **3** | **Kept, chosen** |

Without field A, the project would have chosen the Rs 1,659 model. It looks best on validation but sends 16 of 90 fraud messages to the wrong queue when someone else writes them.

**Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

**Why the cheap models fail.** Every field A fraud miss, in every model inspected, is a **"freeze my account"** message, for example *"i want my account locked out"* → ACCOUNT. Banking77 has no such intent, so the model has never seen this meaning. In training, words like "block" and "lock" mostly appear in `pin_blocked`, a CARDS intent. The models that survive are the ones whose confidence **drops** on unfamiliar text (the pick: 0.81 on validation, 0.57 on field A), so they hand these messages to a person instead of routing them confidently and wrongly. See `context/baseline/grid_run_1.md`, findings 2 and 3.

### 8.5 What field A does not tell us

- **Every model, including the pick, still fails the bank's terms on field A.** The pick misses 3 of 90 fraud messages (the limit is 1), auto-routes only 53.9% (the limit is at least 70%) and costs Rs 23,644 per 1,000 (the limit is below Rs 12,000). The five terms are met **only on Banking77-style wording**.
- **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.
- **Fixing the "freeze" gap needs new data or a guard rule**, not a different setting. No combination of features and C in the grid gets below 2 misses.
- **360 messages from 12 intents is narrow.** It covers only part of the 7 queues: no TOPUPS or CASH, and only one intent each for CHARGES, TRANSFERS and ACCOUNT. Field sample B, written by people outside the team, is meant to widen this check.

---

## 9. Diagrams

These are drawn in Mermaid, which renders on GitHub and in VS Code's Markdown preview.

### 9.1 Where every message goes

From the two public sources to the four sets. Only Banking77 train is split; everything else is held out whole.

```mermaid
flowchart LR
    subgraph SRC["Public sources"]
        B77TR["Banking77 train<br/>10,003"]
        B77TE["Banking77 test<br/>3,080"]
        C_OOS_TR["CLINC150 oos_train<br/>100"]
        C_OOS_V["CLINC150 oos_val<br/>100"]
        C_OOS_TE["CLINC150 oos_test<br/>300 picked"]
        C_TEST["CLINC150 test<br/>12 banking intents × 30"]
    end

    B77TR -->|"80%"| TRAIN["TRAINING<br/>train.csv · 8,003<br/>model learns from it"]
    B77TR -->|"20%"| VAL["VALIDATION<br/>val.csv · 2,100<br/>used to CHOOSE"]
    C_OOS_V --> VAL
    C_OOS_TR -.->|"only in 12 grid runs,<br/>none picked"| TRAIN
    C_TEST --> FA["FIELD SAMPLE A<br/>field_a.csv · 360<br/>used to REJECT"]
    B77TE --> FROZEN["FROZEN TEST<br/>frozen_test.csv · 3,380<br/>bank's VERDICT"]
    C_OOS_TE --> FROZEN

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef verdict fill:#fee2e2,stroke:#dc2626,color:#000
    class TRAIN learn
    class VAL choose
    class FA reject
    class FROZEN verdict
```

### 9.2 How the 80 / 20 split is made (`src/data.py`)

```mermaid
flowchart TD
    A["Banking77 train<br/>10,003 messages, 77 intents"] --> B["Map each intent to a queue<br/>client/intent_to_queue.csv<br/>stop if any intent has no queue"]
    B --> C["Add ids b77_00000 …<br/>normalise text: lower case, no punctuation"]
    C --> D["StratifiedGroupKFold, 5 folds, seed 42<br/>stratify = queue<br/>group = normalised text"]
    D -->|"folds 2–5"| E["train.csv<br/>8,003"]
    D -->|"fold 1"| F["Banking77 validation<br/>2,000"]
    F --> G{"Any text also<br/>in training?"}
    G -->|"yes"| STOP1["STOP: leak"]
    G -->|"no"| H["Add 100 oos_val messages<br/>queue = OUT_OF_SCOPE"]
    H --> I{"Overlap with<br/>Banking77 validation?"}
    I -->|"yes"| STOP2["STOP: leak"]
    I -->|"no"| J["val.csv<br/>2,100"]
```

### 9.3 What happens to one message inside a model

The same path is used for validation, field A and, at the end, the frozen test.

```mermaid
flowchart TD
    M["Message text"] --> V["TF-IDF vector"]
    V --> LR["Logistic regression<br/>trained on train.csv"]
    LR --> P77["77 intent probabilities"]
    P77 --> P7["Sum by queue → 7 queue probabilities<br/>top queue + its confidence"]
    P7 --> R1{"Fraud rule:<br/>P(FRAUD) ≥ rule level?"}
    R1 -->|"to_fraud"| QF["FRAUD"]
    R1 -->|"to_human and top queue ≠ FRAUD"| H1["HUMAN"]
    R1 -->|"no"| R2{"Confidence ≥ threshold?"}
    R2 -->|"no"| H2["HUMAN<br/>(this is how most out-of-scope<br/>messages are caught)"]
    R2 -->|"yes"| Q["Top queue"]
    QF --> S["Client scorer: accept.py metrics()<br/>5 terms + cost per 1,000"]
    H1 --> S
    H2 --> S
    Q --> S
```

### 9.4 Train, choose, reject, verdict: the life of one grid model

```mermaid
flowchart TD
    T["1. TRAIN<br/>fit on train.csv (8,003)"] --> SV["2. CHOOSE on validation (2,100)<br/>score 126 points:<br/>18 thresholds × 7 fraud rules"]
    SV --> PASS{"Any point passes<br/>all 5 terms?"}
    PASS -->|"no"| OUT1["Out"]
    PASS -->|"yes"| BEST["Keep the cheapest passing point<br/>(threshold + fraud rule are now FIXED)"]
    BEST --> FA["3. REJECT check on field A (360)<br/>route at that SAME fixed point<br/>no new search"]
    FA --> FR{"Fraud sent to a wrong queue<br/>more than 5 of 90?"}
    FR -->|"yes"| OUT2["Rejected<br/>(less safe than the current baseline)"]
    FR -->|"no"| POOL["Survivor"]
    POOL --> RANK["Rank survivors by VALIDATION cost<br/>ties within Rs 200 → simplest wins<br/>(field A plays no part in the ranking;<br/>it already filtered the stage 2 seeds)"]
    RANK --> WIN["Chosen model"]
    WIN -.->|"once, at v1-freeze"| FT["4. VERDICT on frozen test (3,380)<br/>accept.py test, logged"]

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef verdict fill:#fee2e2,stroke:#dc2626,color:#000
    class T learn
    class SV,BEST,RANK choose
    class FA,FR reject
    class FT verdict
```

### 9.5 The grid run in numbers

```mermaid
flowchart LR
    A["94 models trained"] -->|"all 94 pass the<br/>5 terms on validation"| B["94"]
    B -->|"field A:<br/>more than 5 of 90<br/>fraud missed"| X["71 rejected<br/>incl. the 3 cheapest:<br/>Rs 1,659–1,710, 16 missed each"]
    B -->|"5 or fewer missed"| C["23 survivors"]
    C -->|"cheapest on validation,<br/>ties → simplest"| D["Pick: char 2–5, C = 5<br/>Rs 2,046 · 3 of 90 missed<br/>threshold 0.50, to_human 0.1"]

    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    class X reject
    class D choose
```

**Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

**Colour key:** blue = training, green = choosing on validation, amber = rejecting on field A, red = the bank's verdict on the frozen test.
