# Neural model plan: candidate architectures and leakage rules

A pre-training plan for `src/neural.py` (issue D1, requirement R3). It proposes a small set of PyTorch architectures that fit what the grid already learned, and sets the rules that keep every number honest. The candidate experiments were completed and the selected neural ensemble was merged in PR #35. It has validation and field A/B results but no frozen-test result. This plan is retained as a historical design record; see `context/final_metrics.md` and DEC-016 for current results.

Plan state as of Wed 9 Dec 2026. Built from `data_flow.md`, `pipeline_overview.md`, `grid_run_1.md`, `baseline_grid.md`, `baseline_choice.md`, `metrics.md`, `issues.md` and `keyword_router.md`, plus the brief's notes in `private/repo_context.md` §8 and §10.

---

## 0. The short version

- **What the brief requires (R3).** A PyTorch classifier, train and validation loss logged every epoch, a loss curve, and a stopping rule written down **before** training. The planned model is `nn.EmbeddingBag(mode="mean")` → linear → 77 intents. An LSTM is a stretch goal.
- **What it must beat.** The grid's pick, character 2–5-grams + logistic regression at 0.50 + `to_human` 0.1: **Rs 2,046** per 1,000 on validation, 0 of 160 fraud missed, 4 of 100 OOS auto-routed, 3 of 90 fraud missed on field A. The original baseline is Rs 2,448. A model that loses is still a valid result, as long as it is reported honestly.
- **What the grid says matters most.**
  1. **Character pieces** beat words: they survive typos and word variants.
  2. **Low confidence on unfamiliar text keeps the model safe.** The pick drops from 0.81 to 0.57 on field A and hands those messages over. Overconfident models (C = 80, or calibrated ones) misroute "freeze my account" messages.
  3. **The operating point matters as much as the features.** `to_human` at 0.1 was cheapest for 75 of 94 models.
- **Recommended order:** A1 (the brief's mean-of-embeddings, as the reference), then A2 (the same model with hashed character n-grams, as the one change). A3–A5 only if time allows. A6 and A7 are listed and rejected.
- **Leakage in one line.** Everything the model learns from (vocabulary, n-gram buckets, weights, class counts) comes from `train.csv` only. Validation chooses the epoch, the architecture and the operating point. Field A only rejects. The frozen test is touched once, at the tag.

---

## 1. What each set may touch

```mermaid
flowchart TD
    TR["train.csv<br/>8,003 msgs · 77 intents"] --> VOC["Vocabulary, n-gram buckets,<br/>class counts"]
    TR --> W["Model weights<br/>(gradient steps)"]
    OT["oos_train.csv (100)"] -.->|"only in the 78-class variant"| W
    VOC --> W
    W --> PV["Probabilities on validation"]
    VAL["val.csv<br/>2,000 B77 + 100 OOS"] --> PV
    PV --> ES["Stopping epoch<br/>(validation loss, 2,000 B77 rows only)"]
    PV --> OP["Operating point<br/>126-point search, client metrics()"]
    PV --> ARCH["Architecture choice<br/>cheapest passing, Rs 200 tie band"]
    OP --> FA["field_a.csv (360)<br/>scored at the frozen point<br/>REJECT only: > 5 of 90 fraud missed"]
    FA --> FB["field_b.csv<br/>scored once, after the choice"]
    FB --> FT["frozen_test.csv (3,380)<br/>once, at v1-freeze"]
```

| Set | May be used for | Must never be used for |
|---|---|---|
| `train.csv` (8,003) | Vocabulary, n-gram hashing, embeddings, weights, class weights, label smoothing | Any reported score |
| `oos_train.csv` (100) | The 78th class in variant H2 only | Anything else |
| `val.csv` (2,100) | Validation loss per epoch, the stopping epoch, choosing between architectures, the 126-point operating-point search | Building the vocabulary; any gradient step; fitting a calibrator that then routes |
| `field_a.csv` (360) | One yes/no reject rule at the point already frozen on validation; reporting | Stopping, tuning, choosing between survivors, augmentation ideas tested on field A |
| `field_b.csv` | One score of the final choice | Anything before the choice is made |
| `frozen_test.csv` (3,380) | `accept.py test`, once, at `v1-freeze` | Everything else |

---

## 2. Leakage rules (checklist for `src/neural.py`)

Each rule names the way a leak could happen in a neural pipeline, and the guard against it.

| # | Leak path | Guard | How to check |
|---|---|---|---|
| L1 | **Vocabulary built on all data.** Words that occur only in validation or test get trained-from-scratch embeddings, or the index order encodes test words. | Build the word index from `train.csv` only. Unseen words map to a single `<unk>` id. | Assert `len(vocab)` is the same whether or not val is loaded; log the share of `<unk>` tokens per set. |
| L2 | **Character n-grams fitted on all data.** | Use the hashing trick (fixed buckets, no fitting), or build the n-gram table from `train.csv` only. | Same as L1. |
| L3 | **Pretrained vectors that saw the evaluation data.** Some public sentence encoders were fine-tuned on mixtures that include Banking77 or CLINC150. Banking77 is also a standard benchmark task in embedding leaderboards. | Default: no pretrained weights. If A5 is tried, read the model card and the training-data list first, and reject any model whose training data includes Banking77 or CLINC150. | Written check in the decision entry, with a link to the model card. |
| L4 | **OOS rows in the validation loss.** `val.csv` has 100 rows labelled `out_of_scope`, which is not one of the 77 classes. | Compute validation cross-entropy on the 2,000 Banking77 rows only (as intent accuracy already does). The OOS rows still count in `metrics()`. | Log `n` used for the loss: it must be 2,000 (2,100 only in the 78-class variant H2). |
| L5 | **Validation messages in training batches.** | The DataLoader reads `train.csv` only. The split is reused from `data/splits/`, never rebuilt. | `client/accept.py leaks` must still pass; assert no validation id is in the training DataLoader. |
| L6 | **Re-splitting breaks the duplicate grouping.** | Never re-split. If an inner holdout is ever carved out of `train.csv`, group by the same normalised text (`StratifiedGroupKFold`, seed 42), as `src/data.py` does. | Overlap check after normalisation, as in `src/data.py`. |
| L7 | **Choosing the stopping epoch, architecture and threshold on the same 2,100 messages too many times.** Each extra look flatters the winner. | Fix the candidate list and the hyperparameters **in this file, before training** (section 5). At most 6 trained configurations. Report every one, not only the best. | The results table in `results/val/neural/models.csv` lists every configuration tried. |
| L8 | **Field A used to choose.** For example, picking the epoch or the architecture with the fewest field A misses. | Field A is scored only at the point frozen on validation, and only against the fixed bar (> 5 of 90 fraud missed → reject). | The field A columns are filled after the choice and never sorted on. |
| L9 | **Augmentation that copies or paraphrases field A.** Issue C3 forbids it. Even writing "freeze my account" examples **after** reading field A bakes field A knowledge into the model. | No augmentation from field A text. Any freeze-related data or rule is tested on field B, not field A, and flagged as designed after field A. | Note in the decision entry. |
| L10 | **Calibration fitted on validation and then used for routing.** | No calibrator in the routing path (grid finding: calibration raised cost from Rs 2,046 to Rs 2,408 and field A misses from 3 to 8). If agents need readable confidences, calibrate only the displayed number, on a training holdout. | Routing uses raw softmax sums. |
| L11 | **Class weights or label smoothing from all labels.** | Compute class counts from `train.csv` only. | Print the counts; they must sum to 8,003. |
| L12 | **The frozen test overlap.** 19 training texts also appear in the frozen test (DEC-001). | Report it as a limitation, as for the baseline. Do not remove them only for the neural model, or the comparison stops being fair. | Unchanged `accept.py leaks` output. |
| L13 | **Non-reproducible runs** make "the best seed" a hidden tuning knob. | `torch.manual_seed(42)`, `numpy` and `random` seeds, `torch.use_deterministic_algorithms(True)`, one thread for the final run. Report one seed, chosen before training. | Rerun gives the same loss log. |
| L14 | **An ensemble weight tuned on validation** quietly adds another choice. | If E1 is tried, use a fixed 0.5 / 0.5 average, written down in advance. | Section 4.3. |

**Is using validation loss for stopping a leak?** It is a use of validation, and it is the one the brief asks for (R3). Validation is already the set that chooses (features, C and threshold for the baseline), so this keeps both models on equal footing. The risk is the number of looks, which L7 caps. An inner holdout grouped from `train.csv` would keep validation cleaner, but it costs 10% of the training data and departs from R3. The recommendation is to stay with validation loss and keep the candidate list short.

---

## 3. What the data and the grid imply for a neural design

| Fact (source) | Implication for the network |
|---|---|
| 8,003 training messages, 77 intents, about 100 per intent; mean 12.2 words, 95% under 30 words; 2,148 distinct words; 1.6% of validation words unseen in training (counted from `data/splits/`) | Small models. Millions of parameters would overfit. Mean-of-embeddings or a shallow CNN suits the size. |
| Character 2–5-grams beat word n-grams (`grid_run_1.md` finding 1; `baseline_choice.md`: "recognise", "recognized", "unrecognised" share pieces) | Give the network sub-word input: hashed character n-grams in the bag (fastText style). |
| Low confidence on unfamiliar text is what keeps the pick safe (finding 3: 0.81 → 0.57 on field A) | Prefer models that stay uncertain: dropout, weight decay, early stopping. Watch mean confidence on validation; a network much above 0.85 is a warning sign. |
| Calibration made routing worse (calibration finding) | Do not calibrate or temperature-scale the routing probabilities. |
| C = 80 (weak regularisation) was cheapest on validation but missed 16 of 90 field A fraud | Strong regularisation by default. Validation cost alone will favour overconfident networks. |
| OOS is met through low confidence; two confident OOS leaks (0.82, 0.93) no threshold can catch (`grid_run_1.md` §2.2) | A network does not fix this by itself. Variant H2 (78th class) or an input-side guard in `predict.py` are the levers. |
| "Freeze my account" is not a Banking77 intent (finding 2) | No architecture can learn a meaning that is absent from the data. Do not expect the network to fix the field A fraud gap. |
| `to_human` at 0.1 was cheapest for 75 of 94 models | Run the same 126-point search; do not assume the baseline's point. |
| 2-core CPU Codespace; clone-and-run in under 5 minutes (README, assessment criteria) | Training must take minutes, not hours. No GPU-sized models. |

---

## 4. Candidate architectures

All share the same tail: **logits for 77 intents → softmax → sum by queue (via `client/intent_to_queue.csv`) → 7 queue probabilities → the same `route()` and the same 126-point search**. Only the encoder changes. This keeps the comparison with the baseline clean: the decision rule is identical.

```mermaid
flowchart LR
    T["Message text"] --> N["Normalise<br/>(lower case, as accept.py)"]
    N --> TOK["Tokens: word ids<br/>(+ hashed char n-gram ids)"]
    TOK --> ENC["Encoder<br/>A1–A5"]
    ENC --> LIN["Linear → 77 logits"]
    LIN --> SM["Softmax"]
    SM --> SUM["Sum by queue<br/>7 queue probabilities"]
    SUM --> R["route(): threshold +<br/>fraud rule (+ OOS guard)"]
    R --> Q["Queue or HUMAN"]
```

### 4.1 Encoders

| ID | Architecture | Input | Size (approx.) | Why try it | Main risk |
|---|---|---|---|---|---|
| **A1** | **Mean of word embeddings** (the brief's plan): `EmbeddingBag(V, 100, mode="mean")` → dropout 0.3 → linear 100 → 77 | Word ids from `train.csv` vocabulary | V = 2,148 words × 100 ≈ 0.2 M | The required reference. Fast (seconds per epoch). Easy to explain in the viva. | Unseen words become `<unk>`, so it is fragile to new wording, like the word-only TF-IDF models. |
| **A2** | **fastText-style bag of words + character n-grams**: same `EmbeddingBag`, but each message's bag holds its word ids **plus** hashed character 2–5-gram ids (`char_wb`, as the pick) | Word ids + 2^18 hash buckets | 2^18 × 100 ≈ 26 M (or 2^17 × 64 ≈ 8 M) | The neural version of the grid's winner. Sub-words survive typos and unseen word forms. Still fast. | Large embedding table on a small dataset; needs dropout and weight decay. Hash collisions (harmless at this size). |
| **A3** | **A2 + one hidden layer**: mean bag → linear 100 → 128 → ReLU → dropout 0.3 → 77 | As A2 | A2 + 30 k | Lets features interact ("card" + "not" + "recognise"), which a linear head cannot do. | Sharper probabilities, so higher confidence on unfamiliar text (the C = 80 failure). |
| **A4** | **1D CNN over word embeddings**: embedding 100 → convolutions with widths 2, 3, 4 (64 filters each) → max-pool → dropout 0.5 → 77 | Word ids, padded | ≈ 0.4 M | Word order inside short phrases ("not received" vs "received"), which bags ignore. | Pad to 32 tokens (95% of messages are under 30 words) and mask; slower; same `<unk>` weakness as A1 unless character input is added. |
| **A5** | **BiGRU (stretch, as the brief allows)**: embedding 100 → 1-layer bidirectional GRU 64 → final states → 77 | Word ids, **packed sequences** | ≈ 0.1 M | The brief's stretch goal. Captures negation and order. | **The padding trap:** read the state at each message's true last word (`pack_padded_sequence`), never at the padded end. Slowest on CPU. Often loses to the bag on short texts, which is a valid result. |
| A6 | Frozen pretrained sentence encoder + linear head | Pretrained embeddings | 20–100 M (frozen) | Brings outside knowledge of language, which could help with unseen wording. | **Leakage (L3):** many public encoders were trained on data that includes Banking77 or CLINC150. Download size breaks the 5-minute clone-and-run. **Rejected by default.** Try only with a checked model card, and say so in the decision. |
| A7 | Fine-tuned transformer (DistilBERT and similar) | Sub-word tokens | 66 M+ | Strongest on Banking77 in the literature. | Hours per epoch on a 2-core CPU, same L3 risk, cannot be cloned and run in 5 minutes. **Rejected.** |

### 4.2 Output heads (independent of the encoder)

| ID | Head | Why | Note |
|---|---|---|---|
| **H1** | **77 intents, summed into queues** (default) | Same as the baseline, so the comparison changes one thing only. Keeps the fine distinctions. | Default for every encoder. |
| H2 | **78 classes: 77 intents + `OUT_OF_SCOPE`** trained on `oos_train.csv` | Targets the confident OOS leaks. The OOS rule then applies: P(OOS) > best queue → HUMAN. | Only 100 OOS examples against 8,003. Mixed results in the grid's stage 2. Validation loss then uses all 2,100 rows. |
| H3 | **7 queues directly** | The brief lists it as a valid alternative. Fewer, larger classes. | Loses the sum-over-intents effect, where several FRAUD intents together can outweigh one CHARGES intent. |
| H4 | **77 intents + an auxiliary FRAUD yes/no head** (multi-task, loss = CE + 0.5 × BCE) | Gives a direct P(FRAUD) for the fraud rule, trained on the 639 fraud messages. | Adds a choice (the 0.5 weight) that must be fixed in advance (L7). Try only after A1/A2. |

### 4.3 Ensemble (only if both models pass)

| ID | Idea | Rule |
|---|---|---|
| E1 | Average the queue probabilities of the best network and the grid's pick | Fixed 0.5 / 0.5 weights, written down now (L14). Then a fresh 126-point search, because averaging changes the confidence scale. |

---

## 5. Training setup, fixed before training (L7)

| Setting | Value | Why |
|---|---|---|
| Loss | Cross-entropy on 77 intents (78 for H2) | Matches the label; softmax gives the probabilities the router needs |
| Optimiser | Adam, learning rate 1e-3, weight decay 1e-5 | Standard, little tuning needed |
| Batch size | 64 | Small data, stable on CPU |
| Dropout | 0.3 (0.5 for A4) | Keeps probabilities moderate (section 3) |
| Maximum epochs | 30 | Bounds training time |
| Validation loss | Cross-entropy on the 2,000 Banking77 validation rows (L4) | OOS rows have no intent label in H1 |
| **Stopping rule** | **Stop when validation loss has not improved by at least 0.001 for 3 epochs in a row. Keep the weights from the epoch with the lowest validation loss. Stop at 30 epochs at most.** | Written before training, as R3 requires. Goes in the README with the epoch where it stopped. |
| Seed | 42 everywhere; deterministic algorithms; one thread for the final run (L13) | Reproducible loss log |
| Vocabulary | Words in `train.csv`, minimum count 1; `<pad>` = 0, `<unk>` = 1 (L1) | Matches the pick (`min_df` 1) |
| Character n-grams (A2, A3) | `char_wb` 2–5, hashed into 2^18 buckets (L2) | Same n-grams as the pick; no fitting |
| Class weights | None | The grid found balanced weights cheaper but less safe (finding 7) |

**Logged every epoch** to `results/val/neural/<config>_loss.csv`: epoch, train loss, validation loss, training intent accuracy, validation intent accuracy, mean validation confidence, seconds. The curve goes to `results/val/neural/<config>_loss.png`.

**Saved:** best-epoch weights, vocabulary and hashing settings in `models/neural_<config>.pt`, so `predict.py` can load them without retraining (R7).

---

## 6. How a network is chosen (same protocol as the grid)

1. **Train** each configuration on `train.csv` with the fixed setup and stopping rule.
2. **Save** queue probabilities on validation (`results/val/neural/<config>_probs.csv`).
3. **Search** the same 126 operating points (thresholds 0.10–0.95 × 7 fraud rules) with the client's `metrics()`. Keep the cheapest point that passes all five terms. No passing point → out.
4. **Freeze** that point. Score field A **at that point**. Reject if more than **5 of 90** fraud messages go to a wrong queue (the same bar as the grid, `FIELD_A_MAX_FRAUD_MISSED = 5`).
5. **Among survivors**, take the cheapest on validation. Within Rs 200 per 1,000 counts as a tie; the simplest wins (A1 < A2 < A3 < A4 < A5).
6. **Compare** with the grid's pick at **each model's own point**. The neural model replaces the baseline only if it is more than Rs 200 cheaper **and** no worse on field A fraud (3 of 90). Otherwise the pick stays, and the network is reported as the comparison R3 asks for.
7. **Record** a `docs/DECISIONS.md` entry (PROVE format) with at least three alternatives and their numbers (R4).
8. **Field B and the frozen test** come only after this choice, once each.

**Candidate list (at most 6 trained configurations):**

| Run | Encoder | Head | Purpose |
|---|---|---|---|
| 1 | A1 | H1 | Required reference (R3) |
| 2 | A2 | H1 | One change: character n-grams |
| 3 | A3 | H1 | Only if run 2 passes: does a hidden layer help or overfit? |
| 4 | best of 1–3 | H2 | Only if the OOS margin is the binding term |
| 5 | A5 | H1 | Stretch goal; report even if it loses |
| 6 | E1 | — | Only if a network survives step 4 |

---

## 7. What to report beyond the five terms

| Measure | Why | Set |
|---|---|---|
| Train and validation loss curve, stopping epoch | R3 | Validation |
| Intent accuracy (2,000 rows) | The vendor's 93% claim is about intents | Validation |
| Training intent accuracy at the stopping epoch | Comparable with the grid's `train_intent_acc` (pick 98.4%, all 94 models 96.6% to 100%, about 10 points above validation). Report only; it does not choose | Training |
| Mean confidence on validation and on field A | Shows whether the network keeps the "unsure on unfamiliar text" behaviour (section 3). Report only; it does not choose. | Validation, field A |
| `<unk>` share per set | Shows how much new vocabulary each set brings | All |
| Training seconds per epoch on the Codespace | README timing and the 5-minute rule | — |

---

## 8. Known limits of this plan

- **One split, no error bars.** Differences under Rs 200 per 1,000 are noise; one fraud miss moves cost by about Rs 971.
- **Validation is used three times** (stopping, architecture, operating point). The short candidate list (L7) limits the bias but does not remove it. Field B is the clean check.
- **Field A is no longer fully independent.** It has shaped the grid's search. Using the same reject bar here keeps the comparison fair but adds to that.
- **No architecture fixes the "freeze my account" gap.** It is a data gap. The fix is a change request or a guard in `predict.py`, tested on field B (issue C3).
- **OOS rests on 100 messages.** 4 of 100 is consistent with 5 to 30 of 300 on the frozen test.
