# Baseline grid: a staged search over the TF-IDF plus logistic regression choices

**Status: finished Wed 9 Dec 2026 (94 models, 17.5 minutes). Results in section 9.** The results were filled from the grid's output files. This is the search record, not the current decision: DEC-014 selected character 2–5-grams, C = 5, threshold 0.50, `to_human` at 0.1. The draft in section 9.8 was superseded by `docs/DECISIONS.md` DEC-014. Current scores and frozen-test results are in `context/final_metrics.md` and the root README.

This page sets out a systematic search over the choices listed in `context/baseline/baseline_choice.md`. It covers what is searched, why the search is staged instead of exhaustive, how the winner is picked, how the run survives interruption, and where every number is written.

---

## 1. Why staged, not every combination

The full set of choices that need retraining:

| Dimension | Options | Count |
|---|---|---|
| Text preprocessing | none · Snowball stemming · WordNet lemmatization (with parts of speech) · spaCy lemmatization | 4 |
| Feature set | word (1,1) · (1,2) · (1,3); character (2,4) · (2,5) · (3,5); each word set combined with each character set | 15 |
| `sublinear_tf` | on · off | 2 |
| `min_df` | 1 · 2 · 3 | 3 |
| Labels | 77 intents · 7 queues · intents plus an out-of-scope class | 3 |
| `C` | 0.3 · 1 · 3 · 10 · 30 · 100 | 6 |
| `class_weight` | none · balanced | 2 |
| `penalty` | l2 · l1 | 2 |
| Calibration | none · sigmoid · isotonic | 3 |

4 × 15 × 2 × 3 × 3 × 6 × 2 × 2 × 3 = **77,760 models**. At 15 to 40 seconds each, that is about three weeks of computing, against a freeze tomorrow. Even if it could run, scoring tens of thousands of setups on the same 2,100 validation messages would crown a winner partly by luck: one fraud miss alone moves the cost by Rs 971 per 1,000. The brief's PROVE loop asks for one change at a time for exactly this reason.

The staged grid below searches the dimensions that matter most first, then refines around the best results. Dimensions already measured as having almost no effect are fixed: `sublinear_tf` (Rs 2 difference) and l1 against l2 (slow, and not expected to beat l2 on cost).

---

## 2. What stays fixed in every run

| Setting | Value | Why |
|---|---|---|
| Training data | `data/splits/train.csv` (8,003 messages) | The committed split (DEC-001) |
| Choosing set | `data/splits/val.csv` (2,100, with the 100 out-of-scope) | The only set we may tune on |
| Checking set | `data/field_a.csv` (360, 90 fraud) | Used only to reject, never to pick |
| Frozen test | **not touched** | Run once per system at `v1-freeze` |
| Scoring | the client's own `metrics()` from `client/accept.py`, imported unchanged | Every number is the bank's number |
| `sublinear_tf` | True | Measured: no effect |
| `penalty`, `solver` | l2, `lbfgs` | Default; l1 is slow |
| `max_iter`, `random_state` | 3,000, 42 | Convergence and reproducibility |
| `stop_words` | None | `'english'` removes "not" and "didn't", which are fraud signals |

---

## 3. The stages

### Stage 1: preprocessing × features × C (72 models)

| Dimension | Values |
|---|---|
| Preprocessing | none · WordNet lemmatization with part-of-speech tags |
| Feature set | word (1,1) · word (1,2) · char (2,5) · word (1,1) + char (2,5) · word (1,2) + char (2,5) · word (1,2) + char (3,5) |
| C | 3 · 5 · 10 · 20 · 40 · 80 |
| Fixed | 77 intents, `class_weight=None`, `min_df=1`, no calibration |

2 × 6 × 6 = **72 models**.

- Preprocessing applies to the **word** features only. Character features always read the raw text: lemmatizing before character n-grams would remove the pieces they rely on.
- **Snowball stemming is not searched.** Checked before planning, it does not merge British and American spellings ("recognise" → `recognis`, "recognize" → `recogn`) and leaves "stole" and "stolen" apart. WordNet lemmatization with part-of-speech tags maps both "stole" and "stolen" to "steal", so it covers the same idea better.
- spaCy lemmatization is left out: it needs a large model download, and WordNet covers the same idea.
- **C is 3, 5, 10, 20, 40 and 80, spaced roughly evenly on a log scale.** C works by multiplication: doubling C halves the regularisation strength, so going from 1 to 10 changes the model far more than going from 70 to 80. Earlier one-off runs set the edges. C = 1 passed nowhere (probabilities too flat), C = 10 passes, and C = 100 overfit on field sample A (16 of 90 fraud missed). 3 and 5 find where the model starts to pass; 10 and 20 cover the likely sweet spot; 40 and 80 find where field A starts to break, and the field A rejection rule drops any setup that does.

### Stage 2: refine the best 3 (21 new models)

The three cheapest passing setups from stage 1 (distinct preprocessing and feature combinations), each crossed with:

| Dimension | Values |
|---|---|
| Labels | 77 intents · 77 intents plus an out-of-scope class (from the 100 training messages) |
| `class_weight` | None · balanced |
| `min_df` | 1 · 2 |

3 × 2 × 2 × 2 = **24 setups**. In each set of 8, one (77 intents, no class weight, `min_df=1`) is the stage 1 run itself and is reused, so **21 new models** are trained.

**Training directly on the 7 queues is not searched.** Every training message carries one of 77 intents, and the bank's map turns intents into queues. Training on the intents keeps that finer information: the model learns 77 sharp boundaries, and the queue probabilities are added up afterwards. Training on 7 queues would collapse, for example, 21 different CARDS intents into one label and throw that information away. The earlier one-off measurement agrees: on 7 queues the baseline needed threshold 0.80, sat exactly on the out-of-scope limit and cost Rs 3,876 per 1,000, against Rs 2,448 on 77 intents (`context/baseline/baseline_choice.md`, section 3).

With the out-of-scope class, a message goes to HUMAN whenever P(OUT_OF_SCOPE) is higher than every queue's probability.

### Stage 3: sigmoid calibration on the best 1 (1 new model)

The single best setup after stage 2, compared with and without **sigmoid calibration** (Platt scaling). The uncalibrated version is already trained and reused, so this is **1 new model**.

- **Why calibrate:** the baseline is underconfident. Messages it rates 0.50–0.55 are wrong only 9.7% of the time on validation. Calibration makes "0.7" mean "right 7 times in 10", so the confidence shown to agents can be read literally, and the threshold can follow the bank's cost model (auto-route when the chance of being wrong is below 12/40 = 30%).
- **How:** `CalibratedClassifierCV(method='sigmoid', cv=3)` **on the training data only**. Each of 3 models is trained on two-thirds of the training set, and an S-shaped correction curve per intent is learned on the remaining third. The three corrected models are averaged, so the fit costs about 3 times a normal one. Validation is never used, so it stays a fair choosing set.
- **Why sigmoid and not isotonic:** sigmoid fits two numbers per intent, which suits intents with only 25–30 training messages per fold. Isotonic fits a free-form staircase, which needs much more data per intent and can overfit with 77 small classes.
- **What to expect:** routing changes little, because calibration mostly relabels confidence rather than changing which queue wins. The best threshold is chosen again and will probably move up towards 0.70.

### The decision layer, for every model (no retraining)

Every model's queue probabilities are scored at **126 operating points**: 18 thresholds (0.10 to 0.95 in steps of 0.05) × 7 fraud rules (none; `to_fraud` at 0.2, 0.3 or 0.4; `to_human` at 0.1, 0.2 or 0.3). The routing logic is the same as `src/sweep.py`.

**Totals:** 72 + 21 + 1 = **94 models trained**, and 94 × 126 = **11,844 scored operating points**.

---

## 4. How the winner is picked

For each model, its own **best operating point** is the cheapest of its 126 points that passes all five terms on validation. Each model gets its own threshold, as the brief requires.

Across models:

1. **Pass on validation:** all five terms, with the validation limits (fraud at most 2 of 160, out of scope at most 10 of 100, misroutes at most 3%, auto-routed at least 70%, cost below Rs 12,000).
2. **Reject on field sample A:** drop any model that misses more fraud on field A, at its best validation point, than the current baseline (5 of 90). In the earlier one-off check, C = 100 was such a setup (16 of 90 missed). Field A is used only here, never to rank.
3. **Rank by validation cost.** Setups within **Rs 200 per 1,000** of the cheapest count as tied, since that is about 10 misroutes and within the noise of one split.
4. **Break ties by simplicity:** no extra dependency beats lemmatization, smaller C beats larger, fewer features beat more, and no calibration beats calibration.

The doc will show the **top 10**, not just the winner, so the decision log can name at least three alternatives with their numbers (requirement R4).

---

## 5. Checkpoints: continuing after an interruption

The grid can run for up to an hour, so every finished model is saved before the next one starts.

- **One row per finished model** is appended to `results/val/grid/models.csv` and flushed to disk at once. The row holds the setup, its best validation point and its field A check.
- **All 126 operating points** of that model are appended to `results/val/grid/points.csv` in the same step.
- **Each model has a key** made from its stage and settings, such as `s1|lemma|word12+char25|C=10|intent|cw=none|min_df=1|cal=none`.
- **On start, the script reads `models.csv` and skips every key already there.** Rerunning the same command continues where it stopped. A model interrupted halfway is simply retrained.
- **Stages 2 and 3 rebuild their candidate lists from `models.csv`,** so a resumed run picks the same top 3 and top 1 as an uninterrupted one.
- **The preprocessed texts** (the lemmatized version of every message) are computed once and cached in `results/val/grid/cache_<preprocessing>.csv`, so a restart does not redo the slow part-of-speech tagging.
- **To start fresh,** delete `results/val/grid/`.
- **Parallel runs:** models are trained **3 at a time** with `joblib`, which comes with scikit-learn. Results are written by the main process as each model finishes, so no two writes overlap. The machine has 4 physical cores and about 6 GB of free memory, so 3 jobs leave one core and some memory free for other work. Each job is limited to a single maths thread, so the jobs do not compete for cores. On a 2-core Codespace, use 1 or 2 jobs.

---

## 6. Files

| File | What it is |
|---|---|
| `src/grid.py` | The grid: stages, decision layer, checkpoints. Committed, so every result carries a commit hash. |
| `results/val/grid/models.csv` | One row per model: settings, best validation point and its five terms, field A at that point, time taken, and intent accuracy on training (`train_intent_acc`) and on the Banking77 part of validation (`val_intent_acc`), reported only |
| `results/val/grid/points.csv` | All 126 operating points of every model |
| `results/val/grid/cache_*.csv` | Preprocessed texts (can be deleted and rebuilt) |
| `requirements.txt` | Gains `nltk` |
| `setup.sh` | Gains a one-time download of the NLTK data (`wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`) |

Run from the repository root:

```
python src/grid.py            # runs or resumes all three stages, 3 models at a time
python src/grid.py --jobs 2   # fewer parallel models, for a 2-core Codespace
```

---

## 7. Expected run time

| Stage | Models | Serial | 3 at a time (used) |
|---|---|---|---|
| Preprocessing cache | | about 1 min | about 1 min |
| 1 | 72 | about 35 to 45 min | about 13 to 18 min |
| 2 | 21 | about 13 min | about 5 min |
| 3 | 1 (3 fits inside) | about 2 min | about 2 min |
| **Total** | **94** | **about 50 to 60 min** | **about 20 to 25 min** |

These are estimates from the single-model timings so far: 3 seconds for unigrams, 18 for word pairs, 36 for word plus character.

---

## 8. Limits to keep in mind

- **One split, no error bars.** Even 94 models on 2,100 messages can produce a lucky winner; the Rs 200 tie band and the field A rejection limit this but do not remove it.
- **Stage 1's choices shape stage 2.** A setup that would win only with, say, `min_df=2` but ranked fourth in stage 1 is never tried. This is the cost of staging.
- **Field sample A has no out-of-scope messages** and only 12 intents.
- **The winner must still be confirmed** by the 30-error reading (requirement R5) before it becomes "the one change".

---

## 9. Results

Run on Wed 9 Dec 2026, 3 models at a time: **94 models in 17.5 minutes**, with no interruptions. All numbers come from `results/val/grid/models.csv` (one row per model) and `results/val/grid/points.csv` (126 operating points per model), scored with the client's own `metrics()`. The grid is deterministic, so committing `src/grid.py` together with `results/val/grid/` ties these numbers to their code; no rerun is needed.

### 9.1 The headline

| | Current baseline (settings.py) | **Pick: character 2–5-grams, C = 5** | Cheapest qualifying: word (1,1) + character 2–5, C = 3 |
|---|---|---|---|
| Operating point | 0.55, `to_fraud` at 0.3 | 0.50, `to_human` at 0.1 | 0.55, `to_human` at 0.2 |
| Validation: auto-routed | 83.1% | 86.8% | 86.2% |
| Validation: misroutes | 1.3% | 1.3% | 0.8% |
| Validation: fraud missed (of 160) | 0 | 0 | 0 |
| Validation: out of scope auto-routed (of 100) | 5 | 4 | 4 |
| **Validation: cost per 1,000** | **Rs 2,448** | **Rs 2,046** | **Rs 1,943** |
| Field A: auto-routed | 46.1% | 53.9% | 52.2% |
| Field A: fraud missed (of 90) | 5 | **3** | **3** |
| **Field A: cost per 1,000** | **Rs 35,911** | **Rs 23,644** | **Rs 23,622** |
| Features | 20,754 | 18,966 | 21,095 |

- **Every one of the 94 models passes all five terms on validation.** On validation alone, the choice barely matters.
- **Only 23 of 94 survive the field A check** (at most 5 of 90 fraud missed). Field sample A, not validation, is what separates the setups.
- The pick saves **Rs 402 per 1,000 on validation** and **a third of the field A cost** against the current baseline, and misses 3 fraud messages on field A instead of 5. **Field A still fails the 70% automation term** for every setup that passes the field A fraud check (best 64.7%, the pick 53.9%). The 15 setups that reach 70% on field A all miss 10 to 20 of 90 fraud messages. **On field A no model passes the fraud term (limit 1 of 90; best 2), the misroute term (best 5.9%) or the cost term (best Rs 18,822)**; out of scope cannot be measured there. See `context/baseline/grid_run_1.md`, section 2.1.
- **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

### 9.2 Stage 1: preprocessing × features × C (72 models)

**Validation cost per 1,000 at each model's own best operating point (all pass):**

| Preprocessing | Features | C = 3 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|
| none | word (1,1) | 2,293 | 2,048 | 2,046 | 2,219 | 2,290 | 2,528 |
| none | word (1,2) | 2,550 | 2,478 | 2,385 | 2,236 | 2,156 | 2,027 |
| none | char (2,5) | 2,152 | **2,046** | 1,987 | 2,920 | 2,863 | 2,964 |
| none | word (1,1) + char (2,5) | **1,943** | 1,950 | 1,874 | 1,808 | 1,994 | 2,074 |
| none | word (1,2) + char (2,5) | 1,834 | 1,777 | 1,747 | 1,710 | 1,699 | 1,659 |
| none | word (1,2) + char (3,5) | 1,859 | 1,811 | 1,798 | 1,710 | 1,718 | 1,710 |
| lemma | word (1,1) | 2,470 | 2,208 | 2,996 | 3,048 | 3,280 | 3,621 |
| lemma | word (1,2) | 2,630 | 3,318 | 3,250 | 3,145 | 2,410 | 3,194 |
| lemma | char (2,5) | *same as none* | | | | | |
| lemma | word (1,1) + char (2,5) | 2,053 | 2,030 | 2,739 | 2,825 | 3,078 | 3,080 |
| lemma | word (1,2) + char (2,5) | 1,960 | 1,838 | 1,796 | 1,808 | 1,804 | 1,749 |
| lemma | word (1,2) + char (3,5) | 1,960 | 1,954 | 1,827 | 1,840 | 1,781 | 1,827 |

**Field A fraud missed (of 90) at that same point. A setup qualifies at 5 or fewer:**

| Preprocessing | Features | C = 3 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|
| none | word (1,1) | 9 | 12 | 9 | 8 | 7 | 7 |
| none | word (1,2) | 7 | 7 | **4** | 7 | 10 | 14 |
| none | char (2,5) | **3** | **3** | 6 | 6 | 10 | 10 |
| none | word (1,1) + char (2,5) | **3** | 6 | 6 | 7 | **5** | 7 |
| none | word (1,2) + char (2,5) | 12 | 16 | 16 | 16 | 16 | 16 |
| none | word (1,2) + char (3,5) | 10 | 15 | 15 | 16 | 17 | 20 |
| lemma | word (1,1) | **4** | 6 | 7 | 8 | **4** | **2** |
| lemma | word (1,2) | **4** | **5** | 6 | 7 | **4** | 8 |
| lemma | word (1,1) + char (2,5) | 6 | **4** | 11 | 8 | **5** | **5** |
| lemma | word (1,2) + char (2,5) | **4** | 11 | 11 | 8 | 10 | 13 |
| lemma | word (1,2) + char (3,5) | **4** | **5** | 13 | 9 | 13 | 15 |

**What stage 1 shows:**

1. **The cheapest setups on validation are the least robust.** Word (1,2) + character n-grams without lemmatization reaches Rs 1,659 on validation, but misses 12 to 16 fraud messages on field A at every C. More features and weaker regularisation fit Banking77's phrasing more tightly. This is the C = 100 trap from the one-off check, now seen across a whole family of setups.
2. **Small C is safer.** Almost every qualifying setup has C = 3 or 5. As C grows, field A fraud misses rise, for example character n-grams from 3 to 10.
3. **Character features help.** The two best field A results (3 of 90) both use character 2–5-grams.
4. **Lemmatization helps the word (1,2) + character setups survive field A** at C = 3 (4 missed against 12 without it), but makes word-only setups more expensive on validation. It is not a clear win.
5. **A wasted set of runs:** for character n-grams alone, "lemma" is identical to "none", because lemmatization applies only to word features. The 6 "lemma, char (2,5)" models duplicate the "none" ones and should be skipped in a rerun.

### 9.3 Stage 2: refining the best 3 (21 new models)

Stage 2 started from the three cheapest **qualifying** stage 1 setups with distinct preprocessing and features:

| Starting setup | Validation cost | Field A fraud missed |
|---|---|---|
| none, word (1,1) + char (2,5), C = 3 | Rs 1,943 | 3 |
| lemma, word (1,2) + char (3,5), C = 5 | Rs 1,954 | 5 |
| lemma, word (1,2) + char (2,5), C = 3 | Rs 1,960 | 4 |

| Change | Validation cost | Field A fraud missed | Verdict |
|---|---|---|---|
| `class_weight='balanced'` (all 12 runs) | Rs 1,823–1,948 | **9 to 13** | Rejected every time: cheaper on validation, much worse on field A fraud |
| `min_df=2` with no class weight (6 runs) | Rs 1,890–1,983 | 5 to 10 | No gain; often worse on field A |
| Out-of-scope class with no class weight, `min_df=1` (3 runs) | Rs 1,834–1,996 | 3 / 6 / 7 | Mixed. Best case: lemma word (1,2) + char (2,5), C = 3 at Rs 1,966, 3 missed, only 3 out of scope auto-routed. |

**Stage 2 found nothing that beats stage 1 by more than the Rs 200 tie band.** Only 4 of its 21 models qualify. Balanced class weights and `min_df=2` should be dropped from future searches.

### 9.4 Stage 3: sigmoid calibration (1 new model)

Stage 3 started from the pick after stages 1 and 2 (character 2–5-grams, C = 5):

| | Uncalibrated | Sigmoid calibration |
|---|---|---|
| Best point | 0.50, `to_human` 0.1 | 0.60, `to_human` 0.1 |
| Validation cost | Rs 2,046 | Rs 2,408 |
| Out of scope auto-routed | 4 | 9 |
| Field A fraud missed | 3 | **8** (rejected) |
| Field A cost | Rs 23,644 | Rs 52,089 |
| Training time | 36 s | 47 s |

**Calibration made it worse on every count.** It is not used. If the helpdesk needs honest confidence numbers, that is a separate step to measure on its own later.

### 9.5 The top 10 that qualify

Ranked by validation cost; all pass the five terms on validation and miss at most 5 of 90 fraud on field A.

| # | Setup | Point | Val auto | Val misroutes | Val OOS | **Val cost** | FA auto | **FA fraud** | **FA cost** |
|---|---|---|---|---|---|---|---|---|---|
| 1 | none, word (1,1) + char (2,5), C = 3 | 0.55, `to_human` 0.2 | 86.2% | 0.8% | 4 | **1,943** | 52.2% | 3 | 23,622 |
| 2 | lemma, word (1,2) + char (3,5), C = 5, `min_df`=2 | 0.50, `to_human` 0.1 | 88.8% | 1.7% | **10** | 1,952 | 59.7% | 5 | 35,167 |
| 3 | lemma, word (1,2) + char (3,5), C = 5 | 0.50, `to_human` 0.1 | 88.5% | 1.6% | 8 | 1,954 | 58.3% | 5 | 35,222 |
| 4 | lemma, word (1,2) + char (3,5), C = 3 | 0.50, `to_human` 0.2 | 87.0% | 1.2% | 4 | 1,960 | 53.3% | 4 | 29,600 |
| 5 | lemma, word (1,2) + char (2,5), C = 3 | 0.50, `to_human` 0.2 | 87.0% | 1.2% | 4 | 1,960 | 54.2% | 4 | 29,500 |
| 6 | lemma, word (1,2) + char (2,5), C = 3, OOS class | 0.50, `to_human` 0.2 | 86.5% | 1.0% | **3** | 1,966 | 50.8% | **3** | 24,122 |
| 7 | lemma, word (1,2) + char (2,5), C = 3, OOS class, `min_df`=2 | 0.40, `to_human` 0.1 | 90.5% | 2.3% | 9 | 1,981 | 64.4% | 5 | 34,822 |
| 8 | lemma, word (1,2) + char (2,5), C = 3, `min_df`=2 | 0.40, `to_human` 0.1 | 90.6% | 2.4% | 9 | 1,983 | 64.7% | 5 | 34,789 |
| 9 | none, word (1,1) + char (2,5), C = 40 | 0.75, `to_human` 0.1 | 87.2% | 1.3% | 8 | 1,994 | 56.1% | 5 | 35,156 |
| 10 | lemma, word (1,1) + char (2,5), C = 5 | 0.50, `to_human` 0.1 | 89.4% | 2.1% | **10** | 2,030 | 62.2% | 4 | 29,089 |
| **pick** | **none, char (2,5), C = 5** | **0.50, `to_human` 0.1** | **86.8%** | **1.3%** | **4** | **2,046** | **53.9%** | **3** | **23,644** |

All the top 10 are within Rs 200 of each other on validation: about 10 misroutes, the noise of one split. Several sit on or near the out-of-scope limit (10 of 100), leaving no margin for the frozen test.

### 9.6 The pick, and why

**Rule (section 4):** pass on validation, at most 5 field A fraud misses, then the simplest setup within Rs 200 of the cheapest (Rs 1,943, so up to Rs 2,143).

**Pick: character 2–5-grams only, no lemmatization, C = 5, 77 intents, no class weight, `min_df` 1, no calibration, at threshold 0.50 with `to_human` at 0.1.**

- It is the simplest setup in the tie band: one vectorizer, no extra dependency, no out-of-scope class.
- It has margin on every validation term: 0 of 160 fraud (limit 2), 4 of 100 out of scope (limit 10), 1.3% misroutes (limit 3%), 86.8% auto-routed (limit 70%).
- It shares the best field A fraud result (3 of 90) and costs Rs 23,644 on field A, within Rs 22 of the cheapest. **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.
- **The closest alternative** is word (1,1) + char (2,5), C = 3: Rs 103 cheaper on validation (about 5 misroutes, inside the noise) with the same field A result, but with a second vectorizer. Either is defensible. The simplicity rule picks character n-grams alone.

**What the pick does not fix:** field A auto-routing stays at about 54%, against the 70% term. On other people's wording the model is still unsure about almost half the messages. This is the main finding for the client's third claim, and the most important lead for the one change after reading 30 errors.

**Training intent accuracy (added 11 Dec 2026, reported only).** The 94 models were refitted to fill in `train_intent_acc`; every other column is unchanged (log: `results/val/grid/run_acc.log`).

| | Pick | Closest alternative | Original baseline setup | Validation-cheapest |
|---|---|---|---|---|
| Training intent accuracy | 98.4% | 98.94% | 99.91% | 100% |
| Validation intent accuracy | 89.25% | 90.0% | 88.25% | 90.1% |

Across all 94: training 96.6% to 100% (median 99.75%; 29 models at 99.9% or above), validation 87.1% to 90.85%. Mean training accuracy by C: 98.8% (3), 99.3% (5), 99.7% (10), 99.8% (20), 99.9% (40), 99.95% (80), while validation stays at 89.4% to 89.8%. Higher C fits training more closely without helping held-out accuracy, which matches finding 4 (small C is safer).

### 9.7 Lessons for the decision log

1. **The `to_human` fraud rule beats `to_fraud`** for 75 of 94 models. Sending fraud-looking messages to a person (Rs 12) is cheaper than sending them to FRAUD and risking a misroute (Rs 40). The current `settings.py` uses `to_fraud` at 0.3.
2. **Validation cost and robustness pull apart.** The validation-cheapest family (word (1,2) + char, any C) fails field A badly. Choose with the field A check, not validation cost alone.
3. **Keep C small (3–5)** with character features.
4. **Drop from future searches:** balanced class weights, `min_df=2`, sigmoid calibration, and "lemma" with character-only features.
5. **Selection effect:** the best of 94 models on one validation set is optimistic, and field A was used to reject 71 of them and to filter the stage 2 seeds, so it is no longer a fully independent check. Field sample B, gathered by the team, is the next honest test.

### 9.8 Draft decision entry (to be reviewed and numbered in `docs/DECISIONS.md`)

> **DEC-0xx Baseline features and operating point from the staged grid (DRAFT)**
> - **Date and owner:** Wed 9 Dec 2026, Baseline and Operating-Point Owner. **Reviewed by:** <name>, in pull request <#n>.
> - **P, Partition:** validation `data/splits/val.csv` (2,100, 160 fraud, 100 out of scope); trained on `data/splits/train.csv` (8,003).
> - **R, Reference first:** current baseline (word 1–2-grams, C = 10, 0.55 + `to_fraud` 0.3): Rs 2,448 on validation; field A 5 of 90 fraud missed, Rs 35,911 (`results/val/baseline.json`, `results/field/a_baseline.json`).
> - **O, One change:** character 2–5-grams instead of word 1–2-grams, C = 5, at 0.50 + `to_human` 0.1: Rs 2,046 on validation, 0 of 160 fraud, 4 of 100 out of scope (`results/val/grid/models.csv`).
> - **V, Verify:** field A 3 of 90 fraud missed, Rs 23,644 per 1,000, 53.9% auto-routed (still below 70%). Field A was not used to tune the operating point, but it is not an independent test of the pick: the grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so these numbers are somewhat optimistic. Field sample B is the next honest check.
> - **Alternatives eliminated:** (1) word (1,1) + char (2,5), C = 3: Rs 1,943, same field A, a second vectorizer for a gain inside the noise; (2) word (1,2) + char (2,5), C = 80: Rs 1,659 on validation but 16 of 90 fraud missed on field A; (3) balanced class weights: 9 to 13 fraud missed on field A; (4) sigmoid calibration: Rs 2,408, 8 fraud missed on field A; (5) lemmatized word (1,2) + char (3,5), C = 5: Rs 1,954, but 8 of 100 out of scope auto-routed, close to the limit.
> - **E, Explain and record:** Rs 402 per 1,000 cheaper on validation and about a third cheaper on field A, with fewer fraud misses on other people's wording, using one vectorizer and no new dependency.
> - **What would change this decision:** field sample B showing more fraud misses than the current baseline; the 30-error reading pointing at a cause character n-grams cannot address; or the neural model beating it at its own operating point.

---

## 10. How the grid was trimmed

The grid was narrowed in five steps, each agreed before anything ran. They are recorded here so the decision log can show what was considered and why it was left out.

### The starting point: every combination

| Dimension | Options | Count |
|---|---|---|
| Text preprocessing | none · Snowball stemming · WordNet lemmatization · spaCy lemmatization | 4 |
| Feature set | word (1,1) · (1,2) · (1,3); character (2,4) · (2,5) · (3,5); each word set combined with each character set | 15 |
| `sublinear_tf` | on · off | 2 |
| `min_df` | 1 · 2 · 3 | 3 |
| Labels | 77 intents · 7 queues · intents plus an out-of-scope class | 3 |
| C | 0.3 · 1 · 3 · 10 · 30 · 100 | 6 |
| `class_weight` | none · balanced | 2 |
| `penalty` | l2 · l1 | 2 |
| Calibration | none · sigmoid · isotonic | 3 |
| Decision layer (no retraining) | 18 thresholds × 7 fraud rules | 126 |

**77,760 models**, about three weeks of computing, with a high risk of a lucky winner on one validation set. Rejected as infeasible before the freeze.

### Step 1: the first staged plan (107 models)

| Stage | Search | New models |
|---|---|---|
| 1 | 3 preprocessing (none, Snowball, WordNet) × 6 feature sets × C (3, 10, 30, 100) | 72 |
| 2 | best 3 × 3 labels (77 intents, 7 queues, intents plus out of scope) × 2 class weights × 2 `min_df` | 33 |
| 3 | best 1 × calibration (sigmoid, isotonic) | 2 |

Fixed or left out at this step, with reasons:

| Left out | Why |
|---|---|
| `sublinear_tf` off | Measured: Rs 2 difference |
| l1 penalty | Needs the slow `saga` solver; its strength is a readable model, not a cheaper one |
| spaCy lemmatization | Large model download; WordNet covers the same idea |
| `stop_words='english'` | Removes "not" and "didn't", which are fraud signals |
| word (1,3), character (2,4) and most word-and-character pairs | Word (1,3) measured worse (Rs 3,217); the six kept feature sets cover the measured best and its near variants |
| `min_df` 3, C 0.3 | `min_df` 2 tests the idea; C = 1 already passed nowhere |

### Step 2: drop training on 7 queues (95 models)

Every training message carries one of 77 intents, so training on the intents keeps information that collapsing to 7 labels throws away. The earlier measurement agreed: Rs 3,876 per 1,000 on 7 queues against Rs 2,448 on 77 intents. Stage 2 fell to 21 new models.

### Step 3: C from 0 to 80 in steps of 10, and drop Snowball stemming (131 models)

- C was set to 1, 10, 20, …, 80, with 1 in place of 0, since C = 0 would force every weight to zero and scikit-learn refuses it.
- **Snowball stemming was dropped:** it does not merge "recognise" and "recognize" (`recognis` against `recogn`) or "stole" and "stolen", and WordNet lemmatization with part-of-speech tags maps both to "steal".
- Stage 1 became 2 × 6 × 9 = 108 models.

### Step 4: six log-spaced values of C, and sigmoid calibration only (94 models)

- **C became 3, 5, 10, 20, 40 and 80.** C works by multiplication, so even steps of 10 put 8 of 9 values where the model barely changes and only one step where it changes most (between 1 and 10). Log spacing gives each step a similar effect: 3 and 5 find where the model starts to pass, 10 and 20 cover the sweet spot, and 40 and 80 find where field sample A starts to break. Stage 1 became 2 × 6 × 6 = 72 models.
- **Stage 3 became sigmoid only.** Isotonic calibration needs much more data per intent than 77 intents with 25–30 training messages per fold provide, and can overfit. Stage 3 became 1 new model.

### Step 5: 3 models at a time

The machine has 4 physical cores and about 6 GB of free memory. 3 parallel jobs (about 20 to 25 minutes) leave room for other work, while 4 would use every core.

### Summary

| Step | Models | Main change |
|---|---|---|
| Every combination | 77,760 | Infeasible |
| 1. First staged plan | 107 | Three stages; fixed the settings with no measured effect |
| 2. No 7-queue training | 95 | Keep the 77 intents |
| 3. C 1–80 by 10, no Snowball | 131 | Wider C range; lemmatization only |
| 4. Log-spaced C, sigmoid only | **94** | Six values of C; one calibration method |
| 5. Parallel jobs | 94 | 3 at a time |
