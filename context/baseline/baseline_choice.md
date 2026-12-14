# Choices in the TF-IDF plus logistic regression baseline

The baseline in `src/baseline.py` is one point in a large design space. This page lists every choice you can make in it, what each option does, which the current code uses, and, for the main ones, **what it actually did to the bank's numbers** on validation and on field sample A.

Use it to pick the next change, to fill a `docs/DECISIONS.md` entry (each needs at least three alternatives with numbers), or to answer "why this and not that?" in the viva.

Historical setup exploration, state as of Wed 9 Dec 2026. The "current" setup and operating point in the tables refer to DEC-007, which DEC-014 superseded on 11 Dec. The early variant table is explicitly exploratory and not reproducible; the current choice is based on `results/val/grid/models.csv`. For current results see `context/final_metrics.md` and the root README.

---

## 1. The pipeline and where the choices sit

```
message
  │  A. what goes into training         (which messages, which cleaning)
  ▼
TF-IDF vector
  │  C. how text becomes numbers        (words or characters, n-grams, weighting, vocabulary)
  ▼
logistic regression
  │  B. what the model predicts         (77 intents, 7 queues, or something else)
  │  D. how the model is fitted         (C, penalty, class weights, solver)
  ▼
probabilities
  │  E. how probabilities are turned into queue confidences (sum by queue, calibration)
  ▼
decision rule
  │  F. when to auto-route and when to hand to a person (threshold, fraud rule, out of scope, bad input)
  ▼
queue or HUMAN
     G. how every choice above is judged (validation only, the client's scorer, one change at a time)
```

---

## 2. How the choices were measured

**Exploratory, not reproducible (issue C4, 11 Dec).** These variants came from a script that is not in the repository, on the first setup. Cite the committed grid (`results/val/grid/models.csv`) instead; DEC-014 uses only grid numbers.

Every variant in this page was measured the same way, so the numbers are comparable:

1. **Train** on `data/splits/train.csv` (8,003 messages), changing **one thing** from the current setup.
2. **Pick that variant's own best operating point on validation.** Try thresholds 0.10 to 0.95 in steps of 0.05, with and without the fraud rule `to_fraud` at 0.30. Keep the **cheapest point that passes all five terms**, scored with the client's own `metrics()` from `client/accept.py`. Each model gets its own threshold, as the brief requires (page 11).
3. **Verify on field sample A** at that same point (360 messages by other writers, 90 fraud). Nothing was tuned on it.
4. The frozen test was **not** touched.

**How big a difference matters.** On validation (2,100 messages):

| One more… | Changes cost per 1,000 by |
|---|---|
| message handed to a person | + Rs 6 |
| misroute | + Rs 19 |
| fraud message in a wrong queue | **+ Rs 971** |

So two variants Rs 100 apart differ by about five misroutes, which is noise on one split. A single fraud miss is worth about 50 misroutes. On field sample A (360 messages) one fraud miss moves the cost by **Rs 5,667**.

These numbers come from an exploratory script run on 9 Dec, which is not in the repo. Before any of them goes into `docs/DECISIONS.md`, rerun it as a committed script so the result files carry a commit hash.

---

## 3. The measured results in one table

Current setup: word 1–2-grams, sublinear TF, C = 10, trained on 77 intents, no out-of-scope messages, no class weights. Each row changes one thing.

| Variant | Intent accuracy | Best passing point on validation | Auto-routed | Misroutes | Fraud missed (of 160) | OOS auto-routed (of 100) | **Cost on validation** | Field A auto-routed | Field A fraud missed (of 90) | **Field A cost** |
|---|---|---|---|---|---|---|---|---|---|---|
| **Current** | 88.2% | 0.55 + fraud rule | 83.1% | 1.3% | 0 | 5 | **Rs 2,448** | 46.1% | 5 | **Rs 35,911** |
| C = 1 | 84.2% | **no point passes** | | | | | | | | |
| C = 100 | 88.3% | 0.65 + fraud rule | 87.8% | 1.7% | 0 | 9 | Rs 2,059 | 59.4% | **16** | Rs 97,644 |
| Word unigrams only | 88.9% | 0.65 + fraud rule | 84.0% | 1.2% | 0 | 5 | Rs 2,339 | 54.4% | 2 | Rs 17,800 |
| Word 1–3-grams | 86.7% | 0.60 + fraud rule | 76.5% | 1.3% | 0 | 4 | Rs 3,217 | 30.6% | 4 | Rs 31,333 |
| No sublinear TF | 88.2% | 0.55 + fraud rule | 83.0% | 1.2% | 0 | 5 | Rs 2,446 | 44.7% | 5 | Rs 36,078 |
| Character 2–5-grams | 89.3% | 0.60 + fraud rule | 88.0% | 1.4% | 1 | 5 | Rs 2,869 | 55.8% | 5 | Rs 34,411 |
| **Word 1–2 + character 2–5** | **90.1%** | 0.70 + fraud rule | 84.6% | **0.8%** | 0 | **3** | **Rs 2,137** | 46.7% | **1** | **Rs 12,733** |
| Train on 7 queues | n/a | 0.80 + fraud rule | 80.7% | 1.9% | 1 | 10 (at limit) | Rs 3,876 | 55.6% | 2 | Rs 17,222 |
| Add 100 OOS as a class | 88.4% | 0.55 + fraud rule | 82.9% | 1.2% | 0 | 4 | Rs 2,457 | 45.0% | 4 | Rs 30,489 |
| `class_weight='balanced'` | 88.0% | 0.50 + fraud rule | 85.0% | 1.4% | 0 | 6 | Rs 2,270 | 53.1% | 7 | Rs 47,078 |

Intent accuracy in this table is on validation. The exploratory script did not record training accuracy. The grid's refit of the current setup (`s1|none|word12|C=10`) scores **99.91%** on training against 88.25% on validation; see `train_intent_acc` in `results/val/grid/models.csv` and `context/baseline/metrics.md` section 6.

**What the table says:**

1. **Every variant passes on validation except C = 1, and every variant fails field sample A.** No variant reaches 70% auto-routed on field A. The gap between validation and other people's wording is bigger than any choice inside the baseline.
2. **Word plus character n-grams is the strongest single change.** It is the cheapest on validation (Rs 2,137, about Rs 311 per 1,000 below current), has the lowest misroute rate (0.8%) and the fewest out-of-scope leaks (3). On field A it misses only 1 fraud message against 5, and costs a third as much (Rs 12,733 against Rs 35,911). Character pieces survive typos and word variants: "recognise", "recognized" and "unrecognised" share most of their pieces.
3. **C = 100 is a trap.** It looks second best on validation (Rs 2,059), but on field A it misses 16 of 90 fraud messages and costs Rs 97,644. Weaker regularisation fits the Banking77 phrasing more tightly and generalises worse. This is why the brief insists on verifying where you did not tune.
4. **Unigrams alone beat the current word pairs on both sets.** That is the opposite of the usual intuition; with only 8,000 messages, word pairs add many rare features.
5. **Training on 7 queues is worse.** It needs threshold 0.80, sits exactly on the out-of-scope limit and costs Rs 3,876. Intents give the model sharper targets.
6. **Small or no effect:** sublinear TF (Rs 2 difference) and adding the 100 out-of-scope messages as a class (Rs 9 on validation, though 1 fewer fraud miss on field A).
7. **Balanced class weights** are cheaper on validation but worse on field A fraud (7 against 5).

**Caution.** Field sample A is for **verifying**, not choosing. Picking the variant that scores best on field A turns it into a second validation set, and it stops being an honest test of other people's wording. Choose on validation and use field A to reject variants that break there, like C = 100. Record both numbers.

---

## 4. Every choice, stage by stage

For each choice: the options, what the current code does, the trade-off, and the measured effect where there is one.

### A. What goes into training

| Choice | Options | Current | Trade-off and notes |
|---|---|---|---|
| Training messages | the train split only; train + the 100 OOS training messages | train split only | Measured: OOS as a class is roughly neutral (section 3). The **100 OOS validation messages must stay in validation** (brief, page 6). |
| Repeated messages | keep; drop; merge | keep, grouped on one side of the split (DEC-001) | Owned by the Data Owner. Changing it changes the split, so every number must be rerun. |
| Text cleaning before TF-IDF | none; normalise amounts ("£50", "Rs 5,000" → a token); normalise currency names; spelling correction | none (TF-IDF lower-cases on its own) | Amounts and currencies are common in this bank's messages. A spelling corrector can turn rare fraud words into common ones; test it on field A. |
| Stemming | none; Porter stemmer; Snowball (English) stemmer; Lancaster stemmer | **none** | Cuts each word to a crude root by rules, so "charged", "charges" and "charging" become one feature. Fewer, denser features help a small training set (8,003 messages) and wordings never seen in training. Risks: over-stemming merges unrelated words (Lancaster is the most aggressive), and British and American spellings ("recognise" and "recognize") may still end up as different stems. Negations ("not", "didn't") are left alone, so the fraud signals survive. **Not yet measured.** |
| Lemmatization | none; WordNet lemmatizer (NLTK); spaCy lemmatizer | **none** | Maps each word to its dictionary form, so irregular forms merge correctly: "stole", "stolen" and "stealing" become "steal", which matters for fraud messages. It is more accurate than stemming but needs the part of speech: the WordNet lemmatizer treats every word as a noun unless told otherwise, so "stolen" stays "stolen". spaCy tags parts of speech itself but is much slower and needs a language model downloaded in `setup.sh`. **Not yet measured.** |
| Data augmentation | none; paraphrases; field-B-style rewrites | none | Must never use validation, field or frozen messages. |

**How stemming or lemmatization would plug in, and what it costs.** Either goes into `TfidfVectorizer` through its `tokenizer=` (or `preprocessor=`) argument, so the same step runs in training, in the sweep and in `src/predict.py`. The custom function must be importable when `models/baseline.pkl` is loaded, or loading fails; this matters for demo step D1 at the tag. Both need a new dependency (`nltk`, or `spacy` plus a model) in `requirements.txt` and `setup.sh`, which affects the README's "clone and run in under five minutes". They overlap with **character n-grams**, which already make "recognised" and "unrecognised" share most of their pieces. Measure them against the word plus character variant, not only against the current setup.

### B. What the model predicts (label granularity)

| Option | How | Notes |
|---|---|---|
| **77 intents, summed into queues** | train on `category`, add up intent probabilities by queue | **Current.** Sharper targets. Several weak FRAUD intents can add up to beat one strong intent elsewhere (brief, page 10). |
| 7 queues directly | train on `queue` | Measured worse: Rs 3,876, OOS at the limit. |
| Intents plus an OUT_OF_SCOPE class | add the 100 OOS training messages as a 78th class | Measured neutral. Only 100 examples. |
| Two stages: fraud or not, then the queue | a dedicated fraud classifier first | Puts the bank's most expensive error under its own threshold. More code, two thresholds to justify. |
| Max intent instead of sum | queue = the queue of the single best intent | Loses the "several FRAUD intents add up" effect. Not recommended for fraud safety. |

### C. How text becomes numbers (`TfidfVectorizer`)

| Parameter | Options | Current | Effect and notes |
|---|---|---|---|
| `analyzer` | `'word'`; `'char_wb'` (character pieces within word boundaries); both combined | `'word'` | Measured: char alone Rs 2,869; **word + char Rs 2,137, the best**. Combining needs two vectorizers stacked side by side (`scipy.sparse.hstack` or `FeatureUnion`). |
| `ngram_range` (words) | (1, 1), (1, 2), (1, 3) | (1, 2) | Measured: unigrams Rs 2,339; 1–2 Rs 2,448; 1–3 Rs 3,217. Longer n-grams add rare features and spread the probability thinner. |
| `ngram_range` (characters) | (2, 4), (2, 5), (3, 5) | not used | (2, 5) measured above. Larger ranges mean more features and slower training. |
| `sublinear_tf` | True: 1 + log(count); False: raw count | True | Measured: no difference (Rs 2,446 against Rs 2,448). Messages are short, so words rarely repeat. |
| `min_df` | 1; 2; 3 | 1 (keep every term) | Dropping terms seen once shrinks the vocabulary and can reduce overfitting to one-off phrasings. Not yet measured. |
| `max_df` | 1.0; 0.9; 0.5 | 1.0 | Drops terms in most messages. Little effect: IDF already down-weights them. |
| `stop_words` | None; `'english'` | None | **Do not use `'english'`**: it removes "not", "no", "don't" and "didn't", which are exactly the words that make "not recognised" and "didn't make" fraud signals. |
| `token_pattern` | default `\b\w\w+\b`; one that keeps 1-character tokens | default | The default drops "I", "a" and single digits. Harmless here; character n-grams sidestep it anyway. |
| `lowercase` | True; False | True | Keep True. Capitalisation carries little intent in this inbox. |
| `strip_accents` | None; `'unicode'` | None | Helps only if messages contain accented letters (names, places). |
| `max_features` | None; a cap such as 20,000 | None | A cap speeds training and shrinks the 13 MB model file, at some accuracy cost. |
| `norm` | `'l2'`; None | `'l2'` | Keep l2, so long messages do not get larger scores just for being long. |

### D. How the model is fitted (`LogisticRegression`)

| Parameter | Options | Current | Effect and notes |
|---|---|---|---|
| `C` (inverse regularisation) | 0.1, 1, 10, 100 | 10 | Measured: **C = 1 passes nowhere** (probabilities too flat to clear the misroute limit at 70% automation); **C = 100 overfits** (16 fraud missed on field A). 10 sits between them. Try 3 and 30 to locate the edge. |
| `penalty` | `'l2'`; `'l1'`; `'elasticnet'` | `'l2'` | l1 zeroes out most features, giving a smaller, readable model (which words drive FRAUD?). It needs `solver='saga'` and is slower. |
| `class_weight` | None; `'balanced'`; custom, such as FRAUD intents × 2 | None | Measured: balanced is cheaper on validation (Rs 2,270) but worse on field A fraud (7 against 5). A custom FRAUD weight targets the bank's costliest error directly. |
| `solver` | `'lbfgs'`; `'saga'`; `'newton-cg'` | `'lbfgs'` (default, multinomial softmax) | Changes speed, not results, for l2. `'saga'` is needed for l1 and elasticnet. |
| `max_iter` | 1,000 to 5,000 | 3,000 | Too few iterations stops before convergence (scikit-learn warns). Higher only costs time. |
| `random_state` | any fixed number | 42 | For reproducibility. |
| Other linear models | `LinearSVC` plus calibration; `SGDClassifier`; Naive Bayes | not used | The brief names TF-IDF plus logistic regression. Others are fine as comparisons, but must still produce probabilities for the threshold. |

### E. From model scores to confidences

| Choice | Options | Current | Notes |
|---|---|---|---|
| Queue probability | sum of the queue's intent probabilities; max intent | sum | See B. |
| Calibration | none; `CalibratedClassifierCV` (isotonic or sigmoid); temperature scaling | none | The current probabilities are **underconfident**. On validation, at a stated confidence of 0.50–0.55 the model is wrong only 9.7% of the time, and at 0.60–0.70 only 3.9%. Calibration makes "confidence 0.7" mean "right 70% of the time", which helps the helpdesk read it. It would also move the best threshold. It must be fitted on training data (cross-validation), never on validation. |
| Confidence shown to the helpdesk | probability of the top queue; probability of the queue actually chosen | top queue | **Known issue:** when the fraud rule overrides, the reported confidence belongs to another queue. `src/predict.py` should report the chosen queue's probability. |

### F. The decision rule (operating point)

| Choice | Options | Current | Notes |
|---|---|---|---|
| Global threshold | 0.10 to 0.95 | 0.55 | Chosen by `src/sweep.py`: the cheapest passing point that keeps a margin on all five terms (DEC-007 draft). |
| Fraud rule | none; `to_fraud` at p (send to FRAUD if P(FRAUD) ≥ p); `to_human` at p (send to a person if P(FRAUD) ≥ p but FRAUD is not on top) | `to_fraud` at 0.30 | Justified by costs: fraud in a wrong queue costs Rs 2,040, while a non-fraud message in FRAUD costs Rs 40. Every best point in section 3 uses the fraud rule. |
| Per-queue thresholds | one threshold per queue | one global threshold | Lets weak queues (CASH, TRANSFERS) be stricter than strong ones. Seven numbers to choose on 2,100 messages risks overfitting validation. |
| Margin rule | hand over if top probability minus second is below m | not used | Catches messages torn between two queues (CHARGES or TRANSFERS on exchange rates) even when the top probability looks fine. |
| Out-of-scope detection | threshold only; an OOS class; entropy of the probabilities; vocabulary coverage (share of words never seen in training) | threshold only (5 of 100 leak) | Coverage is cheap and catches chit-chat that shares no banking words. |
| Empty or nonsense input | send to HUMAN before the model runs | not in the baseline | **Required by R7 and demo step D3.** An empty TF-IDF vector gives near-uniform probabilities, which a low threshold could still route. Guard it explicitly in `src/predict.py`. |
| Cost-optimal rule | auto-route if 40 × P(wrong) + 2,000 × P(fraud and wrong) < 12 | not used | The cost model's own rule. It only works with calibrated probabilities (E). |

### G. How every choice is judged

| Rule | Why |
|---|---|
| Choose on validation only (2,100 messages with the 100 OOS). | It is the only set you may tune on (PROVE: P and R). |
| Score with the client's `accept.py` or its `metrics()`, unchanged. | Every number must be the bank's number. |
| Give each model its own operating point. | Confidence means different things for different models (brief, page 11). |
| Change one thing at a time and compare with the last run. | Otherwise you cannot say which change moved the number (PROVE: O). |
| Verify on field sample A (and B), and do not pick by them. | They tell you whether a choice survives other people's wording (PROVE: V). |
| Run the frozen test once per system at `v1-freeze`. | Every run is logged in `results/test_runs.log`. |
| Write every choice in `docs/DECISIONS.md` the same day, with at least three alternatives and their numbers. | Requirement R4 and the rubric. |

---

## 5. What to try next, in order

1. **Combine word 1–2-grams and character 2–5-grams.** This was the best measured change on both validation and field A. Rerun it as a committed script, record it as a decision with the alternatives above, and check it against the 30-error reading for requirement R5. If the errors point at misspellings and word variants, it is a natural "one change".
2. **Measure stemming (Snowball) and lemmatization (spaCy, or WordNet with part-of-speech tags)** on word features, alone and combined with character n-grams, on the same footing as section 3. If they match the character variant, prefer whichever adds no new dependency.
3. **Locate C between 3 and 30** with the new features, watching field A fraud misses so as not to repeat the C = 100 trap.
4. **Add the empty-input and out-of-vocabulary guard** in `src/predict.py` (R7, D3). It is required whatever the features are.
5. **Report the chosen queue's probability** as the confidence.
6. **Consider calibration** if the helpdesk will read the confidence as a probability.

Whatever is chosen, the neural model (`src/neural.py`) is compared against the baseline at **each model's own** operating point, on validation, with the same scorer.

---

## 6. Limits of these measurements

- **One split, no error bars.** Differences under about Rs 200 per 1,000 on validation (10 misroutes) are within what a different split could produce. One fraud miss is Rs 971.
- **Best point chosen per variant on validation** means each validation number is slightly optimistic. Field A is the honest check, and every variant fails it.
- **Field sample A has no out-of-scope messages** and only 12 intents, so it says nothing about the out-of-scope term and little about CASH or TOPUPS.
- **Not measured at all:** stemming, lemmatization, `min_df`, l1 penalty, custom fraud class weights, calibration, per-queue thresholds and the margin rule. They are listed in section 4 as options only.
- **The exploratory script is not committed.** Rerun as committed code before quoting in the decision log or the README.
