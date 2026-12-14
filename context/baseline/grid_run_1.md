# Grid run 1: the principles behind the pick, and what we found

Historical record of run 1 of the staged baseline grid (`src/grid.py`, plan in `context/baseline/baseline_grid.md`), Wed 9 Dec 2026. **94 models** of TF-IDF plus logistic regression, trained in 17.5 minutes, 3 at a time, with no interruptions. Each model was scored at 126 operating points with the client's own scorer and checked on field sample A. The proposed pick was later adopted as DEC-014; its analysis and next-step recommendations below are historical. Current scores are in `context/final_metrics.md` and the root README.

This page has three parts:

1. The **principles** used to pick a setup, and why each one exists.
2. **Every measure in the project brief**: how the grid uses it, or why it does not yet.
3. The **results and findings**, each with its reasoning and the evidence behind it.

Numbers come from `results/val/grid/models.csv` and `points.csv`. The explanations in section 4 come from refitting five representative models and inspecting their errors on field sample A. The grid is deterministic (fixed split, seed 42), so committing `src/grid.py` together with `results/val/grid/` is enough to tie these numbers to their code. No rerun is needed.

---

## 1. Principles behind the pick

### P1. The bank's scorer is the only scoreboard

Every number comes from the client's own `metrics()` in `client/accept.py`, imported unchanged. We never compute "our version" of a term.

*Why:* the bank accepts or rejects on its own script. A number it cannot reproduce is not evidence.

### P2. Choose on validation; check elsewhere; never touch the frozen test

- **Validation** (`data/splits/val.csv`: 2,100 messages, 160 fraud, 100 out of scope) is the only set used to choose.
- **Field sample A** (360 messages by other writers, 90 fraud) is used only to **reject**.
- **The frozen test** is not touched. It is run once per system at the `v1-freeze` tag.

*Why:* any set used to choose stops being an honest estimate of how the system does on new messages. Keeping one set for choosing, one for checking and one for the final verdict is the brief's PROVE loop (Partition, Verify where you did not tune).

### P3. Each model gets its own operating point

Every model is scored at 126 operating points (18 thresholds × 7 fraud rules), and its own cheapest passing point is used.

*Why:* confidence means different things to different models (brief, page 11). Comparing two models at the same threshold would favour whichever happens to be calibrated to that threshold.

### P4. The five terms are hard limits; cost decides among the rest

A setup must pass **all five** of the bank's terms on validation. Among those that pass, the cheapest wins.

*Why:* the terms are the bank's acceptance conditions; failing any one means no go-live, however cheap. Cost is the right ranking because it puts every kind of error into the bank's own money: misroutes at Rs 40, hand-overs at Rs 12, fraud in a wrong queue at Rs 2,040.

### P5. Reject anything worse than today on other people's fraud

A setup is dropped if, at its best validation point, it misses **more than 5 of 90 fraud messages on field sample A**. That is the current baseline's result.

*Why fraud:* it is the bank's red line and by far its most expensive error. *Why reject rather than rank:* ranking by field A would make it a second validation set and remove our only honest check. *Why 5:* a new setup must not be less safe than what we already have.

### P6. Differences under Rs 200 per 1,000 count as ties

*Why:* on 2,100 messages, one misroute moves cost by Rs 19 per 1,000 and one hand-over by Rs 6. Rs 200 is about 10 misroutes, which a different random split could produce on its own. One fraud miss moves cost by Rs 971, so fraud differences are never hidden inside the band.

### P7. Among ties, the simplest setup wins

The order of preference: no lemmatization (no extra dependency), then fewer feature types, then smaller C, then no out-of-scope class, no class weights and no calibration.

*Why:* every extra part is something that can break at the demo tag, something to explain in the viva, and one more way to overfit one validation set.

### P8. Search in stages, one family of changes at a time

Stage 1 searched features and C, stage 2 refined the best 3, and stage 3 tried calibration on the best 1.

*Why:* all 77,760 combinations would take weeks, and with that many tries on one validation set the winner would partly be luck (see `context/baseline/baseline_grid.md`, section 10).

### What the principles do *not* yet cover

**Margin to the limits.** Two of the top 10 sit exactly on the out-of-scope limit (10 of 100). P4 treats them as passing, but 100 messages is a coarse measure: 10 of 100 on validation is consistent with well over 30 of 300 on the frozen test (section 2.2). The pick has 4 of 100, but even that is consistent with 5 to 30 of 300. Run 2 should require **at most 4 of 100** on validation, or 3 for real margin.

---

## 2. Every measure in the brief, and how the grid uses it

| Measure from the brief | Where it comes from | How the grid uses it |
|---|---|---|
| Fraud messages auto-routed to a wrong queue (at most 4 of 240; 2 of 160 on validation; 1 of 90 on field A) | Bank's term 1 | **Hard limit** (P4) on validation. On field A, a **relative rejection rule** (P5: no worse than today's 5 of 90); no model meets the bank's 1 of 90 (section 2.1). |
| Out-of-scope messages auto-routed (at most 30 of 300; 10 of 100 on validation) | Bank's term 2 | **Hard limit** on validation. Field A has no out-of-scope messages, so it cannot be checked there. |
| Misroutes among auto-routed messages (at most 3%) | Bank's term 3 | **Hard limit** on validation; reported for field A, where **no model passes** (best 5.9%) |
| Messages auto-routed (at least 70%) | Bank's term 4 | **Hard limit** on validation; reported for field A, where **no setup reaches it without missing 10 or more fraud messages** (finding 12) |
| Cost per 1,000 messages (below Rs 12,000) | Bank's term 5 and the cost formula | **Hard limit and the ranking measure** (P4) on validation; reported for field A, where **no model passes** (best Rs 18,822), mainly because of fraud misses |
| "About one message in five lands in the wrong queue" | Client's claim 1 | Not a grid question: answered by the keyword router, 22.5% misroutes (`context/baseline/keyword_router.md`) |
| "A vendor quoted 93% accuracy on the 77 intents" | Client's claim 2 | **Not used for ranking** (finding 11 explains why). Measured for four setups: 88.2% to 90.1%; none reaches 93%. |
| "Our customers write the same way as the messages in your data" | Client's claim 3 | **Field A automation**, about 54% for the best setups against 83–87% on validation: evidence against the claim (finding 12) |
| Field sample B: labeller agreement (%) and kappa | Requirement R6 | 30 of 43 (70%), kappa 0.64 (added 11 Dec) |
| Frozen-test terms | Requirement R8 | Run once for the keyword router and the baseline on 11 Dec; see `results/final/` |
| Training and validation loss per epoch, stopping rule | Requirement R3 | Neural model only; does not apply to logistic regression |
| Ten requirements (R1–R10) and six demo steps (D1–D6) | Rubric | Pass or fail for the project, not measures for choosing a model. The grid serves R4 (operating point with at least three alternatives) and R2 (baseline scored on validation). |

**Also tracked, though the brief does not ask for them:** the number of the 126 points that pass, training time, the feature count, and the margin to each limit. These help separate a fragile winner from a robust one.


### 2.1 Check: are all five terms covered?

**On validation: yes, all five, exactly as the bank scores them.**

- `src/grid.py` judges a point as passing only if all five terms pass (function `passes`). It feeds the client's own counts from `metrics()`, and "out of scope counts as a misroute" is built into those counts: an out-of-scope message auto-routed anywhere is counted in `mis`.
- **Cross-checked:** for all **11,844** scored points, the grid's pass or fail agrees with the client's own `verdicts()` function in `client/accept.py`. There are **0 disagreements**.
- **All 94 models pass every term** at their chosen point: fraud ≤ 2 of 160, out of scope ≤ 10 of 100, misroutes ≤ 3%, auto-routed ≥ 70%, cost < Rs 12,000.

**On field sample A: four of the five terms can be measured, and no model passes three of them.**

Field A has 360 messages and 90 fraud, so the bank's fraud limit scales to **at most 1 of 90**. It has no out-of-scope messages, so term 2 cannot be checked.

| Term (field A limit) | Current baseline | **Pick** | Closest alternative | Validation-cheapest | Models passing (of 94) |
|---|---|---|---|---|---|
| Fraud to a wrong queue (≤ 1 of 90) | 5 · FAIL | 3 · FAIL | 3 · FAIL | 16 · FAIL | **0** (best: 2) |
| Out of scope auto-routed | n/a | n/a | n/a | n/a | not measurable |
| Misroutes among auto-routed (≤ 3%) | 9.0% · FAIL | 6.7% · FAIL | 5.9% · FAIL | 14.1% · FAIL | **0** (best: 5.9%) |
| Auto-routed (≥ 70%) | 46.1% · FAIL | 53.9% · FAIL | 52.2% · FAIL | 68.9% · FAIL | **15**, all missing 10–20 fraud |
| Cost per 1,000 (< Rs 12,000) | Rs 35,911 · FAIL | Rs 23,644 · FAIL | Rs 23,622 · FAIL | Rs 96,511 · FAIL | **0** (best: Rs 18,822) |

**Why every model fails these on field A:**

- **Fraud:** all the misses are "freeze my account" messages, a meaning Banking77 never shows the model (finding 2). Getting below 2 needs new training data or a guard rule, not a different setting.
- **Misroutes:** field A's wording is unfamiliar, so even the confident answers are wrong more often: 5.9% to 18% of auto-routed messages, against 0.8% to 2.4% on validation.
- **Cost: the fraud misses drive it.** For the pick, 3 fraud misses cost Rs 6,000 of a Rs 8,512 total (70%). The 13 misroutes cost Rs 520 and the 166 hand-overs Rs 1,992. **Without the 3 fraud misses, its field A cost would be about Rs 6,978, under the limit.** Field A is also 25% fraud, against 7% in the frozen test, so each miss weighs about three times more there.
- **Automation:** see finding 12. No setup reaches 70% without missing 10 or more fraud messages.
- **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

**What this means for the principles:**

- **The field A check (P5) is relative, not the bank's limit.** P5 rejects anything worse than today's 5 of 90. It does **not** require passing the bank's limit on field A, because nothing does. That is a deliberate choice: field A is used to stop a model getting *less* safe, not to certify it.
- **"Passes all five terms" therefore means "on validation" throughout this page.** On other people's wording the baseline does not meet the bank's terms, and the README's known limitations must say so plainly.


### 2.2 Check: the out-of-scope data

The out-of-scope term (at most 30 of 300 on the frozen test) is the one term field sample A cannot test. This check makes sure the validation measure of it is sound.

**What the data folder holds:**

| File | Out-of-scope rows | Used for |
|---|---|---|
| `data/oos_train.csv` | 100 (no id column) | Optional training: used only in the stage 2 "out-of-scope class" runs |
| `data/oos_val.csv` | 100 | Already inside `splits/val.csv` |
| `data/splits/val.csv` | 100 (ids `oos_val_0001` …) | The out-of-scope term on validation |
| `data/frozen_test.csv` | 300 (CLINC150 out-of-scope test) | The bank's verdict; not run |
| `data/splits/train.csv` | 0 | — |
| `data/field_a.csv` | 0 | Why term 2 cannot be checked on field A |
| `data/field_b.csv` | 0 (empty for now) | Will include out-of-scope messages once collected, since labellers may use the OUT_OF_SCOPE label |

**Integrity, checked on 9 Dec:**

- **Placement:** validation's 100 out-of-scope messages are exactly the 100 in `oos_val.csv`, as the brief requires (page 6).
- **No leakage:** after normalising the text (lower case, no punctuation, single spaces), there is **no overlap** between `oos_train`, `oos_val`, the frozen out-of-scope set and the training split. The one exception is a single frozen out-of-scope message that also appears in training, the ACCOUNT against OUT_OF_SCOPE conflict already recorded in DEC-001.
- **No duplicates** inside any of the three out-of-scope sets.
- **Comparable difficulty:** the hardest out-of-scope messages are the ones that sound like banking, for example *"how much is an overdraft fee for bank"* or *"set a warning for when my bank account starts running low"*. They make up 5 of 100 in `oos_train`, 7 of 100 in `oos_val` and 17 of 300 (5.7%) in the frozen set. Validation carries a fair share of them, so it is not an easy version of the frozen test.

**Which out-of-scope messages leak, and why.** Both the pick and the current baseline were refitted, and the leaked messages listed:

| Message | Pick sends it to | Pick confidence | Current baseline sends it to | Current confidence |
|---|---|---|---|---|
| *how can i root an android phone* | FRAUD | 0.82 | FRAUD | 0.87 |
| *how many countries in the world are democracies* | ACCOUNT | 0.93 | ACCOUNT | 0.97 |
| *where do eggs come from* | ACCOUNT | 0.51 | ACCOUNT | 0.87 |
| *how much food should i feed my cat* | CHARGES | 0.50 | (handed over) | |
| *where do black holes come from* | (handed over) | | ACCOUNT | 0.67 |
| *are there any cybersecurity jobs available in pittsburgh* | (handed over) | | ACCOUNT | 0.67 |

- **Why they leak (likely):** each borrows words that belong to a banking intent. "Phone" pulls towards `lost_or_stolen_phone` (FRAUD), "countries" towards `country_support`, and "where … come from" towards the source-of-funds intents (both ACCOUNT). The model has no "none of these" class, so a word match is enough.
- **Why the threshold does not stop them:** the two worst leaks are **confident** (0.82 and 0.93), not borderline. No threshold could catch them without also handing over a large share of good messages.
- **Why most are caught:** on average the model is clearly unsure about out-of-scope messages. The pick's mean confidence is **0.31** on them against **0.83** on banking messages, so 96 of 100 fall below the 0.50 threshold and go to a person. The out-of-scope term is therefore met mainly through low confidence, the same mechanism as finding 3.

**How much 100 messages can tell us.** Each leak moves the term by 1 percentage point, so this is a coarse measure.

- The pick's **4 of 100** is consistent with a true leak rate of roughly **2% to 10%**: about a 95% interval for 4 events in 100.
- Scaled to the frozen test's 300 out-of-scope messages, that is anywhere from **about 5 to 30 leaks**, against a limit of 30. The expected value, about 12, is safe, but the upper end reaches the limit.
- The same 95% intervals (Wilson method) for other validation results:

| Out of scope leaked on validation (of 100) | Likely leak rate | Likely frozen-test leaks (of 300) | Against the limit of 30 |
|---|---|---|---|
| 2 | 0.6% to 7.0% | 2 to 21 | safe |
| 3 | 1.0% to 8.5% | 3 to 25 | safe |
| **4 (the pick)** | 1.6% to 9.8% | 5 to 30 | **upper end at the limit** |
| 5 | 2.2% to 11.2% | 6 to 34 | can fail |
| 6 | 2.8% to 12.5% | 8 to 37 | can fail |
| 8 | 4.1% to 15.0% | 12 to 45 | likely to fail at the upper end |
| 10 | 5.5% to 17.4% | 17 to 52 | often fails |

- A setup with **10 of 100** on validation (two of the top 10 in section 3 of `context/baseline/baseline_grid.md`) passes the validation term, but could easily reach 50 of 300 on the frozen test.

**What this means:**

1. **Out of scope needs a stricter margin rule than "passes".** For run 2, require **at most 4 of 100** on validation, which keeps the upper end of the likely range at the limit (30 of 300). At most 3 of 100 would give real margin. The pick, at 4, meets the rule but has no room to spare.
2. **Confident leaks need a different guard than the threshold.** Two candidates: a check on how many of the message's words appear in the banking training vocabulary, or the out-of-scope class (stage 2 showed it can reduce leaks to 3 of 100, though not consistently).
3. **`data/raw/` does not exist on this machine.** It is gitignored by design and created by `client/build_data.py`, while `src/data.py` reads from it. Nothing in the grid needs it, but run `python client/build_data.py` before rebuilding the split with `src/data.py`.

---

## 3. Results at a glance

| | Current baseline | **Pick** | Closest alternative | Validation-cheapest |
|---|---|---|---|---|
| Setup | word 1–2-grams, C = 10 | **character 2–5-grams, C = 5** | word (1,1) + character (2,5), C = 3 | word (1,2) + character (2,5), C = 80 |
| Operating point | 0.55, `to_fraud` 0.3 | 0.50, `to_human` 0.1 | 0.55, `to_human` 0.2 | 0.60, `to_human` 0.2 |
| Validation: auto-routed | 83.1% | 86.8% | 86.2% | 91.6% |
| Validation: misroutes | 1.3% | 1.3% | 0.8% | 1.8% |
| Validation: fraud missed (of 160) | 0 | 0 | 0 | 0 |
| Validation: out of scope auto-routed (of 100) | 5 | 4 | 4 | **10 (at the limit)** |
| **Validation: cost per 1,000** | Rs 2,448 | **Rs 2,046** | Rs 1,943 | **Rs 1,659** |
| Intent accuracy (Banking77 part of validation) | 88.2% | 89.2% | 90.0% | 90.1% |
| Training intent accuracy (rows the model was fitted on) | 99.91% | 98.4% | 98.94% | 100% |
| Field A: auto-routed | 46.1% | 53.9% | 52.2% | 68.9% |
| **Field A: fraud missed (of 90)** | 5 | **3** | **3** | **16** (rejected) |
| Field A: cost per 1,000 | Rs 35,911 | **Rs 23,644** | Rs 23,622 | Rs 96,511 |
| Features | 20,754 | 18,966 | 21,095 | 39,720 |

- **94 of 94** models pass all five terms on validation. **23** also pass the field A check.
- **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.
- **Stage 1** (72 models): the pick and the alternative both come from here.
- **Stage 2** (21 models): only 4 of 21 pass the field A check, and none beats stage 1 by more than the tie band.
- **Stage 3** (sigmoid calibration on the pick): worse on every count, and rejected.

Full tables: `context/baseline/baseline_grid.md`, section 9.

---

## 4. Findings, with the reasoning behind each

Each finding gives what we saw, why it happens, the evidence, and what it means.

### Finding 1. Validation cannot tell the setups apart; field sample A can

**Seen:** all 94 models pass all five terms on validation. Their costs span Rs 1,659 to Rs 3,621, but the top setups sit within Rs 200 of each other. On field A, fraud misses range from 2 to 20.

**Why:** validation is a slice of the same Banking77 training file: same writers, same phrasing, same intents. Any reasonable text model learns that style well. Field A was written by other people for another dataset, so it tests whether a model has learned *what customers mean* or only *how Banking77 phrases it*.

**Means:** for this problem the field A check is the more informative test, and validation cost alone is a poor guide (see finding 3).

### Finding 2. Every fraud miss on field A is a "freeze my account" message

**Seen:** in all five models inspected, **every** field A fraud message sent to a wrong queue comes from one CLINC150 intent, `freeze_account`. Examples: *"i want my account locked out"* → ACCOUNT, *"can you freeze my bank account"* → TRANSFERS, *"block my american saving bank for now"* → CARDS. Lost cards and fraud reports are handled.

**Why:**

1. **Banking77 has no "freeze my account" intent.** The model has never seen a training message labelled with this meaning.
2. **The bank's field A map sends `freeze_account` to FRAUD** (`client/field_a_map.csv`), while the near-identical `account_blocked` goes to ACCOUNT.
3. **The training words closest to "freeze", "lock" and "block" mean something else.** Of the training messages containing them, 71 are `pin_blocked` (a CARDS intent: "my PIN is blocked"), against only a handful of fraud messages.
4. So the model gives these messages a **FRAUD probability of only 0.04 to 0.10**, too low for any fraud rule to act on.

**Evidence:** for the pick, the missed messages have a mean P(FRAUD) of 0.043. For the validation-cheapest setup, 0.049.

**Means:** this is a **gap in the training labels, not a modelling failure**. No setting of the baseline can learn a meaning it was never shown. Options:

- a change request to the bank, about how "freeze my account" messages should be handled and labelled;
- a guard that hands any "freeze, lock or block my account" message to a person;
- training examples of that meaning, which needs field sample B or new data.

It also means **"field A fraud missed" mostly measures how a model handles unfamiliar freeze messages**: whether it hands them to a person or confidently misroutes them. That leads to finding 3.

### Finding 3. The cheapest setups on validation are the most dangerous on new wording

**Seen:** word (1,2) + character (2,5) has the lowest validation costs (Rs 1,659 to Rs 1,834) but misses 12 to 16 of 90 fraud messages on field A at every C. The pick costs more on validation (Rs 2,046) but misses only 3.

**Why:** a model's safety on unfamiliar messages comes from being *unsure*. A message below the threshold goes to a person (safe, Rs 12); a confident one is auto-routed, so if it is wrong, it is misrouted. The most expressive setups, with the most features and the weakest regularisation, learn Banking77 so closely that they stay **confident even on messages unlike anything they have seen**. Confident and wrong on a freeze message means a fraud message in a wrong queue.

**Evidence:**

| | Mean confidence on validation | Mean confidence on field A | Field A fraud → person | Field A fraud → wrong queue |
|---|---|---|---|---|
| Pick (char 2–5, C = 5) | 0.81 | **0.57** | 52 | 3 |
| Validation-cheapest (word 1–2 + char 2–5, C = 80) | 0.91 | **0.73** | 31 | 16 |

The pick's confidence drops sharply on unfamiliar text (0.81 → 0.57), so it hands most uncertain messages to a person. The cheapest setup stays confident (0.91 → 0.73) and routes them, often wrongly. Its missed freeze messages had a mean confidence of 0.76.

**Means:** for this bank, **knowing when it does not know** is worth more than squeezing validation cost. This is why P5 rejects on field A, and why the pick is not the validation-cheapest.

### Finding 4. Small C is safer

**Seen:** for every setup with character features, field A fraud misses rise with C. For character n-grams alone they go 3 (C = 3), 3 (5), 6 (10), 6 (20), 10 (40), 10 (80); every qualifying setup with character features uses C = 3 or 5, except word (1,1) + character at C = 40 or 80 (5 missed, right at the limit). The pattern does **not** hold for lemmatized word-only features, where C = 40 and 80 also qualify (lemmatized word (1,1) at C = 80 misses only 2, but costs Rs 3,621 on validation). Of the 17 distinct qualifying stage 1 setups, 10 use C = 3 or 5.

**Why:** C controls how hard the model may push its weights to fit the training data. With small C (strong regularisation), weights stay small, probabilities stay moderate, and an unfamiliar message gets a spread-out, low-confidence answer that goes to a person. With large C, the model sharpens its probabilities to fit Banking77, which is the overconfidence of finding 3.

**Means:** keep C at 3 to 5 with character features, which the pick uses. If run 2 searches C again, it should search below 3. Why lemmatized word-only models behave differently is not established; they are also among the most expensive on validation, so they are not contenders.

### Finding 5. Character n-grams help, modestly

**Seen:** the two best field A results (3 of 90 missed) both use character 2–5-grams. The pick's intent accuracy is 89.2% against 88.2% for the current word features.

**Why (likely):** character pieces such as "reco", "ecog" and "gnis" are shared by "recognise", "recognize", "recognised" and "unrecognised", and they survive typos. A message worded differently from training still shares many pieces with the right intent. Word features need the exact word.

**Caution:** the gain is modest, and it does not fix finding 2. No feature set can learn "freeze my account" from data that does not contain it.

### Finding 6. Handing fraud-looking messages to a person beats sending them to FRAUD

**Seen:** the `to_human` rule gave the cheapest passing point for **75 of 94** models, against 15 for `to_fraud` and 4 for no rule. For the pick at threshold 0.50 on validation:

| Fraud rule | Fraud missed (of 160) | Handed to a person | Cost per 1,000 | Passes? |
|---|---|---|---|---|
| none | 2 (exactly at the limit) | 251 | Rs 3,853 | yes, with no margin |
| `to_fraud` at 0.3 | 2 (exactly at the limit) | 234 | Rs 3,832 | yes, with no margin |
| **`to_human` at 0.1** | **0** | 278 | **Rs 2,046** | yes |

**Why:**

- **The costs are lopsided.** A message handed to a person costs Rs 12 whether or not it is fraud. A message sent to the FRAUD queue that is not fraud is a misroute (Rs 40).
- **So the two rules can afford different bars.** `to_human` can act on a low fraud probability (0.1). `to_fraud` needs a higher one (0.3), or it fills the fraud desk with misroutes.
- **The dangerous messages sit in between,** with a fraud probability of 0.1 to 0.3 and another queue on top. Only `to_human` catches them.
- **On validation for the pick:** `to_human` at 0.1 flags 81 messages, 11 of them truly fraud, for Rs 12 each. `to_fraud` at 0.3 overrides only one message, and it isn't fraud.
- Each fraud message saved is worth Rs 2,040, so flagging 81 messages to catch 2 more pays for itself many times over.

**Means:** `src/settings.py` (currently `to_fraud` at 0.3) should switch to `to_human`, which also replaces the draft DEC-007 choice.

### Finding 7. Balanced class weights look cheaper but are less safe

**Seen:** all 12 stage 2 runs with `class_weight='balanced'` were cheaper on validation (Rs 1,823 to 1,948) and all were rejected on field A, with 9 to 13 fraud misses.

**Why (partly understood):**

- **What reweighting does:** it shifts probability towards small intents, which changes where each model's cheapest validation point lands.
- **What happened to the balanced word (1,1) + character model:** its cheapest point used a looser fraud rule (`to_human` at 0.2 instead of 0.1). Its missed freeze messages had a mean P(FRAUD) of 0.099, just under that bar, so the rule let them through, and 6 went to TRANSFERS.
- **The pattern:** a cheaper point on validation bought with a looser safety rule.
- **What is not understood:** we have not established why reweighting changes the freeze messages' probabilities this way.

**Means:** drop balanced weights from future searches.

### Finding 8. Dropping one-off words (`min_df=2`) does not help

**Seen:** `min_df=2` without class weights gave no cost gain (Rs 1,890 to 1,983) and 5 to 10 fraud misses on field A, often more than with `min_df=1`.

**Why (likely):** words or pieces that appear in only one training message are exactly the unusual phrasings that resemble other people's wording. Removing them makes the model rely more on common Banking77 phrasing.

**Means:** keep `min_df=1`.

### Finding 9. Sigmoid calibration made the pick worse

**Seen:** on the pick, calibration raised validation cost from Rs 2,046 to Rs 2,408, out-of-scope leaks from 4 to 9, and field A fraud misses from 3 to 8.

**Why:**

1. **It raised confidence on unfamiliar text:** mean field A confidence went from 0.57 to 0.67. The model was underconfident on Banking77, so calibration pushed probabilities up, including on field A, where the low confidence was protecting it (finding 3). More freeze messages cleared the threshold and were misrouted.
2. **Each calibrated model is trained on two-thirds of the training data** (3-fold), so it is slightly weaker.

**Means:** here, underconfidence is a feature rather than a bug. Do not calibrate the routing model. If agents need honest confidence numbers, calibrate only the number shown to them, separately from routing.

### Finding 10. Lemmatization is a mixed result

**Seen:** for word (1,2) + character (2,5) at C = 3, lemmatization cut field A fraud misses from 12 to 4. For word-only features it made validation cost worse: word (1,1) at C = 10 went from Rs 2,046 to Rs 2,996.

**Why (likely):** merging word forms ("stole", "stolen" → "steal") reduces how many distinct phrasings the model memorises, which lowers its confidence on unfamiliar text when combined with character features. On its own, it also throws away distinctions the word model was using.

**Means:** it is not needed for the pick. It is a candidate only if a word-plus-character setup is chosen. Note also that "lemma" with character-only features is identical to "none", since lemmatization applies only to word features; those 6 runs were duplicates.

### Finding 11. Intent accuracy does not track what the bank pays for

**Seen:** intent accuracy ranges from 88.2% to 90.1% and none reaches the vendor's 93%. The **highest** accuracy (90.1%) belongs to the validation-cheapest setup, which is the **least safe** on field A (16 fraud missed).

**Why:** intent accuracy scores every confusion the same, including harmless ones between two intents of the same queue, and it ignores confidence, so it cannot see the decision to hand over. The bank pays for wrong *queues*, wrong *fraud* routing and *hand-overs*, which is exactly what the five terms and the cost measure capture.

**Training accuracy adds the same lesson.** On the rows each model was fitted on, intent accuracy runs from 96.6% to 100% (median 99.75%), about 10 points above validation for every setup. Raising C pushes it from 98.8% (C = 3) to 99.95% (C = 80) on average while validation accuracy stays at 89.4% to 89.8%. The validation-cheapest setup fits training perfectly (100%) and is the least safe on field A; the pick fits it less closely (98.4%). Source: `train_intent_acc` in `results/val/grid/models.csv`, reported only.

**Means:** answer claim 2 honestly. We do not beat 93% intent accuracy, and intent accuracy is the wrong yardstick for the bank. Judge on the five terms. A near-perfect training score is not evidence of a better router either.

### Finding 12. On other people's wording, automation falls below the bank's floor

**Seen:** every setup that passes the field A fraud check fails the 70% automation term there: the best reaches 64.7%, and the pick 53.9%, against 83% to 87% on validation. **15 setups do reach 70% on field A, and every one of them misses 10 to 20 of 90 fraud messages** (field A cost Rs 62,500 to Rs 119,500 per 1,000). On other people's wording, no setup reaches 70% automation safely.

**Why:**

- **It is the same mechanism as finding 3.** Unfamiliar wording lowers confidence (0.81 → 0.57 for the pick), so more messages go to a person. That is safe, but it costs automation.
- **Part of it is the freeze gap (finding 2).** 30 of field A's 360 messages are `freeze_account`, a meaning the model has never seen.

**Means:** on unfamiliar wording the baseline faces a hard trade-off between automation and fraud safety, and no setting of it escapes that trade-off. This is the main evidence against the client's claim 3 ("our customers write the same way as the messages in your data"). It is also the strongest lead for the one change after reading 30 errors (R5). Field sample B, from real people, will show whether real customers sit closer to validation or to field A.

---

## 5. The pick, and its closest alternative

**Pick:** character 2–5-grams, no lemmatization, C = 5, 77 intents, no class weights, `min_df` 1, no calibration, at threshold 0.50 with `to_human` at 0.1.

| Principle | How the pick meets it |
|---|---|
| P4: passes all five terms on validation | 0 of 160 fraud, 4 of 100 out of scope, 1.3% misroutes, 86.8% auto-routed, Rs 2,046 |
| P5: no less safe than today on field A | 3 of 90 fraud missed against 5 |
| P6: within Rs 200 of the cheapest qualifying | Rs 2,046 against Rs 1,943 (Rs 103 apart, about 5 misroutes) |
| P7: simplest in the tie band | one vectorizer, no new dependency |
| Margin (not yet a rule) | 4 of 100 out of scope against a limit of 10 |

**Closest alternative:** word (1,1) + character (2,5), C = 3. It is Rs 103 cheaper on validation (inside the noise), has the same 3 fraud misses on field A, has lower misroutes (0.8%) and the highest intent accuracy among qualifying setups (90.0%). It costs a second vectorizer. Either is defensible: the simplicity rule picks the first, and a preference for the lowest misroute rate would pick the second. **This choice is the Baseline Owner's to make and record.**

**Against today's baseline:** Rs 402 per 1,000 cheaper on validation, about a third cheaper on field A (Rs 23,644 against Rs 35,911), and 2 fewer fraud misses on other people's wording. **Field A is not an independent test of the pick.** The grid used it to reject 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and to decide which stage 1 setups went on to stage 2, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

---

## 6. What to do next

1. **Choose between the pick and the alternative,** and record it in `docs/DECISIONS.md`. A draft entry is in `context/baseline/baseline_grid.md`, section 9.8. Review it with Kunal, since it replaces draft DEC-007.
2. **Switch `src/settings.py`** to the chosen features and the `to_human` fraud rule. Rerun `baseline.py`, `sweep.py` and `chart.py`.
3. **Address the freeze-account gap (finding 2).** Raise a change request with three example messages and the cost effect. Add a "freeze, lock or block my account" guard to `src/predict.py`.
4. **Commit `src/grid.py` with `results/val/grid/`.** The commit that adds them is their record; no rerun is needed. For run 2: skip the duplicate lemma-plus-character-only runs, require at most 4 of 100 out of scope on validation (section 2.2), and search C below 3.
5. **Collect and score field sample B.** It is now the only fully independent check (see section 7).
6. **Guard against confident out-of-scope leaks** (section 2.2), either with a banking-vocabulary coverage check in `src/predict.py` or with the out-of-scope class. Test it on validation; it cannot be tested on field A.

---

## 7. Caveats

- **One split, no error bars.** The top setups are within the noise of each other on validation.
- **Field A has been used to reject 71 models and to filter the stage 2 seeds,** so it is no longer a fully independent test. The pick's field A numbers are somewhat optimistic, and field B is the next honest check.
- **Field A's fraud misses are almost all one intent** (`freeze_account`). Its fraud measure is narrow, not a general test of fraud safety.
- **Some reasons are inferred, not proven:** findings 5, 7, 8 and 10 are marked "likely" or "partly understood", and finding 4 holds only for setups with character features. Findings 2, 3, 6, 9, 11 and 12 rest on direct measurements.
- **Commit status at the time of this analysis:** the grid code and results were not yet committed. They are now present in this checkout; see `context/baseline/issues.md` for current release status.
