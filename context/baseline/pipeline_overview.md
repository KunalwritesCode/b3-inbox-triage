# The whole process, block by block

One walk through the project from the bank's brief to the verdict, as a chain of small DAGs. Each block says what goes in, what happens, what comes out and which file holds the detail. Read top to bottom: every block feeds the next.

Historical overview, state as of Wed 9 Dec 2026. Several blocks describe the pre-DEC-014 baseline and pre-freeze status. Later work selected DEC-014, scored field sample B, and ran the keyword router and baseline on the frozen test. Use `context/final_metrics.md`, `context/baseline/issues.md`, and the root README for current outcomes.

| Block | Question it answers | Detail in |
|---|---|---|
| 1 | What does the bank want, and how does it score? | `metrics.md` §1–3, `keyword_router.md` §1, §5 |
| 2 | Where does every message come from? | `data_flow.md` §0–1 |
| 3 | How are the sets built and checked? | `data_flow.md` §2–4, §9.2 |
| 4 | How bad is today's system? | `keyword_router.md` |
| 5 | How does one model turn text into a decision? | `data_flow.md` §5, §9.3 |
| 6 | How is a model's operating point chosen? | `data_flow.md` §5.2, `metrics.md` §5.2 |
| 6b | What does each part of an operating point do, and which options exist? | `data_flow.md` §5.1, `grid_run_1.md` finding 6, `baseline_choice.md` §4F |
| 7 | Which choices exist, and which were tried first? | `baseline_choice.md` |
| 8 | How was the search narrowed to 94 models? | `baseline_grid.md` §1–3, §10 |
| 9 | How does the grid pick a winner? | `baseline_grid.md` §4, §9, `data_flow.md` §8 |
| 10 | What did the grid find, and why? | `grid_run_1.md` §2, §4 |
| 11 | What decides the final verdict? | `data_flow.md` §6, `metrics.md` §7 |
| 12 | What is still open? | `issues.md` |
| 13 | How should a confidence of 0.55 be read, and how does one message flow? | `baseline_choice.md` §4E, `grid_run_1.md` findings 3 and 6, `src/baseline.py` |

---

## The whole chain

```mermaid
flowchart TD
    B1["1. Brief and scoring<br/>7 queues + HUMAN, 5 terms, cost formula"]
    B2["2. Raw sources<br/>Banking77 + CLINC150"]
    B3["3. Build and check the sets<br/>train · validation · field A · frozen test"]
    B4["4. Reference: keyword router<br/>Rs 70,693 per 1,000, fails 3 of 5"]
    B5["5. One model: text → queue or HUMAN"]
    B6["6. Operating point<br/>126 points, cheapest passing"]
    B7["7. Design choices + one-change variants"]
    B8["8. Trim the search: 77,760 → 94 models"]
    B9["9. Grid run: choose on validation,<br/>reject on field A, rank, tie-break"]
    B10["10. Findings: why the pick wins"]
    B11["11. Verdict: field B, frozen test at v1-freeze"]
    B12["12. Open issues and next steps"]

    B1 --> B2 --> B3
    B3 --> B4
    B1 --> B4
    B3 --> B5 --> B6
    B1 --> B6
    B4 -->|"sets the bar"| B7
    B6 --> B7 --> B8 --> B9 --> B10 --> B11
    B10 --> B12
    B11 --> B12

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef verdict fill:#fee2e2,stroke:#dc2626,color:#000
    class B5 learn
    class B6,B7,B8,B9 choose
    class B10 reject
    class B11 verdict
```

**Colour key, used throughout:** blue = training, green = choosing on validation, amber = rejecting on field A, red = the bank's verdict.

---

## Block 1. The brief and how the bank scores

An invented Indian digital bank gets about 40,000 support messages a week. Each must go to one of seven queues, or to **HUMAN**, a person who reads it and routes it by hand. Everything in `client/` is the bank's and is used unchanged.

```mermaid
flowchart LR
    MSG["Message"] --> SYS["Triage system"]
    SYS --> Q["One of 7 queues<br/>FRAUD · CARDS · CHARGES · TRANSFERS<br/>TOPUPS · ACCOUNT · CASH"]
    SYS --> H["HUMAN"]
    Q --> CNT["Counts in client/accept.py metrics()<br/>n · auto · mis · fraud_missed · oos_auto · humans"]
    H --> CNT
    CNT --> COST["Cost per 1,000 =<br/>(40·mis + 12·humans + 2,000·fraud_missed) ÷ n × 1,000"]
    CNT --> T["5 terms T1–T5"]
    COST --> T
    T --> V{"All 5 pass?"}
    V -->|"yes"| OK["Accepted"]
    V -->|"no"| NO["No go-live"]
```

**The five terms** (judged officially on the frozen test; scaled down on other sets):

| # | Term | Frozen test | Validation | Field A |
|---|---|---|---|---|
| T1 | Fraud auto-routed to a wrong queue | ≤ 4 of 240 | ≤ 2 of 160 | ≤ 1 of 90 |
| T2 | Out-of-scope auto-routed | ≤ 30 of 300 | ≤ 10 of 100 | n/a (none in set) |
| T3 | Misroutes among auto-routed | ≤ 3% | ≤ 3% | ≤ 3% |
| T4 | Messages auto-routed | ≥ 70% | ≥ 70% | ≥ 70% |
| T5 | Cost per 1,000 | < Rs 12,000 | < Rs 12,000 | < Rs 12,000 |

**What the costs imply:**

- Sending everything to a person costs exactly Rs 12,000, so it fails T5 (the limit is *below*) and T4.
- A fraud message in a wrong queue costs Rs 2,040 in all. On validation one such miss moves cost by Rs 971 per 1,000; a misroute moves it by Rs 19, a hand-over by Rs 6.
- Break-even: hand over when the system is more than 30% likely to be wrong (12 ÷ 40). If the wrong answer could be fraud, hand over unless it is about 99.4% sure (12 ÷ 2,040). This is why a fraud rule exists.

**The client's three claims to test:**

1. "About one message in five lands in the wrong queue." → Block 4.
2. "A vendor quoted 93% accuracy on the 77 intents." → Block 10, finding 11.
3. "Our customers write the same way as your data." → Block 10, finding 12.

The PRD sets stricter team targets on validation (≤ 2 of 160 fraud, ≤ 8 of 100 out-of-scope, ≤ 2.5% misroutes, ≥ 72.5% auto, ≤ Rs 10,000), but the code checks the bank's limits. See `metrics.md` §4 and §8.

---

## Block 2. Raw sources

Two public datasets, nothing else. `client/build_data.py` downloads them into `data/raw/` and checks every file's SHA-256 against the bank's copy.

```mermaid
flowchart LR
    BD["client/build_data.py<br/>download + SHA-256 check"] --> B77TR["Banking77 train<br/>10,003 msgs · 77 intents"]
    BD --> B77TE["Banking77 test<br/>3,080 msgs"]
    BD --> CL["CLINC150 data_full.json"]
    CL --> OTR["oos_train · 100"]
    CL --> OV["oos_val · 100"]
    CL --> OTE["oos_test · 300 picked by SHA-256"]
    CL --> CT["test, 12 banking intents × 30 = 360"]
    MAP["client/intent_to_queue.csv<br/>77 intents → 7 queues"]
    FMAP["client/field_a_map.csv<br/>12 CLINC150 intents → queues"]
```

- **Banking77** gives the bank-style messages. The bank's map turns its 77 intents into the 7 queues.
- **CLINC150** gives two things: out-of-scope messages (chit-chat, other services) in three separate sets, and 360 banking messages from *different writers*.
- `data/raw/` is gitignored; run `python client/build_data.py` before rebuilding the split.

---

## Block 3. Build and check the four sets

Only Banking77 *train* is split. Everything else is held out whole. `src/data.py` builds the split and stops on any check failure.

```mermaid
flowchart TD
    A["Banking77 train · 10,003"] --> B["Map intent → queue<br/>stop if missing or duplicate"]
    B --> C["Add ids b77_00000 …<br/>normalise text: lower case, no punctuation"]
    C --> D["StratifiedGroupKFold, 5 folds, seed 42<br/>stratify = queue · group = normalised text"]
    D -->|"folds 2–5"| TR["train.csv · 8,003<br/>77 intents, no OOS"]
    D -->|"fold 1"| VB["Banking77 validation · 2,000"]
    VB --> G1{"Text also in training?"}
    G1 -->|"yes"| S1["STOP"]
    G1 -->|"no"| ADD["Add oos_val · 100<br/>queue = OUT_OF_SCOPE"]
    ADD --> G2{"Overlap with Banking77 validation?"}
    G2 -->|"yes"| S2["STOP"]
    G2 -->|"no"| VAL["val.csv · 2,100"]

    CT["CLINC150 test, 12 intents"] --> FA["field_a.csv · 360<br/>90 fraud, 0 OOS"]
    TE["Banking77 test · 3,080"] --> FZ["frozen_test.csv · 3,380"]
    OTE["oos_test · 300"] --> FZ

    TR --> LK["client/accept.py leaks<br/>val and field A in training must be 0<br/>frozen overlap reported (19 texts, DEC-001)"]
    VAL --> LK
    FA --> LK
    FZ --> LK

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef verdict fill:#fee2e2,stroke:#dc2626,color:#000
    class TR learn
    class VAL choose
    class FA reject
    class FZ verdict
```

**The four sets and their jobs:**

| Set | Size | Fraud | OOS | Job | Rule |
|---|---|---|---|---|---|
| Training | 8,003 | 8% | 0 | **Fit** | The only set the model learns from |
| Validation | 2,100 | 160 | 100 | **Choose** | Features, C, threshold, fraud rule |
| Field sample A | 360 | 90 (25%) | 0 | **Reject** | Yes/no filter; never ranks, never tunes |
| Frozen test | 3,380 | 240 | 300 | **Verdict** | Run once per system at `v1-freeze` |

**Queue mix (train / validation):** CHARGES 2,048 / 512 · CARDS 1,912 / 478 · TRANSFERS 1,127 / 282 · TOPUPS 951 / 237 · ACCOUNT 811 / 202 · FRAUD 639 / 160 · CASH 515 / 129 · OUT_OF_SCOPE 0 / 100.

**Where the three out-of-scope sets go:** `oos_val` sits inside validation; 300 of `oos_test` sit inside the frozen test; `oos_train` is unused except in 12 grid runs that add a 78th class (none picked). None of the three overlaps another or Banking77 after normalising.

**Why field A matters:** validation comes from the same writers as training, so a model can score well by learning Banking77's style. Field A asks whether it still works when someone else writes the message.

---

## Block 4. Reference first: the bank's keyword router

Before building anything, measure what the bank does today. `src/keyword_router.py` replays the bank's seven regex rules from `client/keyword_rules.csv` (never edited). Nothing is trained.

```mermaid
flowchart TD
    M["Message"] --> R1{"1 FRAUD<br/>stolen · fraud · don't recognise · lost my card …"}
    R1 -->|"match"| QF["FRAUD"]
    R1 -->|"no"| R2{"2 CASH<br/>atm · cash · withdraw"}
    R2 -->|"match"| QC["CASH"]
    R2 -->|"no"| R3{"3 TOPUPS"}
    R3 -->|"match"| QT["TOPUPS"]
    R3 -->|"no"| R4{"4 TRANSFERS<br/>transfer · receiv …"}
    R4 -->|"match"| QTR["TRANSFERS"]
    R4 -->|"no"| R5{"5 CHARGES<br/>fee · charged · exchange rate …"}
    R5 -->|"match"| QCH["CHARGES"]
    R5 -->|"no"| R6{"6 ACCOUNT"}
    R6 -->|"match"| QA["ACCOUNT"]
    R6 -->|"no"| R7{"7 CARDS<br/>card · pin · apple pay …"}
    R7 -->|"match"| QCA["CARDS"]
    R7 -->|"no"| H["HUMAN"]
```

First match wins; case is ignored (our one interpretation, `KEYWORD_IGNORE_CASE = True`; case-sensitive gives the same verdict).

**Results:**

| Term | Validation | Field A |
|---|---|---|
| T1 fraud to a wrong queue | **64 of 160** · FAIL | **26 of 90** · FAIL |
| T2 OOS auto-routed | 2 of 100 · pass | n/a |
| T3 misroutes | **22.5%** · FAIL | 11.5% · FAIL |
| T4 auto-routed | 74.9% · pass | 72.5% · pass |
| T5 cost per 1,000 | **Rs 70,693** · FAIL | Rs 151,078 · FAIL |

**Why it fails:**

- **Fraud in other words.** "Someone stole my card" misses `\bstolen\b`; "I don't remember withdrawing" falls through to CASH. 86% of the cost is the 64 fraud misses.
- **Rule order.** CASH (rule 2) and TRANSFERS (rule 4) catch charges questions before CHARGES (rule 5): 163 CHARGES misroutes.
- **No keyword at all.** 430 in-scope messages go to a person.

**What it settles:** claim 1 is supported (22.5% ≈ one in five). The router sets the bar every model must beat.

---

## Block 5. One model: from text to a decision

The baseline is TF-IDF plus logistic regression (`src/baseline.py`, settings in `src/settings.py`). The same path runs on validation, field A and, at the end, the frozen test.

```mermaid
flowchart TD
    TR["train.csv · 8,003"] --> FIT["Fit TF-IDF + logistic regression<br/>label = 77 intents, not queues"]
    FIT --> PKL["models/baseline.pkl"]
    M["Message"] --> V["TF-IDF vector"]
    PKL --> LR["Logistic regression"]
    V --> LR
    LR --> P77["77 intent probabilities"]
    P77 --> P7["Sum by queue → 7 queue probabilities<br/>top queue + confidence"]
    P7 --> FR{"Fraud rule<br/>P(FRAUD) ≥ level?"}
    FR -->|"to_fraud"| QF["FRAUD"]
    FR -->|"to_human, top ≠ FRAUD"| H1["HUMAN"]
    FR -->|"no"| TH{"Confidence ≥ threshold?"}
    TH -->|"no"| H2["HUMAN<br/>how most OOS is caught"]
    TH -->|"yes"| Q["Top queue"]

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    class FIT,PKL learn
```

- **Why 77 intents, summed:** finer targets, and several weak FRAUD intents can add up to beat one strong intent elsewhere. Training on 7 queues was measured worse (Rs 3,876 against Rs 2,448).
- **How out-of-scope is caught:** the model has no "none of these" answer, so it spreads probability thin on unfamiliar text. The pick's mean confidence is 0.31 on OOS against 0.83 on banking messages, so the threshold hands them over.
- **Training intent accuracy is recorded but never used to choose.** It runs from 96.6% to 100% across the 94 grid models (pick 98.4%), about 10 points above validation. Every number that decides anything comes from a held-out set.
- **Original baseline:** word 1–2-grams, `sublinear_tf`, C = 10, threshold 0.55, `to_fraud` 0.3.

---

## Block 6. Choosing a model's operating point

The model's probabilities are saved once, then routed at many operating points without retraining. Each model gets its own point, because confidence means different things to different models.

```mermaid
flowchart LR
    P["Queue probabilities<br/>on validation"] --> GRID["Thresholds 0.10–0.95 step 0.05 (18)<br/>× fraud rules (7):<br/>none · to_fraud 0.2/0.3/0.4 · to_human 0.1/0.2/0.3<br/>= 126 points"]
    GRID --> SC["Score each with client metrics()"]
    SC --> PS{"Passes all 5 terms<br/>on validation?"}
    PS -->|"no"| X["Discard point"]
    PS -->|"yes"| KEEP["Passing points"]
    KEEP --> CH["Cheapest passing point<br/>= the model's operating point"]

    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    class GRID,SC,KEEP,CH choose
```

- `src/sweep.py` does this for the baseline (thresholds from 0.30: 98 points, 38 pass). `src/grid.py` does it for every grid model (126 points).
- The grid's pass/fail agrees with the client's own `verdicts()` on all 11,844 scored points: 0 disagreements.
- **Original baseline on validation:** 0.55 + `to_fraud` 0.3 → 83.1% auto, 1.3% misroutes, 0 of 160 fraud, 5 of 100 OOS, **Rs 2,448**. Passes all five; Rs 68,000 per 1,000 below the router.

---

## Block 6b. The operating point in detail

Every results table in this project has a **Point** row, for example "0.50, `to_human` 0.1". This block explains what that means, which options exist and why each model ends up with a different point.

An operating point has two parts:

1. **A threshold:** the lowest confidence at which the system routes a message on its own.
2. **A fraud rule and its level:** an extra safety check on P(FRAUD), the probability that the message is fraud.

Changing the point never retrains the model. The saved queue probabilities are simply re-routed, which is why 126 points per model are cheap to score.

### 6b.1 The order in which the point acts

```mermaid
flowchart TD
    P7["7 queue probabilities<br/>top queue + confidence"] --> FRT{"Which fraud rule?"}
    FRT -->|"to_fraud at p"| TF{"P(FRAUD) ≥ p?"}
    TF -->|"yes"| QF["FRAUD<br/>even if not top, even if confidence is low"]
    TF -->|"no"| TH
    FRT -->|"to_human at p"| TU{"P(FRAUD) ≥ p<br/>and top queue ≠ FRAUD?"}
    TU -->|"yes"| H1["HUMAN"]
    TU -->|"no"| TH
    FRT -->|"none"| TH{"Confidence ≥ threshold?"}
    TH -->|"no"| H2["HUMAN"]
    TH -->|"yes"| Q["Top queue"]
```

Two details matter:

- **`to_fraud` bypasses the threshold.** Once P(FRAUD) reaches p, the message goes to FRAUD whatever the top queue and confidence are.
- **`to_human` acts only when FRAUD is *not* on top.** If FRAUD is the top queue, the message falls through to the threshold check: FRAUD if confident enough, otherwise HUMAN.

### 6b.2 The options searched

| Part | Options | Count |
|---|---|---|
| Threshold | 0.10, 0.15, … 0.95 (step 0.05) | 18 in the grid; 14 in `src/sweep.py`, which starts at 0.30 |
| Fraud rule | `none` | 1 |
| | `to_fraud` at 0.2, 0.3, 0.4 | 3 |
| | `to_human` at 0.1, 0.2, 0.3 | 3 |
| **Points per model** | 18 × 7 | **126** (98 in the sweep) |

**Raising the threshold:**

| Effect | Cost | Term |
|---|---|---|
| More messages handed over | +Rs 12 each | T4 auto-routed falls, T5 cost rises |
| Fewer confident-but-wrong routes | −Rs 40 per misroute avoided | T3 misroutes fall |
| More out-of-scope caught (their mean confidence is 0.31) | — | T2 falls |

Too low a threshold fails T3 or T2; too high fails T4. The cheapest passing point lies between.

**The fraud rule:**

| Rule | A flagged message goes to | Cost if it was *not* fraud | Cost if it *was* fraud and went uncaught |
|---|---|---|---|
| `to_fraud` at p | FRAUD queue | Rs 40 (misroute into the fraud desk) | Rs 2,040 |
| `to_human` at p | HUMAN | Rs 12 (a hand-over) | Rs 2,040 |
| `none` | the threshold decides | — | — |

A lower p catches more fraud but flags more innocent messages. Because a wrong `to_human` flag costs only Rs 12, `to_human` can afford a low level (0.1). `to_fraud` needs a higher one (0.3) to avoid filling the fraud desk with misroutes.

### 6b.3 One message under each of the four points

**Example A:** CARDS 0.62, FRAUD 0.18, CHARGES 0.12, … The message is really fraud.

| Point | Fraud rule step | Threshold step | Result | Cost |
|---|---|---|---|---|
| 0.55, `to_fraud` 0.3 | 0.18 < 0.3, no action | 0.62 ≥ 0.55 | CARDS | **Rs 2,040** (fraud missed) |
| **0.50, `to_human` 0.1** | 0.18 ≥ 0.1, top ≠ FRAUD | — | **HUMAN** | **Rs 12** |
| 0.55, `to_human` 0.2 | 0.18 < 0.2, no action | 0.62 ≥ 0.55 | CARDS | Rs 2,040 |
| 0.60, `to_human` 0.2 | 0.18 < 0.2, no action | 0.62 ≥ 0.60 | CARDS | Rs 2,040 |

**Example B:** CARDS 0.45, FRAUD 0.35, … The message is not fraud.

| Point | Result | Cost |
|---|---|---|
| 0.55, `to_fraud` 0.3 | FRAUD (0.35 ≥ 0.3) | Rs 40 misroute |
| any `to_human` point | HUMAN | Rs 12 |

The dangerous messages usually have P(FRAUD) between 0.1 and 0.3 with another queue on top. Only `to_human` at 0.1 catches them, and it is also the cheapest rule when it is wrong.

### 6b.4 Why each model in the results table has its own point

| Model | Point | Why it landed here |
|---|---|---|
| **Original baseline** (word 1–2, C = 10) | 0.55, `to_fraud` 0.3 | Chosen earlier by `src/sweep.py` (draft DEC-007): the cheapest passing point that kept a margin on all five terms. Validation Rs 2,448, 0 of 160 fraud missed. |
| **Pick** (char 2–5, C = 5) | 0.50, `to_human` 0.1 | Cheapest passing of its 126 points: the strictest fraud rule with a fairly low threshold. |
| **Closest alternative** (word 1 + char 2–5, C = 3) | 0.55, `to_human` 0.2 | Looser fraud rule, stricter threshold; this mix was cheapest for this model on validation. Still 3 of 90 fraud missed on field A. |
| **Validation-cheapest** (word 1–2 + char 2–5, C = 80) | 0.60, `to_human` 0.2 | More confident overall (mean 0.91), so it needs a higher threshold to keep misroutes and OOS inside the limits. The looser 0.2 rule plus high confidence on unfamiliar text give 16 fraud misses on field A. |

**Why not one shared point?** A confidence of 0.55 means different things for different models. The C = 80 model puts out higher numbers across the board, so 0.55 is a lower bar for it than for the pick. A shared point would favour whichever model happens to suit it (principle P3).

### 6b.5 How a point is chosen, then frozen

1. **Score** all 126 points on validation with the client's `metrics()`.
2. **Keep** only the points that pass all five terms (fraud ≤ 2 of 160, OOS ≤ 10 of 100, misroutes ≤ 3%, auto ≥ 70%, cost < Rs 12,000).
3. **Take the cheapest.** That is the point shown in the tables.
4. **Freeze it.** Field A is routed at this same point with no new search, which is why field A can reject a model without becoming a second tuning set.

**Evidence that the fraud rule matters most.** The pick at threshold 0.50 on validation:

| Fraud rule | Fraud missed (of 160) | Handed to a person | Cost per 1,000 |
|---|---|---|---|
| none | 2 (at the limit) | 251 | Rs 3,853 |
| `to_fraud` 0.3 | 2 (at the limit) | 234 | Rs 3,832 |
| **`to_human` 0.1** | **0** | 278 | **Rs 2,046** |

- `to_human` at 0.1 flags 81 messages, 11 of them truly fraud, at Rs 12 each. `to_fraud` at 0.3 overrides one message, and it is not fraud.
- Across the grid, `to_human` gave the cheapest point for **75 of 94** models, against 15 for `to_fraud` and 4 for no rule.
- **Part of the improvement over the original baseline comes from the point, not the features.** The same original model appears in the grid's stage 1 table at Rs 2,385, against Rs 2,448 at its 0.55 + `to_fraud` 0.3 point. The table does not record which point gave Rs 2,385; `results/val/grid/models.csv` does.

### 6b.6 Options that exist but were not searched

From `baseline_choice.md` §4F and `issues.md`.

| Option | Idea | Status |
|---|---|---|
| Per-queue thresholds | Stricter thresholds for weak queues (CASH, TRANSFERS) | Not used: 7 numbers to fit on 2,100 messages risks overfitting |
| Margin rule | Hand over if top minus second probability is small | Not measured |
| OOS guards | A 78th OOS class, or a check of how many words were seen in training | OOS class tried in stage 2 (mixed); vocabulary check proposed for `predict.py` |
| Empty or nonsense input → HUMAN | Guard before the model runs | Required (R7, D3); belongs in `predict.py` |
| "Freeze my account" guard → HUMAN | Targets the field A fraud misses | Designed after seeing field A, so it must be tested on field B (issue C3) |
| Cost-optimal rule | Auto-route only if 40 × P(wrong) + 2,000 × P(fraud and wrong) < 12 | Needs calibrated probabilities, and calibration made routing worse |

**Consequences for the code:**

- `src/settings.py` still uses `to_fraud` 0.3. Switching to the pick's or the alternative's `to_human` point is part of issue C1.
- After a fraud-rule override, the confidence column still shows the top queue's probability, not the chosen queue's. Issue C2 fixes this.

---

## Block 7. The design space, and one-change variants

`baseline_choice.md` lists every knob in the pipeline and measures ten one-change variants, each at its own best validation point, then checks field A at that point.

```mermaid
flowchart LR
    A["A. Training data<br/>OOS class? cleaning?<br/>stem / lemma?"] --> C["C. Features<br/>word / char n-grams,<br/>min_df, sublinear"]
    C --> B["B. Labels<br/>77 intents · 7 queues · +OOS"]
    B --> D["D. Fit<br/>C, class weights, penalty"]
    D --> E["E. Confidences<br/>sum by queue, calibration"]
    E --> F["F. Decision rule<br/>threshold, fraud rule, guards"]
    F --> G["G. Judge<br/>validation only, client scorer,<br/>one change at a time"]
```

**What the variants showed** (validation cost → field A fraud missed of 90):

| Variant | Validation | Field A fraud |
|---|---|---|
| Original (word 1–2, C = 10) | Rs 2,448 | 5 |
| C = 1 | no point passes | — |
| C = 100 | Rs 2,059 | **16** (trap) |
| Word unigrams | Rs 2,339 | 2 |
| Char 2–5 | Rs 2,869 | 5 |
| **Word 1–2 + char 2–5** | **Rs 2,137** | **1** |
| 7 queues | Rs 3,876 | 2 |
| Balanced class weights | Rs 2,270 | 7 |

**Lessons carried forward:** character n-grams help; large C overfits Banking77's phrasing; every variant fails field A; choose on validation and use field A only to reject. These numbers came from an uncommitted scratch script (issue C4), so the grid replaces them as the record.

---

## Block 8. Narrowing the search to 94 models

Every combination of the knobs is 77,760 models: about three weeks of computing, and a winner partly chosen by luck on one validation set. The search was trimmed in agreed steps, then run in three stages.

```mermaid
flowchart TD
    ALL["Every combination<br/>77,760 models"] -->|"fix sublinear_tf, l2, no stop words;<br/>drop spaCy, word 1–3, min_df 3"| S1P["First staged plan · 107"]
    S1P -->|"drop training on 7 queues"| P2["95"]
    P2 -->|"drop Snowball stemming;<br/>C 1–80 in steps of 10"| P3["131"]
    P3 -->|"log-spaced C: 3, 5, 10, 20, 40, 80;<br/>sigmoid calibration only"| P4["94 models"]
    P4 --> ST1["Stage 1 · 72 models<br/>2 preprocessing × 6 feature sets × 6 C"]
    ST1 -->|"3 cheapest that pass the field A check"| ST2["Stage 2 · 21 new models<br/>labels ± OOS × class weight × min_df 1/2"]
    ST2 -->|"best 1"| ST3["Stage 3 · 1 new model<br/>± sigmoid calibration"]

    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    class ST1,ST2,ST3 choose
```

- **Stage 1 feature sets:** word (1,1), word (1,2), char (2,5), word (1,1) + char (2,5), word (1,2) + char (2,5), word (1,2) + char (3,5). Preprocessing is none or WordNet lemmatization (word features only).
- **Run:** 94 models × 126 points = 11,844 scored points, 3 models at a time, **17.5 minutes**, no interruptions.
- **Checkpointing:** one row per finished model in `results/val/grid/models.csv`, all its points in `points.csv`; a rerun skips finished keys.

---

## Block 9. How the grid picks a winner

This is the heart of the process. Each model goes through train → choose → reject → rank.

```mermaid
flowchart TD
    T["TRAIN on train.csv"] --> SV["CHOOSE on validation<br/>126 points, keep cheapest passing"]
    SV --> P{"Any point passes all 5?"}
    P -->|"no"| O1["Out"]
    P -->|"yes"| FIX["Threshold + fraud rule now FIXED"]
    FIX --> FA["REJECT check on field A<br/>route at that SAME point, no new search"]
    FA --> FR{"More than 5 of 90 fraud<br/>to a wrong queue?"}
    FR -->|"yes"| O2["Rejected: less safe than the original baseline"]
    FR -->|"no"| POOL["Survivor"]
    POOL --> RK["Rank by VALIDATION cost"]
    RK --> TIE["Within Rs 200 of the cheapest = tied"]
    TIE --> SIM["Simplest wins: no lemma, fewer feature types,<br/>smaller C, no OOS class, no weights, no calibration"]
    SIM --> WIN["Pick"]

    classDef learn fill:#dbeafe,stroke:#2563eb,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    class T learn
    class SV,FIX,RK,TIE,SIM,WIN choose
    class FA,FR,O2 reject
```

**The principles behind each step** (`grid_run_1.md` §1):

| Principle | Rule | Why |
|---|---|---|
| P1 | The bank's scorer is the only scoreboard | A number the bank cannot reproduce is not evidence |
| P2 | Choose on validation, check on field A, never touch frozen | Any set used to choose stops being honest |
| P3 | Each model gets its own operating point | Confidence differs between models |
| P4 | Five terms are hard limits; cost ranks the rest | Failing one term means no go-live |
| P5 | Reject if field A fraud misses > 5 of 90 | Not less safe than today; reject, never rank |
| P6 | Under Rs 200 is a tie | About 10 misroutes, the noise of one split |
| P7 | Simplest wins among ties | Less to break, explain or overfit |
| P8 | Search in stages | 77,760 tries on one set would crown luck |

**Why the bar is 5, not the bank's 1:** no model of 94 reaches 1 of 90 (the best is 2), so the bank's rate would reject everything. The rule is relative: it stops going backwards, it does not certify.

**The funnel:**

```mermaid
flowchart LR
    A["94 trained"] -->|"all pass on validation"| B["94"]
    B -->|"> 5 of 90 fraud on field A"| X["71 rejected<br/>incl. the 3 cheapest:<br/>Rs 1,659–1,710, 16 missed each"]
    B -->|"≤ 5"| C["23 survivors"]
    C -->|"cheapest Rs 1,943;<br/>tie band to Rs 2,143;<br/>simplest wins"| D["Pick: char 2–5, C = 5<br/>0.50 + to_human 0.1<br/>Rs 2,046 · 3 of 90 missed"]

    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    classDef choose fill:#dcfce7,stroke:#16a34a,color:#000
    class X reject
    class D choose
```

**What each stage added:**

- **Stage 1:** the pick and its closest alternative both come from here. The validation-cheapest family (word 1–2 + char) misses 12–16 fraud on field A at every C.
- **Stage 2:** balanced class weights rejected all 12 times (9–13 fraud missed); `min_df=2` no gain; OOS class mixed. Only 4 of 21 qualify; none beats stage 1 by more than the tie band.
- **Stage 3:** sigmoid calibration on the pick made everything worse (Rs 2,408, 9 OOS, 8 fraud missed). Not used.

**The result:**

| | Original baseline | **Pick** | Closest alternative | Validation-cheapest |
|---|---|---|---|---|
| Setup | word 1–2, C = 10 | **char 2–5, C = 5** | word 1 + char 2–5, C = 3 | word 1–2 + char 2–5, C = 80 |
| Point | 0.55, `to_fraud` 0.3 | 0.50, `to_human` 0.1 | 0.55, `to_human` 0.2 | 0.60, `to_human` 0.2 |
| Val auto / misroutes | 83.1% / 1.3% | 86.8% / 1.3% | 86.2% / 0.8% | 91.6% / 1.8% |
| Val fraud / OOS | 0 / 5 | 0 / 4 | 0 / 4 | 0 / **10** |
| **Val cost** | Rs 2,448 | **Rs 2,046** | Rs 1,943 | Rs 1,659 |
| Intent accuracy | 88.2% | 89.2% | 90.0% | 90.1% |
| Training intent accuracy | 99.91% | 98.4% | 98.94% | 100% |
| **Field A fraud (of 90)** | 5 | **3** | 3 | **16** · rejected |
| Field A auto / cost | 46.1% / Rs 35,911 | 53.9% / Rs 23,644 | 52.2% / Rs 23,622 | 68.9% / Rs 96,511 |

**Field A is not an independent test of the pick.** It rejected 71 of 94 models at run 1's limit of 5 (87 of 94 at the DEC-014 limit of 3) and filtered the stage 2 seeds, so the pick's field A numbers are somewhat optimistic. Field sample B is the next honest check.

---

## Block 10. What the grid found, and why

The findings connect into one story: the model is safe on unfamiliar text only when it *knows it does not know*.

```mermaid
flowchart TD
    F1["F1. Validation cannot separate setups;<br/>field A can (fraud misses 2–20)"]
    F2["F2. Every field A fraud miss is<br/>'freeze my account': a meaning<br/>Banking77 never shows"]
    F3["F3. Cheapest on validation =<br/>most confident on new wording =<br/>most dangerous"]
    F4["F4. Small C (3–5) is safer"]
    F5["F5. Char n-grams help, modestly"]
    F6["F6. to_human beats to_fraud<br/>for 75 of 94 models"]
    F7["F7–F9. Balanced weights, min_df=2,<br/>calibration: all raise confidence<br/>or loosen safety → worse"]
    F11["F11. Intent accuracy 88–90%<br/>(training 97–100%),<br/>never 93%, and the wrong yardstick"]
    F12["F12. On field A, no setup reaches<br/>70% auto without missing 10+ fraud"]

    F1 --> F2
    F1 --> F3
    F3 --> F4
    F3 --> F7
    F3 --> F12
    F2 --> F12
    F5 --> F3
    F6 -.->|"cost asymmetry: Rs 12 vs Rs 40"| F3
    F3 --> F11

    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    class F2,F3,F12 reject
```

**The mechanism (finding 3):** an unsure model hands unfamiliar messages to a person (safe, Rs 12). An overconfident one routes them, and wrong on a freeze message means fraud in a wrong queue.

| | Mean confidence: validation → field A | Field A fraud → person | → wrong queue |
|---|---|---|---|
| Pick (char 2–5, C = 5) | 0.81 → **0.57** | 52 | 3 |
| Validation-cheapest (C = 80) | 0.91 → **0.73** | 31 | 16 |

**Why `to_human` wins (finding 6):** it can act at P(FRAUD) 0.1 because a wrong hand-over costs only Rs 12, while `to_fraud` needs 0.3 to avoid filling the fraud desk with Rs 40 misroutes. The dangerous messages sit between 0.1 and 0.3. For the pick, `to_human` 0.1 gives 0 fraud missed at Rs 2,046; `to_fraud` 0.3 gives 2 missed (at the limit) at Rs 3,832.

**Answers to the client's claims:**

| Claim | Evidence | Verdict |
|---|---|---|
| 1. One in five misrouted | Router: 22.5% | Supported |
| 2. Vendor's 93% on intents | Best 90.1%; and the most accurate setup is the least safe | Not reached; wrong yardstick |
| 3. Customers write like the data | Field A auto ~54% against 83–87% on validation | Evidence against |

**The out-of-scope margin is thin.** 4 of 100 on validation is consistent with 5 to 30 of 300 on the frozen test (Wilson 95% interval), against a limit of 30. The two worst leaks are confident (0.82, 0.93), so no threshold catches them. Run 2 should require at most 4 of 100, or 3 for real margin.

---

## Block 11. The verdict path

What remains between the pick and the bank's acceptance.

```mermaid
flowchart TD
    PK["Chosen setup<br/>(pick or alternative, A2)"] --> SET["Set in src/settings.py<br/>rerun baseline.py, sweep.py, chart.py"]
    SET --> PR["src/predict.py<br/>load model, no retraining<br/>empty or nonsense → HUMAN<br/>freeze guard → HUMAN"]
    PR --> FB["Field sample B<br/>~40 msgs from outside the team<br/>2 labellers, accept.py agree → kappa<br/>scored ONCE, never tuned on"]
    FB --> TAG["v1-freeze tag"]
    TAG --> FT["accept.py test on frozen test · 3,380<br/>once per system, logged in results/test_runs.log"]
    FT --> VD{"All 5 terms pass?"}
    VD -->|"yes"| ACC["Accepted"]
    VD -->|"no"| REJ["Not accepted"]

    NN["Neural model, src/neural.py<br/>own operating point, same 126-point search"] -.-> TAG
    KW["Keyword router"] -.-> TAG

    classDef verdict fill:#fee2e2,stroke:#dc2626,color:#000
    classDef reject fill:#fef3c7,stroke:#d97706,color:#000
    class FT,VD,ACC,REJ verdict
    class FB reject
```

**What we can already say honestly:**

- On Banking77-style wording, the pick passes all five terms with margin: 0 of 160 fraud (limit 2), 4 of 100 OOS (limit 10), 1.3% misroutes (limit 3%), 86.8% auto (limit 70%), Rs 2,046 (limit Rs 12,000).
- On other people's wording (field A), **every model fails** T1, T3, T4 and T5. The pick: 3 of 90 fraud (limit 1), 6.7% misroutes, 53.9% auto, Rs 23,644. Without its 3 fraud misses, field A cost would be about Rs 6,978, under the limit.
- The frozen test has not been touched. Its mix differs from validation: 8.9% OOS against 4.8%.

---

## Block 12. What is still open

From `issues.md`, in the suggested order.

```mermaid
flowchart TD
    A1["A1. One field A fraud limit<br/>bank 1 · PRD 2 · grid 5"] --> A2["A2. Pick vs closest alternative"]
    A2 --> A3["A3. Supersede draft DEC-007<br/>new entry from baseline_grid §9.8"]
    A2 --> C1["C1. Switch settings.py and rerun<br/>(code done, 225 tests pass)"]
    A3 --> DOC["B1–B9. One documentation pass<br/>PRD, DEC-008, stale counts and commits"]
    C1 --> D2["D2. src/predict.py<br/>with C2 confidence fix"]
    C3["C3. Freeze-account gap<br/>change request + guard to HUMAN"] --> D2
    C1 --> D3["D3. Field sample B<br/>the only fully independent check"]
    D2 --> D5["D5. README: verdict table,<br/>known limitations"]
    D3 --> D5
    D1["D1. Neural model, src/neural.py"] --> D5
    C1 --> E1["E1–E2. Commit, push, open PR"]
    DOC --> E1
```

| Group | Items | Owner |
|---|---|---|
| A. Decisions | A1 field A limit; A2 pick or alternative; A3 replace DEC-007 | Team; Rohit; Rohit + Kunal |
| B. Stale docs | PRD val size, sweep count, commit, risk rows; DEC-008 missing; DEC-007 double count | Kunal, Nitya, Rohit |
| C. Code | C1 settings switch; C2 confidence after fraud override; C3 freeze gap; C4 uncommitted variant script; C5 trim grid, OOS ≤ 4 | Rohit (+ Kunal on C3) |
| D. Stage 3 deliverables | Neural model, `predict.py`, field B, main video, README | Various |
| E. Housekeeping | Commit follow-ups; push branch and open PR | Rohit |

**Recommendations already made:** keep field A as a relative reject rule (3 is the better default for run 2) and report it honestly against the bank's rate; pick by simplicity unless misroute margin is valued more; send the freeze guard to HUMAN, not FRAUD; score field B once, after A2.

---

## Limits that run through every block

- **One split, no error bars.** Differences under Rs 200 per 1,000 are noise; one fraud miss is Rs 971.
- **Field A is narrow and no longer clean.** 12 intents, no TOPUPS or CASH, no OOS, and its fraud misses are almost all one intent. It was used to reject and to steer stage 2.
- **OOS rests on 100 messages.** The pick's 4 of 100 leaves no room on the frozen test's upper bound.
- **The code still ships the original baseline** until A2 and C1 are done.

---

## Block 13. Reading a confidence of 0.55, and the full message flow

This block answers two questions. What exactly is the number compared against the threshold 0.55? And what happens to one message, step by step, from its text to its queue? Code: `get_queue_probs` and `route` in `src/baseline.py` (the same logic is in `src/sweep.py` and `score_model` in `src/grid.py`).

### 13.1 Where the confidence comes from

| Step | What happens | Output |
|---|---|---|
| 1. Features | The text is turned into TF-IDF word and/or character n-grams | One sparse vector |
| 2. Model | Logistic regression scores all 77 Banking77 intents | 77 intent probabilities that sum to 1 |
| 3. Sum by queue | Each queue's probability is the **sum** of its intents' probabilities (`client/intent_to_queue.csv`) | 7 queue probabilities that sum to 1 |
| 4. Top queue | The queue with the highest probability | e.g. CARDS |
| 5. Confidence | **That queue's probability.** This is the number compared with 0.55 | e.g. 0.62 |

**Worked example (illustrative numbers).** Message: *"someone used my card and i didn't do it"*, which is really fraud.

| Intent | Queue | P(intent) |
|---|---|---|
| declined_card_payment | CARDS | 0.35 |
| pin_blocked | CARDS | 0.15 |
| card_arrival | CARDS | 0.12 |
| card_payment_not_recognised | FRAUD | 0.14 |
| compromised_card | FRAUD | 0.04 |
| 72 other intents | other queues | 0.20 in total |

| Queue | Sum | |
|---|---|---|
| **CARDS** | 0.35 + 0.15 + 0.12 = **0.62** | top queue, confidence = 0.62 |
| FRAUD | 0.14 + 0.04 = **0.18** | used by the fraud rule |
| the other five | 0.20 | |

No single intent passes 0.55, but the CARDS **queue** does, because summing pools the intents. The threshold is applied to the queue, not to the intent.

### 13.2 How to read "confidence ≥ 0.55"

1. **It is a cut-off, not a promise of 55% accuracy.** The model is **underconfident**. On validation, the original baseline's messages rated 0.50–0.55 were wrong only **9.7%** of the time, and those rated 0.60–0.70 only **3.9%** (`baseline_choice.md` §4E). A 0.55 message is right about 9 times in 10.
2. **Is auto-routing at 0.55 worth it? Check with the costs.** Routing on its own is cheaper than a hand-over when
   `40 × P(wrong) + 2,000 × P(wrong and fraud) < 12`.
   Ignoring fraud, this means **P(wrong) < 30%**. At 0.55 the real error rate is about 10%, so the expected cost is about 0.097 × 40 ≈ **Rs 3.9**, against **Rs 12** for a hand-over. Routing wins. The fraud term is why a separate fraud rule exists: one fraud misroute costs Rs 2,040, so even a small P(fraud) changes the sum.
3. **The comparison is "≥".** A confidence of exactly 0.55 is routed, and 0.549 is handed over.
4. **The floor is 1/7 ≈ 0.14.** With 7 queues the top one always has at least 0.14, so the useful range for a threshold is roughly 0.14 to 1.
5. **0.55 means different things for different models.** The pick averages 0.81 on validation, while the C = 80 model averages 0.91 (`grid_run_1.md` finding 3). The same 0.55 is a lower bar for a model that is confident by habit. That is why each model gets its own threshold, chosen on validation and then frozen (Block 6b.5).
6. **Low confidence is what catches unfamiliar text.** Out-of-scope messages average **0.31** against **0.83** for banking messages (pick), so most fall below the threshold and go to a person. On field A, the pick's mean drops from 0.81 to 0.57, which is why its "freeze my account" misses mostly go to HUMAN rather than to a wrong queue.
7. **Do not calibrate the routing model.** Calibration would make 0.55 mean "right 55% of the time", but it pushed confidence *up* on field A and made routing worse (`grid_run_1.md`, calibration finding). If agents need honest numbers, calibrate only the number shown to them.
8. **The confidence shown after a fraud override is wrong.** The output still reports the top queue's probability, even when the fraud rule sent the message elsewhere (issue C2; `predict.py` should report the chosen queue's probability).

### 13.3 The full message flow

The order in the code is fixed: the threshold decides first, the fraud rule may overrule it, and the OOS guard (models with an OOS class only) runs last.

```mermaid
flowchart TD
    T["Message text"] --> F["TF-IDF features"]
    F --> M["Logistic regression<br/>77 intent probabilities"]
    M --> S["Sum by queue<br/>7 queue probabilities"]
    S --> TOP["Top queue = highest queue<br/>confidence = its probability"]
    TOP --> TH{"STEP 1<br/>confidence ≥ threshold?"}
    TH -->|"yes"| R1["Provisional: top queue"]
    TH -->|"no"| R2["Provisional: HUMAN"]
    R1 --> FR{"STEP 2<br/>fraud rule"}
    R2 --> FR
    FR -->|"none"| KEEP["Keep provisional"]
    FR -->|"to_fraud at p"| TF{"P(FRAUD) ≥ p?"}
    TF -->|"yes"| FQ["FRAUD<br/>overrules step 1"]
    TF -->|"no"| KEEP
    FR -->|"to_human at p"| TU{"P(FRAUD) ≥ p<br/>and top ≠ FRAUD?"}
    TU -->|"yes"| HQ["HUMAN<br/>overrules step 1"]
    TU -->|"no"| KEEP
    KEEP --> OOS{"STEP 3 (OOS class only)<br/>P(OOS) > confidence?"}
    FQ --> OOS
    HQ --> OOS
    OOS -->|"yes"| H["HUMAN"]
    OOS -->|"no"| OUT["Final queue"]
```

### 13.4 The example message through both points

Using the worked example from 13.1: CARDS 0.62, FRAUD 0.18, really fraud.

| Step | Original baseline: 0.55, `to_fraud` 0.3 | Pick: 0.50, `to_human` 0.1 |
|---|---|---|
| Confidence | 0.62 (CARDS) | 0.62 (CARDS) |
| Step 1: threshold | 0.62 ≥ 0.55 → provisional CARDS | 0.62 ≥ 0.50 → provisional CARDS |
| Step 2: fraud rule | P(FRAUD) 0.18 < 0.3 → no action | 0.18 ≥ 0.1 and top is CARDS → **HUMAN** |
| Step 3: OOS guard | no OOS class → skip | no OOS class → skip |
| **Final** | **CARDS** | **HUMAN** |
| Cost | Rs 40 misroute + Rs 2,000 fraud penalty = **Rs 2,040** | hand-over **Rs 12** |

**Boundary cases at the original point (0.55, `to_fraud` 0.3):**

| Queue probabilities | Step 1 | Step 2 | Final |
|---|---|---|---|
| CARDS 0.55, FRAUD 0.10 | 0.55 ≥ 0.55 → CARDS | 0.10 < 0.3 | CARDS (exactly on the bar routes) |
| CARDS 0.54, FRAUD 0.10 | 0.54 < 0.55 → HUMAN | 0.10 < 0.3 | HUMAN |
| CARDS 0.45, FRAUD 0.35 | 0.45 < 0.55 → HUMAN | 0.35 ≥ 0.3 → FRAUD | FRAUD (rule overrules a low confidence) |
| FRAUD 0.40, CARDS 0.30 | 0.40 < 0.55 → HUMAN | 0.40 ≥ 0.3 → FRAUD | FRAUD |
| FRAUD 0.40, CARDS 0.30, under `to_human` 0.1 instead | 0.40 < 0.55 → HUMAN | FRAUD is on top → no action | HUMAN |

The last row shows the one case where `to_human` is weaker than `to_fraud`. When FRAUD is on top but below the threshold, `to_fraud` still sends the message to FRAUD, while `to_human` leaves it with a person. Both are safe outcomes; the person costs Rs 12 instead of a correct route at no cost.
