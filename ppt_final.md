# Baseline Storyline: From First Setup to DEC-014

> Presentation draft. Slides 1–2 follow the approved storyline; later slides can be added after review.

---

## Slide 1 — From 77,760 possibilities to the selected model

**Story:** We began with a large design space, narrowed it to a staged search, then compared each trained model at its own operating points before choosing the DEC-014 baseline.

| Search step | What it means |
|---|---|
| Full design space considered | 4 preprocessing × 15 feature sets × 2 TF settings × 3 `min_df` × 3 label setups × 6 C values × 2 class weights × 2 penalties × 3 calibration choices = **77,760 model configurations**. Estimated run time: about three weeks. |
| Refined staged grid | The first plan had 107 models; after narrowing the dimensions, the executed grid had **94 models**: 72 Stage 1 + 21 Stage 2 + 1 calibration model. |
| Operating points per trained model | **18 probability thresholds** (0.10–0.95, step 0.05) × **7 fraud-rule choices** (`none`, `to_fraud` at 0.20/0.30/0.40, `to_human` at 0.10/0.20/0.30) = **126 operating points**. The probability threshold is the minimum top-queue probability needed to auto-route; below it, send the message to HUMAN. Choose that model's cheapest point that passes all five validation terms. |
| Total scoring | 94 models × 126 points = **11,844 scored operating points**. |

**The five validation terms:** T1 fraud misses ≤2/160; T2 OOS auto-routes ≤10/100; T3 misroutes ≤3%; T4 automation ≥70%; T5 cost <Rs 12,000 per 1,000.

**What the fraud rules do:** `none` adds no override; `to_fraud` at 0.20, 0.30, or 0.40 sends a message to FRAUD when its fraud probability reaches that value; `to_human` at 0.10, 0.20, or 0.30 sends it to HUMAN at that fraud probability when another queue is top. Each is crossed with every probability threshold for each model.

**Probability-threshold example:** Suppose CARDS is the top queue with probability 0.62 and no fraud override applies. At a probability threshold of 0.60, auto-route to CARDS; at 0.65, send the message to HUMAN. The probability threshold checks confidence in the top queue, while a fraud-rule threshold checks the FRAUD probability.

**Choice preview — DEC-014:** character 2–5-grams, C = 5, threshold 0.50, `to_human` at 0.10. It passed all five validation terms at Rs 2,045.71 per 1,000. Later slides show how the stages produced this choice and why nearby alternatives were rejected.

**Speaker takeaway:** We narrowed a three-week search, tuned each model fairly, and used cost only among candidates that passed every validation condition.

*Sources: `context/baseline/baseline_grid.md` §§3–4, 9–10; `context/baseline/data_flow.md` §§5–6; `context/baseline/metrics.md` §§1–3; `context/baseline/pipeline_overview.md` blocks 8–10.*

---

## Slide 2 — How thresholds and fraud rules turn scores into routes

**Story:** Every trained model was evaluated at combinations of a confidence cutoff and one of seven fraud-rule choices. The cutoff decides whether the top queue is confident enough to automate; the fraud rule can override that candidate route.

```mermaid
flowchart TD
    P[Model probabilities for each message] --> Q[Find top queue and its probability]
    Q --> T{Top-queue probability at least chosen threshold?}
    T -->|Yes| A[Candidate route: top queue]
    T -->|No| H[Candidate route: HUMAN]
    P --> F[FRAUD probability]
    A --> R{Selected fraud rule}
    H --> R
    F --> R
    R -->|none| C[Keep candidate route]
    R -->|to_fraud: FRAUD probability meets cutoff| FR[Override route to FRAUD]
    R -->|to_human: FRAUD probability meets cutoff and another queue is top| HR[Override route to HUMAN]
    R -->|Fraud cutoff not met, or top queue is FRAUD for to_human| C
    C --> O{OOS class beats every queue?}
    FR --> O
    HR --> O
    O -->|Yes, for models with OOS class| OH[Final route: HUMAN]
    O -->|No OOS override| OUT[Final route: candidate or override]
```

**The 18 confidence thresholds:** 0.10–0.95, step 0.05. If the top queue score is 0.62, a 0.60 cutoff allows that queue to be automated; a 0.65 cutoff sends the message to HUMAN, unless a fraud rule overrides it.

**The 7 fraud-rule choices:** `none`; `to_fraud` at 0.20, 0.30, or 0.40; `to_human` at 0.10, 0.20, or 0.30. For `to_fraud`, reaching the fraud cutoff overrides the candidate route to FRAUD. For `to_human`, reaching the cutoff sends the message to HUMAN when the top queue is not FRAUD. The grid crossed each of these seven choices with each of the 18 confidence thresholds: **126 operating points per model**.

**Speaker takeaway:** The confidence cutoff measures certainty in the top queue; the fraud cutoff handles fraud risk separately. Each model gets its own combination, scored with the client metrics.

*Sources: `src/grid.py` `route()`; `context/baseline/data_flow.md` §5.1; `context/baseline/baseline_grid.md` §3.*

---

## Slide 3 — All 72 Stage 1 models at their best validation point

Each model is shown at its own lowest-cost validation point passing T1–T5. The point is the global queue-confidence threshold plus the selected fraud rule. Field A reports fraud misses for that same point; it was used to reject candidates, not to tune their operating points.

The added verdicts assess that point against bank limits, validation-scale bank terms, and the stricter PRD targets. Bank and validation terms use the same limits at validation scale. **All 72 pass bank and validation terms; 30 of 72 also pass every PRD target.**

| # | Configuration (preprocessing; features; C) | Best point (threshold; fraud rule) | T1 fraud /160 | T2 OOS /100 | T3 misroutes | T4 automation | T5 cost per 1,000 | Field A fraud /90  | Bank terms | Validation terms | PRD targets |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | none; word 1–2-gram+char 2–5; C=80 | 0.6; to_human 0.20 | 0/160 | 10/100 | 1.77% | 91.57% | Rs 1659.05 | 16/90 | Pass | Pass | Fail |
| 2 | none; word 1–2-gram+char 2–5; C=40 | 0.55; to_human 0.20 | 0/160 | 10/100 | 1.92% | 91.71% | Rs 1699.05 | 16/90 | Pass | Pass | Fail |
| 3 | none; word 1–2-gram+char 3–5; C=80 | 0.6; to_human 0.20 | 0/160 | 10/100 | 1.78% | 91.14% | Rs 1710.48 | 20/90 | Pass | Pass | Fail |
| 4 | none; word 1–2-gram+char 3–5; C=20 | 0.5; to_human 0.20 | 0/160 | 8/100 | 1.92% | 91.62% | Rs 1710.48 | 16/90 | Pass | Pass | Pass |
| 5 | none; word 1–2-gram+char 2–5; C=20 | 0.5; to_human 0.20 | 0/160 | 9/100 | 2.07% | 92.1% | Rs 1710.48 | 16/90 | Pass | Pass | Fail |
| 6 | none; word 1–2-gram+char 3–5; C=40 | 0.55; to_human 0.20 | 0/160 | 10/100 | 1.97% | 91.71% | Rs 1718.1 | 17/90 | Pass | Pass | Fail |
| 7 | none; word 1–2-gram+char 2–5; C=10 | 0.45; to_human 0.20 | 0/160 | 9/100 | 2.27% | 92.43% | Rs 1746.67 | 16/90 | Pass | Pass | Fail |
| 8 | WordNet lemma; word 1–2-gram+char 2–5; C=80 | 0.65; to_human 0.10 | 0/160 | 9/100 | 1.58% | 90.19% | Rs 1748.57 | 13/90 | Pass | Pass | Fail |
| 9 | none; word 1–2-gram+char 2–5; C=5 | 0.4; to_human 0.20 | 0/160 | 9/100 | 2.32% | 92.33% | Rs 1777.14 | 16/90 | Pass | Pass | Fail |
| 10 | WordNet lemma; word 1–2-gram+char 3–5; C=40 | 0.65; to_human 0.20 | 0/160 | 8/100 | 1.54% | 89.76% | Rs 1780.95 | 13/90 | Pass | Pass | Pass |
| 11 | WordNet lemma; word 1–2-gram+char 2–5; C=10 | 0.5; to_human 0.20 | 0/160 | 10/100 | 1.94% | 90.9% | Rs 1796.19 | 11/90 | Pass | Pass | Fail |
| 12 | none; word 1–2-gram+char 3–5; C=10 | 0.45; to_human 0.20 | 0/160 | 10/100 | 2.28% | 92.0% | Rs 1798.1 | 15/90 | Pass | Pass | Fail |
| 13 | WordNet lemma; word 1–2-gram+char 2–5; C=40 | 0.6; to_human 0.10 | 0/160 | 10/100 | 1.84% | 90.52% | Rs 1803.81 | 10/90 | Pass | Pass | Fail |
| 14 | WordNet lemma; word 1–2-gram+char 2–5; C=20 | 0.55; to_human 0.10 | 0/160 | 10/100 | 1.79% | 90.33% | Rs 1807.62 | 8/90 | Pass | Pass | Fail |
| 15 | none; word 1-gram+char 2–5; C=20 | 0.6; to_human 0.10 | 0/160 | 10/100 | 1.64% | 89.86% | Rs 1807.62 | 7/90 | Pass | Pass | Fail |
| 16 | none; word 1–2-gram+char 3–5; C=5 | 0.4; to_human 0.20 | 0/160 | 9/100 | 2.33% | 92.05% | Rs 1811.43 | 15/90 | Pass | Pass | Fail |
| 17 | WordNet lemma; word 1–2-gram+char 3–5; C=80 | 0.65; to_human 0.10 | 0/160 | 9/100 | 1.85% | 90.33% | Rs 1826.67 | 15/90 | Pass | Pass | Fail |
| 18 | WordNet lemma; word 1–2-gram+char 3–5; C=10 | 0.5; to_human 0.20 | 0/160 | 10/100 | 1.99% | 90.81% | Rs 1826.67 | 13/90 | Pass | Pass | Fail |
| 19 | none; word 1–2-gram+char 2–5; C=3 | 0.4; to_human 0.20 | 0/160 | 6/100 | 2.04% | 90.9% | Rs 1834.29 | 12/90 | Pass | Pass | Pass |
| 20 | WordNet lemma; word 1–2-gram+char 2–5; C=5 | 0.45; to_human 0.20 | 0/160 | 10/100 | 2.14% | 91.19% | Rs 1838.1 | 11/90 | Pass | Pass | Fail |
| 21 | WordNet lemma; word 1–2-gram+char 3–5; C=20 | 0.55; to_human 0.10 | 0/160 | 9/100 | 1.9% | 90.38% | Rs 1840.0 | 9/90 | Pass | Pass | Fail |
| 22 | none; word 1–2-gram+char 3–5; C=3 | 0.45; to_fraud 0.20 | 0/160 | 3/100 | 1.95% | 90.38% | Rs 1859.05 | 10/90 | Pass | Pass | Pass |
| 23 | none; word 1-gram+char 2–5; C=10 | 0.55; to_human 0.10 | 0/160 | 8/100 | 1.6% | 89.14% | Rs 1874.29 | 6/90 | Pass | Pass | Pass |
| 24 | none; word 1-gram+char 2–5; C=3 | 0.55; to_human 0.20 | 0/160 | 4/100 | 0.83% | 86.19% | Rs 1942.86 | 3/90 | Pass | Pass | Pass |
| 25 | none; word 1-gram+char 2–5; C=5 | 0.5; to_human 0.10 | 0/160 | 6/100 | 1.82% | 89.14% | Rs 1950.48 | 6/90 | Pass | Pass | Pass |
| 26 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 0.5; to_human 0.10 | 0/160 | 8/100 | 1.61% | 88.48% | Rs 1954.29 | 5/90 | Pass | Pass | Pass |
| 27 | WordNet lemma; word 1–2-gram+char 3–5; C=3 | 0.5; to_human 0.20 | 0/160 | 4/100 | 1.15% | 87.0% | Rs 1960.0 | 4/90 | Pass | Pass | Pass |
| 28 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 0.5; to_human 0.20 | 0/160 | 4/100 | 1.15% | 87.0% | Rs 1960.0 | 4/90 | Pass | Pass | Pass |
| 29 | none; char 2–5; C=10 | 0.55; to_human 0.10 | 0/160 | 6/100 | 1.41% | 87.57% | Rs 1986.67 | 6/90 | Pass | Pass | Pass |
| 30 | WordNet lemma; char 2–5; C=10 | 0.55; to_human 0.10 | 0/160 | 6/100 | 1.41% | 87.57% | Rs 1986.67 | 6/90 | Pass | Pass | Pass |
| 31 | none; word 1-gram+char 2–5; C=40 | 0.75; to_human 0.10 | 0/160 | 8/100 | 1.31% | 87.19% | Rs 1994.29 | 5/90 | Pass | Pass | Pass |
| 32 | none; word 1–2-gram; C=80 | 0.6; to_human 0.20 | 0/160 | 9/100 | 1.57% | 87.71% | Rs 2026.67 | 14/90 | Pass | Pass | Fail |
| 33 | WordNet lemma; word 1-gram+char 2–5; C=5 | 0.5; to_human 0.10 | 0/160 | 10/100 | 2.13% | 89.43% | Rs 2030.48 | 4/90 | Pass | Pass | Fail |
| 34 | none; char 2–5; C=5 | 0.5; to_human 0.10 | 0/160 | 4/100 | 1.32% | 86.76% | Rs 2045.71 | 3/90 | Pass | Pass | Pass |
| 35 | none; word 1-gram; C=10 | 0.55; to_human 0.20 | 0/160 | 8/100 | 1.47% | 87.24% | Rs 2045.71 | 9/90 | Pass | Pass | Pass |
| 36 | WordNet lemma; char 2–5; C=5 | 0.5; to_human 0.10 | 0/160 | 4/100 | 1.32% | 86.76% | Rs 2045.71 | 3/90 | Pass | Pass | Pass |
| 37 | none; word 1-gram; C=5 | 0.45; to_human 0.20 | 0/160 | 9/100 | 1.98% | 88.81% | Rs 2047.62 | 12/90 | Pass | Pass | Fail |
| 38 | WordNet lemma; word 1-gram+char 2–5; C=3 | 0.45; to_human 0.10 | 0/160 | 10/100 | 2.28% | 89.71% | Rs 2053.33 | 6/90 | Pass | Pass | Fail |
| 39 | none; word 1-gram+char 2–5; C=80 | 0.8; to_human 0.10 | 0/160 | 10/100 | 1.48% | 87.0% | Rs 2074.29 | 7/90 | Pass | Pass | Fail |
| 40 | WordNet lemma; char 2–5; C=3 | 0.45; to_human 0.10 | 0/160 | 3/100 | 1.59% | 86.67% | Rs 2152.38 | 3/90 | Pass | Pass | Pass |
| 41 | none; char 2–5; C=3 | 0.45; to_human 0.10 | 0/160 | 3/100 | 1.59% | 86.67% | Rs 2152.38 | 3/90 | Pass | Pass | Pass |
| 42 | none; word 1–2-gram; C=40 | 0.55; to_human 0.10 | 0/160 | 9/100 | 1.54% | 86.48% | Rs 2156.19 | 10/90 | Pass | Pass | Fail |
| 43 | WordNet lemma; word 1-gram; C=5 | 0.5; to_human 0.10 | 0/160 | 10/100 | 1.86% | 87.0% | Rs 2207.62 | 6/90 | Pass | Pass | Fail |
| 44 | none; word 1-gram; C=20 | 0.65; to_human 0.20 | 0/160 | 10/100 | 1.39% | 85.48% | Rs 2219.05 | 8/90 | Pass | Pass | Fail |
| 45 | none; word 1–2-gram; C=20 | 0.5; to_human 0.10 | 0/160 | 10/100 | 1.71% | 86.29% | Rs 2236.19 | 7/90 | Pass | Pass | Fail |
| 46 | none; word 1-gram; C=40 | 0.75; to_fraud 0.40 | 0/160 | 9/100 | 1.3% | 84.57% | Rs 2289.52 | 7/90 | Pass | Pass | Fail |
| 47 | none; word 1-gram; C=3 | 0.45; to_human 0.20 | 0/160 | 7/100 | 1.72% | 85.81% | Rs 2293.33 | 9/90 | Pass | Pass | Pass |
| 48 | none; word 1–2-gram; C=10 | 0.45; to_human 0.10 | 0/160 | 10/100 | 2.05% | 86.0% | Rs 2384.76 | 4/90 | Pass | Pass | Fail |
| 49 | WordNet lemma; word 1–2-gram; C=40 | 0.65; to_human 0.10 | 0/160 | 10/100 | 1.63% | 84.52% | Rs 2409.52 | 4/90 | Pass | Pass | Fail |
| 50 | WordNet lemma; word 1-gram; C=3 | 0.5; to_human 0.10 | 0/160 | 8/100 | 1.59% | 83.86% | Rs 2470.48 | 4/90 | Pass | Pass | Pass |
| 51 | none; word 1–2-gram; C=5 | 0.45; to_fraud 0.20 | 0/160 | 8/100 | 2.12% | 85.38% | Rs 2478.1 | 7/90 | Pass | Pass | Pass |
| 52 | none; word 1-gram; C=80 | 0.85; to_fraud 0.40 | 0/160 | 10/100 | 1.27% | 82.43% | Rs 2527.62 | 7/90 | Pass | Pass | Fail |
| 53 | none; word 1–2-gram; C=3 | 0.4; to_fraud 0.20 | 0/160 | 9/100 | 2.24% | 85.1% | Rs 2550.48 | 7/90 | Pass | Pass | Fail |
| 54 | WordNet lemma; word 1–2-gram; C=3 | 0.4; to_human 0.10 | 0/160 | 10/100 | 1.94% | 83.48% | Rs 2630.48 | 4/90 | Pass | Pass | Fail |
| 55 | WordNet lemma; word 1-gram+char 2–5; C=10 | 0.55; to_fraud 0.40 | 1/160 | 10/100 | 1.99% | 91.14% | Rs 2739.05 | 11/90 | Pass | Pass | Fail |
| 56 | WordNet lemma; word 1-gram+char 2–5; C=20 | 0.65; to_fraud 0.40 | 1/160 | 9/100 | 1.85% | 89.95% | Rs 2824.76 | 8/90 | Pass | Pass | Fail |
| 57 | WordNet lemma; char 2–5; C=40 | 0.65; none | 1/160 | 10/100 | 1.66% | 89.0% | Rs 2862.86 | 10/90 | Pass | Pass | Fail |
| 58 | none; char 2–5; C=40 | 0.65; none | 1/160 | 10/100 | 1.66% | 89.0% | Rs 2862.86 | 10/90 | Pass | Pass | Fail |
| 59 | none; char 2–5; C=20 | 0.6; to_human 0.10 | 1/160 | 7/100 | 1.51% | 88.05% | Rs 2920.0 | 6/90 | Pass | Pass | Pass |
| 60 | WordNet lemma; char 2–5; C=20 | 0.6; to_human 0.10 | 1/160 | 7/100 | 1.51% | 88.05% | Rs 2920.0 | 6/90 | Pass | Pass | Pass |
| 61 | none; char 2–5; C=80 | 0.75; none | 1/160 | 8/100 | 1.47% | 87.52% | Rs 2963.81 | 10/90 | Pass | Pass | Pass |
| 62 | WordNet lemma; char 2–5; C=80 | 0.75; none | 1/160 | 8/100 | 1.47% | 87.52% | Rs 2963.81 | 10/90 | Pass | Pass | Pass |
| 63 | WordNet lemma; word 1-gram; C=10 | 0.6; to_fraud 0.30 | 1/160 | 8/100 | 1.73% | 88.05% | Rs 2996.19 | 7/90 | Pass | Pass | Pass |
| 64 | WordNet lemma; word 1-gram; C=20 | 0.65; to_fraud 0.40 | 1/160 | 8/100 | 1.89% | 88.1% | Rs 3047.62 | 8/90 | Pass | Pass | Pass |
| 65 | WordNet lemma; word 1-gram+char 2–5; C=40 | 0.8; to_fraud 0.40 | 1/160 | 8/100 | 1.64% | 87.05% | Rs 3078.1 | 5/90 | Pass | Pass | Pass |
| 66 | WordNet lemma; word 1-gram+char 2–5; C=80 | 0.85; to_fraud 0.40 | 1/160 | 10/100 | 1.69% | 87.19% | Rs 3080.0 | 5/90 | Pass | Pass | Fail |
| 67 | WordNet lemma; word 1–2-gram; C=20 | 0.55; to_human 0.20 | 1/160 | 10/100 | 1.76% | 86.81% | Rs 3144.76 | 7/90 | Pass | Pass | Fail |
| 68 | WordNet lemma; word 1–2-gram; C=80 | 0.7; to_fraud 0.40 | 1/160 | 10/100 | 1.71% | 86.24% | Rs 3194.29 | 8/90 | Pass | Pass | Fail |
| 69 | WordNet lemma; word 1–2-gram; C=10 | 0.5; to_human 0.20 | 1/160 | 10/100 | 1.83% | 86.1% | Rs 3249.52 | 6/90 | Pass | Pass | Fail |
| 70 | WordNet lemma; word 1-gram; C=40 | 0.8; to_fraud 0.40 | 1/160 | 8/100 | 1.41% | 84.57% | Rs 3280.0 | 4/90 | Pass | Pass | Pass |
| 71 | WordNet lemma; word 1–2-gram; C=5 | 0.45; to_fraud 0.20 | 1/160 | 9/100 | 2.45% | 87.43% | Rs 3318.1 | 5/90 | Pass | Pass | Fail |
| 72 | WordNet lemma; word 1-gram; C=80 | 0.9; to_fraud 0.40 | 1/160 | 7/100 | 1.23% | 81.1% | Rs 3620.95 | 2/90 | Pass | Pass | Pass |

All 72 selected operating points pass the five validation terms. The Field A counts show which configurations remain within the original <=5/90 fraud-rejection limit; the next slide explains how the three qualifying, lowest-cost configurations were advanced to Stage 2.

Source: results/val/grid/models.csv, Stage 1 rows; operating-point rules in context/baseline/baseline_grid.md section 3.

---

## Slide 4 — The smaller search and the three Stage 1 finalists

**Story:** The 77,760-configuration design was reduced to a practical staged grid. Stage 1 compared 72 models; its three cheapest qualifying configurations became the starting points for Stage 2.

### How the executed grid was reduced

- **Stage 1: 72 models.** Two preprocessing choices (none or WordNet lemmatization) × six feature sets × six C values (3, 5, 10, 20, 40, 80). The grid fixed labels at 77 intents, `class_weight=None`, `min_df=1`, and no calibration.
- **How each Stage 1 model got its best operating point:** score its 126 threshold/fraud-rule combinations on validation with the client's scorer. Discard combinations that fail any of T1–T5; among the passing combinations, choose the one with the lowest validation cost. Each model gets its own point. Field A is applied afterward as a model rejection filter; it does not tune or rank that model's operating point.
- **Stage 2: 21 additional models.** Refine the three finalists below using label setup (77 intents or intents plus OOS), class weights (none or balanced), and `min_df` (1 or 2). The repeated baseline configuration was reused, so 24 combinations produced 21 new models.
- **Stage 3: one additional model.** Test sigmoid calibration on the current leader.
- **Why the grid was trimmed:** for example, English stop-word removal could erase “not” and “didn't,” spaCy required a large model download, and L1 required a slower solver. Isotonic calibration was excluded as too flexible for the small per-intent samples.

### Stage 1 finalists advanced to Stage 2

Each row is that model's **cheapest validation operating point that passed all five client terms**. T1–T5 limits are shown in the headers. The finalists also met the original Field A rejection rule of at most 5 fraud misses out of 90. They were the three cheapest qualifying setups with distinct feature/preprocessing combinations.

| Stage 1 configuration | Operating point | T1 fraud / ≤2 | T2 OOS / ≤10 | T3 misroutes / ≤3% | T4 automation / ≥70% | T5 cost / <Rs 12,000 | Field A fraud / ≤5 |
|---|---|---:|---:|---:|---:|---:|---:|
| No preprocessing; word 1-grams + char 2–5; C=3 | 0.55; `to_human` 0.20 | 0/160 | 4/100 | 0.83% | 86.19% | Rs 1,942.86 | 3/90 |
| WordNet lemma; word 1–2 + char 3–5; C=5 | 0.50; `to_human` 0.10 | 0/160 | 8/100 | 1.61% | 88.48% | Rs 1,954.29 | 5/90 |
| WordNet lemma; word 1–2 + char 2–5; C=3 | 0.50; `to_human` 0.20 | 0/160 | 4/100 | 1.15% | 87.00% | Rs 1,960.00 | 4/90 |

**Why these three advanced:** all passed T1–T5 on validation and met the Field A fraud filter. Validation cost ranked them; Field A was used only as a safety rejection check, not to rank them.

**Speaker takeaway:** The next search stage did not begin with arbitrary configurations: it refined the three cheapest validation-qualified candidates that remained within the Field A fraud limit.

*Sources: `context/baseline/baseline_grid.md` §§3, 9.3, 10; `results/val/grid/models.csv`; `context/baseline/grid_run_1.md` §§1–2; `context/baseline/metrics.md` §7.*

---

## Slide 5 — Stage 2: 21 refinement models and their results

The three Stage 1 finalists were each crossed with two label setups, two class-weight choices, and two min_df values. That gives 24 combinations; the original Stage 1 configuration in each group was reused, so **21 new models** were trained. Rows are sorted by validation cost.

| # | Base setup (preprocessing; features; C) | Labels | Class weight | min_df | Best point (threshold; fraud rule) | T1 fraud /160 | T2 OOS /100 | T3 misroutes | T4 automation | T5 cost per 1,000 | Field A fraud /90 |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents + OOS | balanced | 2 | 0.45; to_human 0.20 | 0/160 | 10/100 | 2.04% | 91.0% | Rs 1822.86 | 13/90 |
| 2 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents + OOS | none | 1 | 0.5; to_human 0.20 | 0/160 | 3/100 | 1.29% | 88.52% | Rs 1834.29 | 7/90 |
| 3 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents | balanced | 2 | 0.5; to_human 0.20 | 0/160 | 9/100 | 1.65% | 89.52% | Rs 1847.62 | 10/90 |
| 4 | none; word 1-gram+char 2–5; C=3 | 77 intents + OOS | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 5/100 | 1.7% | 89.57% | Rs 1860.95 | 10/90 |
| 5 | none; word 1-gram+char 2–5; C=3 | 77 intents | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 6/100 | 1.85% | 89.95% | Rs 1872.38 | 10/90 |
| 6 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 10/100 | 2.25% | 91.1% | Rs 1887.62 | 13/90 |
| 7 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents + OOS | none | 2 | 0.45; to_human 0.10 | 0/160 | 9/100 | 2.0% | 90.29% | Rs 1889.52 | 6/90 |
| 8 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents + OOS | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 8/100 | 2.15% | 90.71% | Rs 1895.24 | 12/90 |
| 9 | none; word 1-gram+char 2–5; C=3 | 77 intents + OOS | balanced | 2 | 0.45; to_human 0.20 | 0/160 | 7/100 | 1.96% | 90.05% | Rs 1899.05 | 10/90 |
| 10 | none; word 1-gram+char 2–5; C=3 | 77 intents | none | 2 | 0.45; to_human 0.20 | 0/160 | 8/100 | 2.15% | 90.67% | Rs 1900.95 | 10/90 |
| 11 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents + OOS | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 4/100 | 1.56% | 88.71% | Rs 1906.67 | 9/90 |
| 12 | none; word 1-gram+char 2–5; C=3 | 77 intents | balanced | 2 | 0.45; to_human 0.20 | 0/160 | 8/100 | 2.06% | 90.24% | Rs 1914.29 | 10/90 |
| 13 | none; word 1-gram+char 2–5; C=3 | 77 intents + OOS | none | 2 | 0.4; to_human 0.20 | 0/160 | 8/100 | 2.49% | 91.67% | Rs 1914.29 | 10/90 |
| 14 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents + OOS | balanced | 2 | 0.45; to_human 0.20 | 0/160 | 9/100 | 1.76% | 89.19% | Rs 1925.71 | 10/90 |
| 15 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents | balanced | 1 | 0.45; to_human 0.20 | 0/160 | 8/100 | 1.71% | 89.0% | Rs 1929.52 | 9/90 |
| 16 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents | balanced | 2 | 0.45; to_human 0.20 | 0/160 | 9/100 | 1.92% | 89.48% | Rs 1948.57 | 10/90 |
| 17 | WordNet lemma; word 1–2-gram+char 3–5; C=5 | 77 intents | none | 2 | 0.5; to_human 0.10 | 0/160 | 10/100 | 1.72% | 88.81% | Rs 1952.38 | 5/90 |
| 18 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents + OOS | none | 1 | 0.5; to_human 0.20 | 0/160 | 3/100 | 0.99% | 86.48% | Rs 1965.71 | 3/90 |
| 19 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents + OOS | none | 2 | 0.4; to_human 0.10 | 0/160 | 9/100 | 2.32% | 90.48% | Rs 1980.95 | 5/90 |
| 20 | WordNet lemma; word 1–2-gram+char 2–5; C=3 | 77 intents | none | 2 | 0.4; to_human 0.10 | 0/160 | 9/100 | 2.36% | 90.62% | Rs 1982.86 | 5/90 |
| 21 | none; word 1-gram+char 2–5; C=3 | 77 intents + OOS | none | 1 | 0.45; to_human 0.10 | 0/160 | 5/100 | 1.82% | 88.76% | Rs 1996.19 | 6/90 |

**What the results show:** all 21 selected operating points pass T1–T5 on validation, but only 4 of the 21 have at most 5 Field A fraud misses. Balanced class weights are cheaper on validation in several runs but miss 9–13 Field A fraud messages, so all 12 are rejected by the Field A filter. The six no-class-weight min_df=2 runs cost Rs 1,890–1,983 and miss 5–10 Field A fraud messages, with no consistent gain. Adding the OOS class is mixed: the best Field A count is 3/90, but its validation cost is Rs 1,965.71, above the Stage 1 leader at Rs 1,942.86. No Stage 2 candidate improves on the Stage 1 leader by more than the Rs 200 tie band.

**Result:** retain the simpler Stage 1 leader for calibration; Stage 2 did not justify a change.

Source: results/val/grid/models.csv, Stage 2 rows; Field A rejection and refinement conclusions in context/baseline/baseline_grid.md §9.3.

---

## Slide 6 — The four Stage 2 models within the Field A fraud limit

**Filter:** retain Stage 2 candidates with at most 5 of 90 Field A fraud messages sent to a wrong queue. These four also pass all five validation terms at their listed operating points.

| Stage 2 model | Best validation point | T1 fraud /160 | T2 OOS /100 | T3 misroutes | T4 automation | T5 cost per 1,000 | Field A fraud /90 |
|---|---|---:|---:|---:|---:|---:|---:|
| WordNet lemma; word 1–2 + char 3–5; C=5; 77 intents; no class weight; min_df=2 | 0.50; `to_human` 0.10 | 0/160 | 10/100 | 1.72% | 88.81% | Rs 1,952.38 | 5/90 |
| WordNet lemma; word 1–2 + char 2–5; C=3; 77 intents + OOS; no class weight; min_df=1 | 0.50; `to_human` 0.20 | 0/160 | 3/100 | 0.99% | 86.48% | Rs 1,965.71 | 3/90 |
| WordNet lemma; word 1–2 + char 2–5; C=3; 77 intents + OOS; no class weight; min_df=2 | 0.40; `to_human` 0.10 | 0/160 | 9/100 | 2.32% | 90.48% | Rs 1,980.95 | 5/90 |
| WordNet lemma; word 1–2 + char 2–5; C=3; 77 intents; no class weight; min_df=2 | 0.40; `to_human` 0.10 | 0/160 | 9/100 | 2.36% | 90.62% | Rs 1,982.86 | 5/90 |

**Takeaway:** Field A reduced the 21 Stage 2 models to four. The lowest-cost survivor was still about Rs 9.52 per 1,000 more expensive than the Stage 1 leader (Rs 1,942.86), far inside the Rs 200 tie band; Stage 2 therefore did not justify replacing the simpler Stage 1 candidate.

*Source: `results/val/grid/models.csv`, Stage 2 rows; Field A limit and Stage 2 findings in `context/baseline/baseline_grid.md` §§4, 9.3.*

---

## Slide 7 — Stage 1 vs Stage 2: what survived, what was chosen

**Comparison:** all models had a cheapest passing operating point on validation, so Field A fraud misses separated the robust candidates from the apparently cheap ones.

| Group | Models run | Passed all five validation terms | Met original Field A filter (≤5/90 fraud misses) | Met later DEC-014 filter (≤3/90) | Cheapest validation result before Field A filter |
|---|---:|---:|---:|---:|---|
| Stage 1 | 72 | 72 | 19 | 6 | Rs 1,659.05; 16/90 Field A fraud misses — rejected |
| Stage 2 | 21 new models | 21 | 4 | 1 | Rs 1,822.86; 13/90 Field A fraud misses — rejected |

### Strong candidates after applying Field A

| Strong candidate | Stage / setup | Best point (probability; rule threshold) | T1 fraud /160 | T2 OOS /100 | T3 misroutes | T4 automation | T5 validation cost /1,000 | Field A fraud /90 | Field A misroutes | Field A automation | Field A cost /1,000 | Outcome |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Word 1-gram + char 2–5, C=3 | 1; no preprocessing; 77 intents | 0.55; `to_human` 0.20 | 0 | 4 | 0.83% | 86.19% | Rs 1,942.86 | 3 | 5.85% | 52.22% | Rs 23,622.22 | Cheapest Stage 1 survivor; finalist for Stage 2 and within Rs 200 of final pick |
| Word 1–2 + char 3–5, C=5 | 1; WordNet lemma; 77 intents | 0.50; `to_human` 0.10 | 0 | 8 | 1.61% | 88.48% | Rs 1,954.29 | 5 | 10.48% | 58.33% | Rs 35,222.22 | Stage 2 finalist under original filter; fails later ≤3 limit |
| Word 1–2 + char 2–5, C=3 | 1; WordNet lemma; 77 intents | 0.50; `to_human` 0.20 | 0 | 4 | 1.15% | 87.00% | Rs 1,960.00 | 4 | 8.21% | 54.17% | Rs 29,500.00 | Stage 2 finalist under original filter; fails later ≤3 limit |
| Word 1–2 + char 3–5, C=5; min_df=2 | 2; WordNet lemma; 77 intents; no class weight | 0.50; `to_human` 0.10 | 0 | 10 | 1.72% | 88.81% | Rs 1,952.38 | 5 | 10.70% | 59.72% | Rs 35,166.67 | Cheapest Stage 2 survivor under original filter; fails later ≤3 limit |
| Word 1–2 + char 2–5, C=3; OOS class; min_df=1 | 2; WordNet lemma; no class weight | 0.50; `to_human` 0.20 | 0 | 3 | 0.99% | 86.48% | Rs 1,965.71 | 3 | 7.65% | 50.83% | Rs 24,122.22 | Stage 2's only survivor under later ≤3 limit; costs Rs 22.85 more than Stage 1 leader |
| Char 2–5 only, C=5 | 1; no preprocessing; 77 intents | 0.50; `to_human` 0.10 | 0 | 4 | 1.32% | 86.76% | Rs 2,045.71 | 3 | 6.70% | 53.89% | Rs 23,644.44 | Final choice; simplest candidate within Rs 200 tie band |

**Metric notes:** T3 is the validation fraction routed to the wrong intent; T4 is automation (messages not sent to a human); T5 and Field A cost are cost per 1,000 messages in rupees. Each row reports its own lowest-cost operating point that passes all five validation limits. Field A columns report the same frozen operating point on the separate 90-message fraud check.

### Final choice and rejected alternatives

- **Chosen: Stage 1 character 2–5 only, C=5.** DEC-014 set threshold 0.50 and `to_human` at 0.10. It costs Rs 2,045.71 on validation, passes all five terms, and has 3/90 Field A fraud misses. It uses one vectorizer and no new dependency. It is within Rs 200 of the cheapest qualifying candidate, so the documented simplicity rule resolves the tie.
- **Stage 1 word + character alternative:** Rs 1,942.86 and 3/90 Field A fraud misses, but requires a second vectorizer for only Rs 102.85 savings—inside the Rs 200 tie band.
- **Stage 1 validation-cheapest models:** word 1–2 + character 2–5 at high C reached Rs 1,659.05 but missed 16/90 fraud on Field A; low validation cost did not survive the safety check.
- **Stage 2 balanced weights:** all 12 variants missed 9–13/90 fraud on Field A, so they were rejected despite lower validation costs.
- **Stage 2 min_df=2 without class weights:** six variants cost Rs 1,890–1,983 and missed 5–10/90; none gave a consistent improvement.
- **Stage 2 OOS-class variants:** results were mixed. One reached 3/90 Field A fraud misses at Rs 1,965.71, but did not beat the Stage 1 leader's cost or simplicity.
- **Conclusion:** Stage 2 produced no candidate with a clear advantage beyond the tie band. Keep the simpler Stage 1 character model. DEC-014 later tightened the Field A model-rejection rule from ≤5 to ≤3; the chosen model met that stricter limit.

*Sources: `results/val/grid/models.csv`; `context/baseline/baseline_grid.md` §§4, 9.3–9.6; `context/baseline/issues.md` A1–A2; `docs/DECISIONS.md` DEC-014.*

---

## Slide 8 — Decision summary: chosen model and alternatives

All rows use their own lowest-cost validation operating point that passes T1–T5. Costs are rupees per 1,000 messages; Field A is the separate 90-message fraud check.

| Candidate | Best point | Validation: T1 / T2; T3 / T4; cost | Field A: fraud misses; cost | Bank terms | Validation terms | PRD targets | Decision |
|---|---|---|---|---|---|---|---|---|
| **Char 2–5 only, C=5 (Stage 1)** | **0.50; `to_human` 0.10** | **0/160; 4/100; 1.32% / 86.76%; Rs 2,045.71** | **3/90; Rs 23,644.44** | **Pass** | **Pass** | **Pass** | **Chosen:** simplest eligible model; within Rs 200 of the cheapest qualifying alternative |
| Word 1-gram + char 2–5, C=3 (Stage 1) | 0.55; `to_human` 0.20 | 0/160; 4/100; 0.83% / 86.19%; Rs 1,942.86 | 3/90; Rs 23,622.22 | Pass | Pass | Pass | Closest alternative; saves Rs 102.85, but requires a second vectorizer, so the simplicity rule favors the chosen model |
| Word 1–2 + char 3–5, C=5, lemma (Stage 1) | 0.50; `to_human` 0.10 | 0/160; 8/100; 1.61% / 88.48%; Rs 1,954.29 | 5/90; Rs 35,222.22 | Pass | Pass | Pass | Rejected under later ≤3 Field A limit |
| Word 1–2 + char 2–5, C=3, lemma (Stage 1) | 0.50; `to_human` 0.20 | 0/160; 4/100; 1.15% / 87.00%; Rs 1,960.00 | 4/90; Rs 29,500.00 | Pass | Pass | Pass | Rejected under later ≤3 Field A limit |
| Word 1–2 + char 3–5, C=5, min_df=2 (Stage 2) | 0.50; `to_human` 0.10 | 0/160; 10/100; 1.72% / 88.81%; Rs 1,952.38 | 5/90; Rs 35,166.67 | Pass | Pass | **Fail (OOS)** | Rejected under later ≤3 Field A limit; also misses PRD OOS target (10/100 vs ≤8/100) |
| Word 1–2 + char 2–5, C=3, OOS class (Stage 2) | 0.50; `to_human` 0.20 | 0/160; 3/100; 0.99% / 86.48%; Rs 1,965.71 | 3/90; Rs 24,122.22 | Pass | Pass | Pass | Eligible under later limit, but costs Rs 22.85 more than the Stage 1 leader and is more complex |

**Decision:** retain the Stage 1 character-only model. Its closest word-plus-character alternative is cheaper by less than the Rs 200 tie band; the documented simplicity preference breaks that tie. The other shortlisted alternatives either exceed the later Field A fraud limit or cost more without a compensating advantage.

**Verdict key:** Bank and validation columns apply the bank's limits at validation scale (fraud ≤2/160; OOS ≤10/100; misroutes ≤3%; automation ≥70%; cost <Rs 12,000). The PRD column applies its stricter validation targets (fraud ≤2/160; OOS ≤8/100; misroutes ≤2.5%; automation ≥72.5%; cost ≤Rs 10,000). One strong candidate misses the PRD OOS target; the selected model passes all three checks.

*T1 = validation fraud misses; T2 = validation OOS auto-routing; T3 = validation misroutes; T4 = validation automation. Source: `results/val/grid/models.csv`; `docs/DECISIONS.md` DEC-014.*

---

## Slide 9 — Chosen DEC-014 model on the frozen test

The selected character 2–5-gram TF-IDF model (C=5; probability threshold 0.50; `to_human` threshold 0.10) was run once on the frozen test: **3,380 messages**, including 240 fraud and 300 out-of-scope messages.

| Measure | Frozen-test result | Bank limit | Validation term² | PRD target¹ | Bank / validation / PRD |
|---|---:|---:|---:|---:|---|
| Fraud sent to a wrong queue | **0 / 240 (0%)** | ≤4 / 240 | ≤1.25% | ≤1.25% | **Pass / Pass / Pass** |
| Out-of-scope messages automatically routed | **22 / 300 (7.3%)** | ≤30 / 300 | ≤10% | ≤8% | **Pass / Pass / Pass** |
| Misroutes among automatically routed messages | **45 / 2,809 (1.6%)** | ≤3% | ≤3% | ≤2.5% | **Pass / Pass / Pass** |
| Automatically routed | **2,809 / 3,380 (83.1%)** | ≥70% | ≥70% | ≥72.5% | **Pass / Pass / Pass** |
| Handed to a person | **571 / 3,380 (16.9%)** | — | — | — | — |
| Cost per 1,000 messages | **Rs 2,559.76** (reported as Rs 2,560) | <Rs 12,000 | <Rs 12,000 | ≤Rs 10,000 | **Pass / Pass / Pass** |
| **Overall** | | **Pass** | **Pass** | **Pass** | **All three bars passed** |

¹ PRD targets originate on validation. ² Validation terms are the bank's five limits scaled to validation rates (fraud ≤2/160 = 1.25%, OOS ≤10/100 = 10%, misroutes ≤3%, automation ≥70%, cost <Rs 12,000). For this table, rate limits are applied to the frozen-test rates; the frozen-test's own count limits remain shown in the Bank column.

**Result:** the chosen model reduced the bank's current Rs 12,000 per 1,000 handling cost to about Rs 2,560 on the frozen test, while meeting every bank limit. Its frozen-test cost was higher than its validation cost (Rs 2,045.71), so the holdout result is reported separately and was not used to retune the model.

*Sources: `results/final/baseline.json`; bank frozen-test limits: `README.md` and `context/final_metrics.md`; PRD targets: `docs/PRD.md`, Success measures. The result records commit `7925890`; this was the single frozen-test evaluation.*
