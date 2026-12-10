# Team review: where Build 3 stands (Thu 10 Dec 2026)

Reviewer: Kunal Pidiha (Product and Field Owner). Reviewed: branch `dev` at `c728c37`, all 16 pull requests, `Build_3_Milestone_Tracker.xlsx`.

**Update, 10 Dec evening:** §7 answers Rohit's question about where `context/baseline/issues.md` has been addressed. It checks every issue against `dev` at `c4852a4` and the open neural PR #19.

How it was checked: every number marked **verified** was rerun from a clean copy of `dev` (Python 3, scikit-learn 1.x, CPU) and compared with the committed file. Numbers not marked come from the committed files as they are.

---

## 1. Summary

- **The baseline is strong and reproducible.** The keyword router, TF-IDF plus logistic regression, the threshold sweep, the chart and a 94-model grid all rerun and give the committed results. 198 tests pass.
- **The baseline decision is still open.** The code ships the original setting (Rs 2,448 per 1,000). The docs recommend a cheaper one (Rs 2,046 or Rs 1,943). DEC-007 is still a draft.
- **The system fails on other people's wording.** On validation the baseline passes all five client terms. On field sample A it fails four of five: 46% auto-routed, 9.0% misroutes, 5 of 90 fraud missed, Rs 35,911 per 1,000.
- **There is no neural model.** No `src/neural.py`, no checkpoint and no loss log exist, so the three-system comparison cannot be built yet.
- **Nothing has been reviewed.** None of the 16 pull requests has a review, and 12 of the 15 merged ones were merged by the person who opened them. `main` still holds only the starter and a revert, so none of the gates count yet.
- **Field sample B has 0 messages** and **`src/predict.py` does not exist.** Both are mine.

Stage 4 (Freeze) closes **tonight at 23:59 IST**. The presentation is on 11 or 12 Dec.

---

## 2. Milestone status against the tracker

Key: **Done**, **Partial**, **Not started**. Evidence is the file or pull request that shows it.

### Stage 1: Frame (due Mon 7 Dec)

| Milestone | Owner | Status | Evidence or gap |
|---|---|---|---|
| Private repo, teammates, Codespaces | All | Done | Starter commit `8b338e8` |
| Build official data, run PM workflow | All | Done | `docs/DATA_AUDIT.md` §1 (hashes match); issue #1 "PM review" |
| Roles, Task and Risk | All | Partial | PRD T and R done; only my block in `docs/CONTRIBUTIONS.md` |
| Data audit with 50-message label review | Data + Neural | Partial | Second reviewer's answers missing (`results/audit/label_review_50_summary.json`: `per_message_results_supplied: false`, reviewer unnamed) |
| Fixed split with 100 out-of-scope val rows | Data | Done | `data/splits/val.csv`, 2,100 rows (2,000 Banking77 + 100 out-of-scope) |
| Official leak check passes | Data | Done | `results/leak_check_output.txt` (saved as UTF-16; re-save as UTF-8) |
| Keyword router with HUMAN fallback | Baseline | Done, **verified** | `src/keyword_router.py` |
| Router scored, misroute rate recorded | Baseline | Done, **verified** | `results/val/keyword.json`: 353 of 1,572 auto-routed misrouted (22.5%) |
| One-page PRD and cost sheet | Product | Partial | `docs/PRD.md` exists but has stale lines (section 5) |
| Field B collection started | Product + all | Not started | `data/field_b.csv` is a header only |
| One reviewed PR per person, merged to main | All | **Not done** | 0 reviews on any PR; `main` is 23 commits behind `dev` |

### Stage 2: Baseline (due Tue 8 Dec)

| Milestone | Owner | Status | Evidence or gap |
|---|---|---|---|
| Lock split IDs, start error sheet | Data | Partial | Split locked; `docs/ERROR_SHEET.csv` is a header only |
| TF-IDF + logistic regression scored | Baseline | Done, **verified** | `results/val/baseline.json`, `models/baseline.pkl` |
| Threshold and fraud-rule sweep, 3+ alternatives | Baseline + Product | Partial | Sweep, chart and grid done; DEC-007 is still a draft and is superseded by the grid |
| Neural tokenizer, vocabulary, batching | Neural | Not started | Only a plan, written by Rohit (`context/baseline/neural_plan.md`) |
| Field B: 40 messages, `label_1` | Product | Not started | |

### Stage 3: Neural (due Wed 9 Dec)

| Milestone | Owner | Status | Evidence or gap |
|---|---|---|---|
| PyTorch model, loss log, stopping rule | Neural | Not started | No `src/neural.py`. Branch `feat/neural-model` has only the label review. |
| Neural threshold, three-system table | Baseline + Neural | Not started | Blocked by the neural model |
| Field A scored for baseline and neural | Data | Partial | Baseline done (`results/field/a_baseline.json`); no neural model |
| Field B second label pass and agreement | Product | Not started | |
| Class drill and own video segment | All | Unknown | Nothing in the repo |
| 8–10 minute main video | Data | Not started | No `video/main.mp4` |

### Stage 4: Freeze (due **tonight**, Thu 10 Dec)

| Milestone | Owner | Status |
|---|---|---|
| 30 validation misroutes tagged by two reviewers | Baseline + Neural | Not started |
| One change from the errors, before and after | Baseline + Neural | Not started; the "freeze my account" gap (§3.4) is the obvious candidate |
| `predict.py` CLI tested on a message, empty input and nonsense | Product | Not started |
| Frozen test scored once per system | Data | Not started |
| Five-term verdict table and limitations in the README | Product | Not started |
| `CONTRIBUTIONS.md` blocks and a clean checkout | All | 1 of 4 blocks |
| `v1-freeze` tag | Data | Not started |

---

## 3. Baseline and Operating-Point Owner: Rohit (`rohitpandeyecon-del`)

Reviewed separately, as the team asked.

### 3.1 What he delivered

| Area | Files | Commits and PRs |
|---|---|---|
| Keyword router | `src/keyword_router.py` | `2525b4a`, `0761118` (#9, #11) |
| TF-IDF + logistic regression | `src/baseline.py`, `src/settings.py`, `models/baseline.pkl` | `2525b4a`, `9e72ef1` (#9, #14) |
| Operating-point sweep and chart | `src/sweep.py`, `src/chart.py`, `results/val/baseline_sweep.csv`, `tradeoff.png` | `2525b4a` (#9) |
| 94-model staged grid | `src/grid.py`, `results/val/grid/*` | `2c8da9c` (#9) |
| Tests | `tests/test_baseline.py` | `9e72ef1` (#14) |
| Context documents (about 4,800 lines) | `context/baseline/*.md` | #12, #13, #15 |
| Reviews of others' work | Merged #4 (Kunal) and #5 (Nitya); opened and merged #2 for Nitya's branch | No written review comments |

He is the only member who has delivered every Stage 1 and Stage 2 item his role owns.

### 3.2 What I verified by rerunning it

| Check | Result |
|---|---|
| `python src/keyword_router.py` | Same predictions. 1,572 of 2,100 auto-routed, 22.5% misrouted, 64 of 160 fraud missed, Rs 70,693 per 1,000. This supports the client's "one in five" claim. |
| `python src/baseline.py` (about 9 s) | Predictions identical byte for byte. Probabilities differ by at most 1.8e-10. Intent accuracy 88.2%. |
| `python src/sweep.py` | `baseline_sweep.csv` identical. The current setting gives 83.1% auto-routed, 1.26% misroutes, 0 of 160 fraud missed, 5 of 100 out-of-scope auto-routed, Rs 2,447.62. |
| `python src/chart.py` | Rewrites `results/val/tradeoff.png` with one command (demo step D5 works). |
| `pytest tests` | 198 passed in 45 s |
| `--preset grid_pick` | Validation Rs 2,045.71, 24 of 1,822 misrouted, 4 of 100 out-of-scope. Field A Rs 23,644, 3 of 90 fraud missed. Matches his docs. |
| `--preset grid_alt` | Validation Rs 1,942.86, 15 of 1,810 misrouted, 4 of 100 out-of-scope. Field A Rs 23,622, 3 of 90 fraud missed. Matches his docs. |

### 3.3 Strengths

1. **The numbers are honest and traceable.** The sweep and grid import the client's `metrics()` unchanged, and every result reproduces.
2. **The code handles bad input.** The router sends missing, blank and numeric input to HUMAN and skips broken regex rules instead of crashing. Every setting is in `settings.py` (requirement R4).
3. **The search is well designed.** The grid runs in stages, resumes after interruption, uses ties within Rs 200 and breaks them by simplicity. Presets let anyone rerun the pick or the alternative in one command.
4. **He criticises his own work.** `context/baseline/issues.md` lists 26 issues across the team with options and a recommendation for each. That includes problems in his own work: the field A contamination, the confidence bug, the duplicate grid runs.
5. **He found the key failure.** Every field A fraud miss is a CLINC150 `freeze_account` message such as "i want my account locked out". Banking77 has no such intent, so no setting fixes it (issue C3). This is the best product insight the team has so far.

### 3.4 Concerns, most important first

1. **The baseline decision is not closed, and the code ships the wrong setup.** `settings.py` still runs the original setup (word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3) at Rs 2,448. His own grid recommends one of two cheaper setups. DEC-007 is still a draft and its own reopening condition has fired (5 of 90 field A fraud missed). `predict.py`, the frozen test and the video all inherit whatever `settings.py` holds, so this must be settled **before** the freeze run tonight.
2. **None of his 7 pull requests was reviewed, and he merged all of them himself (#9 to #15).** This breaks rule 2 of `docs/CONTRIBUTIONS.md`, and marks are individual. All the work sits on `dev` and none of it is on `main`.
3. **Field A is no longer an independent check.** The grid filters models on field A fraud misses (`FIELD_A_MAX_FRAUD_MISSED = 5` in `src/grid.py`). He states this himself. The README and decisions must also say it, and field B becomes the only clean check.
4. **The validation passes do not hold on new wording.** The original baseline on field A auto-routes only 46.1%, misroutes 9.0% (15 of 166), misses 5 of 90 fraud and costs Rs 35,911 per 1,000. That is worse than the bank's Rs 12,000 "read everything" cost. The grid's best setups still cost about Rs 23,600 on field A. On validation, 11,844 operating points were tried against 2,100 messages. Gaps of about Rs 100 between setups are noise, which he notes.
5. **The confidence value is wrong after a fraud override** (his issue C2). A message the fraud rule sends to FRAUD reports its top queue's probability. Scoring ignores this, but `predict.py` shows the value to agents, so I need it fixed or worked around.
6. **The documentation is too big, and parts are stale.** He wrote about 4,800 lines in `context/baseline/`, including a 777-line pipeline overview. Some of it cites `private/` files that are not in the repo. `issues.md` E1 and E2 are done but still listed as open. Commit messages such as "rectified baseline to add these params" and "context folder updated" do not say what changed. Graders read commits, so a one-page summary plus clear commit messages would serve him better.
7. **The grid has duplicate runs.** Lemma with character-only features equals the no-lemma run (his issue C5). This doesn't change the answer, but it should be noted wherever the grid is cited.
8. **The out-of-scope limit is loose.** A setup passes with up to 10 of 100 out-of-scope auto-routed. On 100 messages that is consistent with more than 30 of 300 on the frozen test. Both candidate setups are at 4, which is fine.

### 3.5 What I need from Rohit, in order (today)

1. **Settle A2: the grid pick or the closest alternative.** My product view is the alternative (`grid_alt`, word 1-grams + character 2–5-grams, C = 3, threshold 0.55, `to_human` 0.2). It costs less on validation (Rs 1,943 against Rs 2,046), misroutes less on validation (0.83% against 1.32%) and on field A (11 of 188 against 13 of 194), and ties on field A fraud (3 of 90). The extra vectorizer is a small cost. I'll accept the pick if he prefers simplicity, but we decide in one call, not over days.
2. Write the replacement for DEC-007: a new entry with at least three alternatives and numbers, the field A limit (issue A1) and the field A contamination note. I review it in the same PR.
3. Switch `settings.py`, then rerun `baseline.py`, `sweep.py` and `chart.py`. Commit with a message that says what changed and the new cost.
4. Fix the confidence value (C2), so `predict.py` can read `models/baseline.pkl` (format `{config, vectorizers, model}`).
5. Tag 30 validation misroutes in `docs/ERROR_SHEET.csv` with the Neural owner. Then measure one change: a "freeze/lock/block + account" guard to HUMAN, scored on validation and field B (issue C3).
6. From now on, every PR gets a named reviewer, and he doesn't merge his own.

---

## 4. Other members

### Data and Evaluation Owner: Nitya (`nitya-555`)

**Delivered.** `docs/DATA_AUDIT.md` with source hashes and counts; `src/data.py`; a leakage-safe split (StratifiedGroupKFold, seed 42, 8,003 / 2,100); the official leak check passing (0 train/val overlaps, 0 field A overlaps); 100 out-of-scope messages added to validation; DEC-001. PRs #2, #5, #7.

**Concerns.**

- PR #5 went to `main` and was then reverted (#6). `main` has diverged from `dev` and holds none of the team's work.
- She merged #6 and #7 herself without review. The merge commit `95407ab` has editor keystrokes in its message (`:wq:wq:wq# the commit.`).
- **DEC-008 is missing.** DEC-007 cites it for the out-of-scope addition. DEC-001 still says validation has 2,000 rows (issues B2 and B4).
- The 19 training texts that also appear in the frozen test, one with a conflicting label, are noted but not decided.
- She owns tonight's critical path: the error sheet, the frozen-test runs, the main video and the `v1-freeze` tag. None has started. Her `CONTRIBUTIONS.md` block is empty.

### Neural Model Owner: Mohit (`MohitPasupuleti`)

**Delivered.** One commit (`cfce263`, PR #16): the 50-message training label review in `results/audit/` and `docs/DATA_AUDIT.md`. 31 of 50 labels agreed at first and 41 after revision.

**Concerns.**

- **No neural work exists.** The branch is named `feat/neural-model` but holds no model code. Stage 2 (tokenizer, batching) and Stage 3 (training, loss log, stopping rule, threshold) are both missing. This is the team's largest gap: the README verdict table needs three systems.
- The label review's second pass is recorded as "confirmed by user", but the per-message answers and the reviewer's name are not in the repo. That doesn't count as evidence.
- He merged his own PR #16 without review. His `CONTRIBUTIONS.md` block is empty.

**Needed today.** Commit to a small `nn.EmbeddingBag` model (Rohit's `neural_plan.md` already designs it) with the stopping rule written **before** training. Pick its threshold on validation with the same sweep. If that can't land by about 18:00, tell the team now, so we can decide whether to freeze with two systems and state the gap.

### Product and Field Owner: Kunal Pidiha (`KunalwritesCode`), my own work

**Delivered.** `docs/PRD.md` (TRIAGE sections, cost logic, guardrails, user flow); the DEC-007 draft with five alternatives; `docs/FIELD_B_BRIEF.md`; my `CONTRIBUTIONS.md` block. PR #4, merged by Rohit with no written review.

**Behind.**

- `src/predict.py` (due today).
- Field B: 0 of 40 messages collected and no labels.
- README verdict table and limitations.
- PRD stale lines:
  - line 47: says validation has 2,000 rows and no out-of-scope messages;
  - line 68: cites commit `544836c`, which doesn't exist, and `baseline.py run`, a command that doesn't exist;
  - line 74: says "33 of 84" passing points; it is 38 of 98;
  - line 75: the neural row reads as if a decision was taken;
  - line 98: a closed risk is still listed as open.

---

## 5. Team-wide risks

| Risk | Impact | Action | Owner |
|---|---|---|---|
| Nothing on `main`, no reviews | Gates and individual marks rest on reviewed PRs on `main` | Open one PR `dev` → `main` today, reviewed by two people. From now on, no self-merges. | All |
| No neural model | The three-system table is incomplete | Decide by about 18:00 today: ship a small model, or freeze with two and state why | Mohit |
| Baseline setup not chosen | `predict.py`, frozen test and video use the wrong model | Close A2 and DEC-007's replacement first | Rohit + Kunal |
| Fails on new wording (field A) | The ship decision in the client's money is "not yet" | State it in the README; test the freeze guard; get field B scored | Rohit + Kunal |
| Field B empty | No independent check, no agreement figure (R6) | Each member collects 10 messages from outside the team today | All |
| Frozen test not run | No verdict table, no `v1-freeze` | Run once per system after the decisions above | Nitya |

## 6. Order of work for today (10 Dec)

1. 15-minute call: settle A2 (baseline setup) and the neural go or no-go.
2. Rohit: switch settings, rerun, write the DEC-007 replacement; Kunal reviews.
3. Kunal: `src/predict.py` against `models/baseline.pkl`. Test it on a message, on empty input and on nonsense, which must give HUMAN with a confidence.
4. Everyone: 10 field B messages each, personal details removed.
5. Rohit + Mohit: tag 30 misroutes in `docs/ERROR_SHEET.csv`, then do one measured change.
6. Merge `dev` → `main` through a reviewed PR. Nitya then runs the frozen test once per system and tags `v1-freeze`.
7. Every member fills their `CONTRIBUTIONS.md` block. Kunal fills the README verdict table and limitations.

---

## 7. Status of `context/baseline/issues.md` (reply to Rohit, 10 Dec evening)

Rohit asked where `issues.md` has been addressed. Almost none of it has. §1–6 above summarised the list; they did not resolve it. Every issue below was checked against `dev` at `c4852a4` and against the open neural PR #19 (`feat/neural-model` at `3edbaa0`).

**Scorecard:** 2 done, 2 half done, 21 open, 1 not checkable (B10 is in a private file).

**Update, Fri 11 Dec (checked against `dev` at `dcf10e9`):** PR #21 closed B1, B6, B7, B8, B9 and D2 (`src/predict.py` with `tests/test_predict.py`), and filled most of D5 (run commands, field A result, known limitations, team table). That makes **8 done, 2 half done, 15 open**. Still empty in the README: the verdict table and the ship decision, which wait for the frozen-test run. PR #19 now has a review (changes requested) and is not merged. Rohit merged PR #22 (`dev` into his own branch) without a review. Nitya has a commit on her branch (`6a7fc16`, data audit and field A evaluation) with no pull request yet. The tables below are left as they were on 10 Dec.

### 7.1 Done

| # | Issue | Evidence |
|---|---|---|
| E1 | Commit the follow-up fixes | `9e72ef1`, `9645da7` |
| E2 | Push the branch and open pull requests | PRs #9–#17. The named reviewer is still missing: no PR has a review. |

### 7.2 Half done

| # | Issue | What is left |
|---|---|---|
| C1 | Code still runs the original baseline | `baseline.py` trains any grid setup, but `src/settings.py` still holds word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3 |
| D1 | No neural model | PR #19 adds one, but it is not reviewed or merged, so `src/neural.py` is not on `dev` |

### 7.3 Still open

| # | Gap, as checked on `dev` | Owner |
|---|---|---|
| **A1** | Three field A fraud limits (1, 2 or 5 of 90); `src/grid.py:57` still uses 5 | Team |
| **A2** | No choice between the grid pick (Rs 2,046) and the closest alternative (Rs 1,943) | Rohit |
| **A3** | DEC-007 is still a draft at the old setting, and no replacement entry exists | Rohit, Kunal reviews |
| B1 | `docs/PRD.md:47` says validation has 2,000 rows and no out-of-scope messages | Kunal |
| B2 | `docs/DECISIONS.md:58` (DEC-001) says validation has 2,000 rows | Nitya |
| B3 | DEC-007 counts the 100 out-of-scope messages twice | Rohit |
| **B4** | DEC-008 is cited but missing; PR #19 numbers from DEC-009, so the gap stays | Nitya |
| B5 | `docs/DECISIONS.md:62` says `keyword_router.py` cites DEC-006; it does not | Rohit |
| B6–B9 | `docs/PRD.md` lines 68 (commit `544836c` and `baseline.py run` do not exist), 74 ("33 of 84"; it is 38 of 98), 75 (neural row reads as decided), 98 (closed risk still listed as open) | Kunal |
| B11 | `results/README.md:3` still says every number is written by `accept.py` | Rohit |
| C2 | Confidence is wrong after a fraud override (`src/baseline.py:234`) | Rohit |
| C3 | No "freeze my account" guard and no change request to the client | Rohit, Kunal |
| C4 | The variant table in `baseline_choice.md` has no committed script | Rohit |
| C5 | The grid keeps duplicate lemma + character runs and allows 10 of 100 out-of-scope | Rohit |
| D2 | No `src/predict.py` | Kunal |
| D3 | `data/field_b.csv` is a header only | Kunal + all |
| D4 | No `video/main.mp4` | Nitya + all |
| D5 | The README has 19 placeholders left | Kunal |

### 7.4 Why `docs/DECISIONS.md` cannot be updated properly yet

1. **The baseline entry waits on a chain:** A1 (field A limit), then A2 (which setup), then C1 (switch `settings.py` and rerun), then one new entry replacing DEC-007 that also fixes B3. Until then, the only baseline entry is a draft for a setup nobody plans to ship.
2. **The numbering is broken:** DEC-008 is missing (B4), the DEC-006 note is wrong (B5), and PR #19 continues from DEC-009.
3. **The neural entries point at the old baseline:** DEC-009 to DEC-013 in PR #19 compare against Rs 2,447.62. If A2 switches the baseline, those comparisons go stale. Settle A2 before #19 merges, or redo the comparison after.
4. **No entry is reviewed:** every row in the index says "Reviewed by: Pending".

### 7.5 New gaps in PR #19 (neural)

- **The policy was chosen after seeing results.** DEC-013 fixed an adoption rule before training. The first run failed it (10 of 100 out-of-scope auto-routed). A different, non-cheapest policy was then picked from the same run. The entry must say this plainly, or the choice must be re-made on a rule fixed in advance.
- **Correction, 11 Dec:** this line said the neural model trains on 7,003 messages. That was true only of DEC-009, which the final model supersedes. The current model in PR #19 trains on 8,103 (8,003 banking messages plus 100 out-of-scope), so the point no longer applies. Its remaining comparison problem is the out-of-scope loss and policy, both tuned on the same 100 validation messages.
- **Wording.** DEC-013 says "at the user's request", which reads as chat text, not a team decision. Reword it.
- **Merge conflict risk.** PR #19 edits `src/settings.py`, and so will C1.

### 7.6 Order to close them

1. A 15-minute call: settle A1 and A2.
2. Rohit: C1 (switch and rerun), then the DEC-007 replacement (A3 + B3 + B5). Kunal reviews.
3. Nitya: DEC-008 (fixes B2 and B4).
4. Mohit: rebase PR #19 onto the new baseline and fix the §7.5 points. Then two reviewers, then merge.
5. Kunal, in parallel: one PR for B1 and B6–B9, then D2 (`predict.py`).
6. Rohit: C2 before `predict.py` ships. C3 as the Stage 4 "one change". B11, C4 and C5 when time allows.
