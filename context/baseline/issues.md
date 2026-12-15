# Open issues

Everything still to be addressed after the repo review (`private/repo_review_observations.md`, `private/repo_review_comments.md`) and the follow-up fixes of Wed 9 Dec 2026. Each item was checked against the files at that date. The detailed issue analyses and summary table below preserve that review-time snapshot; use the current-status section for today's state. For each issue this page says **what was wrong**, **why it mattered**, the **options** for fixing it, and a **recommendation**.

**Already fixed, not listed below:**

- DEC-007's stale commit (`544836c` → `2525b4a`) and missing result file.
- Both baseline result JSONs re-scored so all four result files record `bd643c3`. The numbers are unchanged.
- A note that field A is not an independent test of the pick, added wherever the pick's field A numbers are reported.

---

## Current open issues, Fri 11 Dec 2026

Checked against local `baseline_owner_rohit` at `f644460`, `origin/dev` at `13b11c8`, and `origin/baseline_owner_rohit` at `f644460`, after PRs #35 and #36 were merged. This list supersedes the summary table below, which stays as the earlier history. Pull request reviews on GitHub could not be checked from this machine. The local `v1-freeze` tag is verified at `7925890`; remote tag publication and the separate release-to-main state remain unverified. Numbers keep their IDs, so closed ones are listed at the end.

Sections A–E below retain the issue-by-issue analysis from the earlier repository review. Treat any status there as a historical snapshot; the current state is summarized in this section.

### Do first

| # | Issue | Owner |
|---|---|---|
| N25 | Confirm release publication after fixing remote access: `baseline_owner_rohit` matches its last-fetched tracking ref, but `release_to_main` has no tracking ref and remote `v1-freeze` status is unverified | Baseline |
| N9 | `main` holds no code or results, so no gate counts. A plain merge would delete 10 files (the revert in PR #6); open the pull request from `release_to_main`, which has that resolved, and have a teammate review it | Team |
| N14 | No `video/main.mp4` | Data, all |

### Decisions and results to deal with

| # | Issue | Owner |
|---|---|---|
| N3 | DEC-014 is open for review: its field B misroute trigger is met | Baseline, Product |
| N4 | DEC-016 selected the merged neural ensemble. It passes all validation terms at Rs 1,881.90 versus Rs 2,045.71 for DEC-014, with 0 fraud misses, 5 OOS auto-routes, 1.65% misroutes and 89.24% automation. Field A is 0/90 fraud misses but fails misroute and automation; Field B is 1/5 and fails four terms. No frozen-test result exists, so the release decision and comparison with DEC-014 remain open | Neural, Baseline |
| N2 | The client's third claim cannot be made (PRD evidence rule 3). The README says so; the presentation must too | Product |
| N1 | Field B fails. Baseline: 1 of 5 fraud missed, 16.7% misroutes, 27.9% auto-routed, Rs 57,023 per 1,000. Keyword router: 2 of 5, 36.8%, 44.2%, Rs 106,233. Neural ensemble: 1 of 5, 12.5%, 37.2%, Rs 55,906.98; it also fails four terms | Team |
| N5 | No system meets the bank's terms on field A. The baseline's fraud misses are "freeze my account" messages (C3) | Team |

### Neural model status

PR #35 merged `src/neural.py`, `models/neural.pt`, and the selected ensemble in DEC-016. Validation and both field samples are scored and summarized in `context/final_metrics.md`. The ensemble has no `v1-freeze` result because it merged after that run.

### Deliverables and process

| # | Issue | Owner |
|---|---|---|
| N12 | `docs/ERROR_SHEET.csv` lists all 24 baseline validation misroutes (there are not 30), untagged. `docs/NEURAL_ERROR_SHEET.csv` lists 30 neural validation misroutes, also awaiting review. No change was made before `v1-freeze`; any change now is post-freeze and needs validation and field scoring with before/after numbers | Baseline, Neural |
| N16 | Decision entries have no named reviewer or pull request number | All |
| N13 | README records that video files/chapter times are absent and that two members' AI sessions are unrecorded; update when evidence is supplied | Product, all |
| N15 | `docs/CONTRIBUTIONS.md` has four blocks, with Nitya's details still unrecorded; `docs/FEEDBACK_LOG.md` has no feedback entries | All |
| N17 | Two sessions are recorded in `ai/` (baseline owner Claude Code and neural owner Codex); the other members' AI use is not recorded | All |
| N18 | Closed: Field B's 13 labeller disagreements were settled by Kunal and Mohit, who reviewed Nitya's labels; the settled label (`queue`) matches `label_1` on all 13 | Product |

### Code and environment

| # | Issue | Owner |
|---|---|---|
| N23 | C3 ("freeze my account") is open. C5: the stricter out-of-scope rule is still a decision | Baseline |
| N24 | Remote access remains partially unverified: local tracking refs for the current branch exist, but `git ls-remote origin` last failed with "Repository not found"; confirm account access before publishing the release branch or tag | Baseline |

### Known limitations: report, do not fix

| # | Limitation |
|---|---|
| N19 | Field B is small (5 fraud, 12 auto-routed by the baseline), so its rates are weak evidence |
| N22 | 19 training texts also appear in the frozen test (DEC-001) |
| N26 | The frozen test has been run and both log lines say "dirty": Git held old line endings in its cache, while the files matched `7925890` byte for byte |

### Closed on 11 Dec

| # | What was closed |
|---|---|
| N6 | `.gitattributes` now keeps the line endings of `frozen_test.csv` |
| N7 | Frozen test run once for the keyword router and the baseline (baseline passes all five terms); local tag `v1-freeze` at `7925890`. The neural ensemble merged after the run and has no frozen result |
| N8 | Neural implementation merged into `dev` in PR #35 and into the current baseline branch in PR #36 |
| N10 | Current README and `context/final_metrics.md` compare the keyword router, DEC-014 baseline and neural ensemble on validation and field samples |
| N11 | Neural ensemble scored on the 43-message field B file; its frozen-test result remains absent at `v1-freeze` |
| N20 | Baseline results re-stamped `0516186`, values unchanged |
| N21 | PRD risk row, `context.md`, `grid_run_1.md` and the neural rows of `final_metrics.md` updated |
| C4 | Variant table marked exploratory; cite the grid |
| C5 (part) | Duplicate lemma plus character-only grid runs are now skipped |

---

## Summary

| # | Issue | Owner | Size | Status, 11 Dec |
|---|---|---|---|---|
| A1 | Three different field A fraud limits | Team | Decision | Done |
| A2 | Pick or closest alternative | Rohit | Decision | Done |
| A3 | DEC-007 still a draft at the old setting | Rohit, Kunal | Decision + entry | Done |
| B1 | PRD says validation is 2,000 rows, no out-of-scope | Kunal | One line | Done |
| B2 | Split entry says validation is 2,000 rows | Nitya | New entry | Done |
| B3 | DEC-007 counts the 100 out-of-scope twice | Rohit | In replacement entry | Done |
| B4 | DEC-008 cited but missing | Nitya | New entry | Done |
| B5 | DEC-007's DEC-006 numbering note is wrong | Rohit | One line | Done |
| B6 | PRD says 33 of 84 settings pass | Kunal | One line | Done |
| B7 | PRD cites a missing commit and a wrong command | Kunal | One line | Done |
| B8 | PRD risk row describes finished work | Kunal | One line | Done |
| B9 | PRD neural row reads like a decision taken | Kunal | One line | Done |
| B10 | Baseline summary calls the grid uncommitted | Rohit | Two lines | Done |
| B11 | `results/README.md` overstates who writes the numbers | Low priority | One line | Done |
| C1 | Code still runs the original baseline (code part done; settings switch waits on A2) | Rohit | Settings + rerun | Done |
| C2 | Confidence column wrong after a fraud override | Rohit | Small code | Done |
| C3 | "Freeze my account" messages missed | Rohit, Kunal | Design + change request | Open |
| C4 | Variant comparison not tied to a commit | Rohit | Commit a script | Done |
| C5 | Grid needs trimming and a stricter out-of-scope rule | Rohit | Small code | Partly done |
| D1 | No neural model | Neural Model Owner | Stage 3 | Partly done |
| D2 | No `src/predict.py` | Kunal | Stage 4 | Done |
| D3 | Field sample B not collected | Kunal + all | Stage 3 | Done for the baseline |
| D4 | No main video | Nitya + all | Stage 3 | Open |
| D5 | README results blank | Kunal | Stage 4 | Mostly done |
| E1 | Follow-up fixes uncommitted | Rohit | Commit | Done |
| E2 | Branch not pushed, no pull request | Rohit | Push + PR | Done |

**Rechecked Fri 11 Dec 2026** against `baseline_owner_rohit`: A1–A3, B1–B11, C1, C2, D2, E1 and E2 are done (the decision entries still need review); D1 and D5 are partly done; C3–C5, D3 and D4 are open. **Later on 11 Dec:** D3 is done for the baseline (see below). Subsequent changes in this checkout record the incomplete video and contribution details explicitly; the underlying deliverables are still absent.

**Suggested order (original):** A1 → A2 and A3 together with C1 → B1 to B9 in one documentation pass → D3, because field sample B is the only honest check left.

---

## A. Decisions the team has to make

These block other fixes: the decision log, the settings and the README all depend on them.

### A1. Three different limits for field A fraud misses

**Status, 11 Dec:** Done 11 Dec (DEC-014): `FIELD_A_MAX_FRAUD_MISSED` 5 → 3 in `src/grid.py:58`; `docs/PRD.md:90` now states a relative rule (no more field A fraud misses than the DEC-014 setup's 3 of 90) and reports the bank's rate (1 of 90) as a limitation no model meets. Awaits team review in the pull request.

**What is wrong.** Three documents use three different limits for how many of field A's 90 fraud messages may go to a wrong queue:

| Source | Rule | Misses allowed (of 90) |
|---|---|---|
| Bank's rate (4 of 240 on the frozen test) applied to field A | 1.67% | **1** |
| `docs/PRD.md:90` and `docs/DECISIONS.md:77` (DEC-007) | 3% | **2** |
| `src/grid.py:57`, `FIELD_A_MAX_FRAUD_MISSED` | "no worse than the current baseline" | **5** |

**Why it matters.**

- Under the PRD and DEC-007 rule (at most 2), **both the current baseline (5 misses) and the grid's pick (3) fail**. DEC-007 lists this as a condition that would change the decision, so by its own terms it has been triggered and nobody has acted on it.
- A reader who sees "passes the field A check" cannot tell which limit was meant.
- The bank's limit is written for the frozen test (240 fraud messages), not for field A. Applying it to field A is a choice the team can make, not a client requirement.

**What each limit would do to the grid's 94 models** (all pass on validation):

| Limit | Models kept | Cheapest kept on validation | Consequence |
|---|---|---|---|---|
| 1 | 0 | — | Nothing survives; no model can be chosen this way |
| 2 | 1 | lemma, word (1,1), C = 80: Rs 3,621; 45% auto-routed on field A; 7 of 100 out-of-scope leaked on validation | Forces a model much worse on validation, chosen on one fraud message |
| 3 | 7 | The closest alternative (Rs 1,943) and the pick (Rs 2,046) | Same answer as today |
| 5 (current) | 23 | Same two | Same answer as today |

**Options.**

1. **Keep 5 as a relative safety check, and say plainly it is not the bank's limit.** Field A then only stops a new model getting less safe than today. Update the PRD and DEC-007 to match.
2. **Tighten the grid to 3.** This is the same answer today, a stricter rule for future runs, and it matches the best result we can actually reach.
3. **Keep the PRD's 3% (2 misses) as the ship rule.** Then nothing in the grid can ship until the "freeze" gap (C3) is fixed, and the README must say the system fails its own guardrail.
4. **Use the bank's rate (1 miss) as the ship rule.** Same consequence as option 3, but stricter.

**Recommendation.** Separate the two uses, which are currently confused:

- **For choosing models in the grid:** a relative rule. Option 1 or 2; 3 is the better default for run 2.
- **For promising the bank:** state the field A result honestly against the bank's rate (1 of 90). Record that no model meets it and that C3 is the fix.

Write this once, in a new decision entry, and point the PRD and DEC-007's replacement to it.

### A2. Choose between the pick and the closest alternative

**Status, 11 Dec:** Done 11 Dec: the pick (character 2–5-grams, C = 5, 0.50, `to_human` 0.1), by the simplicity rule. The alternative is recorded as alternative 1 in DEC-014 and stays available as `--preset grid_alt`.

**What is wrong.** The grid ended with two setups that are tied by its own rules, and nobody has chosen:

| | Pick | Closest alternative |
|---|---|---|
| Features | character 2–5-grams only | word 1-grams + character 2–5-grams |
| C | 5 | 3 |
| Operating point | 0.50, `to_human` 0.1 | 0.55, `to_human` 0.2 |
| Validation cost per 1,000 | Rs 2,046 | Rs 1,943 |
| Validation misroutes | 1.3% | 0.8% |
| Intent accuracy | 89.2% | 90.0% |
| Training intent accuracy | 98.4% | 98.94% |
| Out-of-scope leaked (of 100) | 4 | 4 |
| Field A fraud missed (of 90) | 3 | 3 |
| Field A cost per 1,000 | Rs 23,644 | Rs 23,622 |
| Vectorizers | 1 | 2 |

**Why it matters.** C1 (switching the code) and A3 (the decision entry) both wait on it. The Rs 103 gap is about 5 misroutes on 2,100 messages, inside the noise of one split, so the numbers alone don't settle it.

**Options.**

1. **The pick, by the simplicity rule (P7).** One vectorizer, so less to explain, maintain and break.
2. **The alternative, by misroute rate.** Its 0.8% misroutes gives the most margin on the 3% term, and it has the highest intent accuracy among qualifying setups.
3. **Defer until field B is scored (D3)** and let the honest check break the tie. This costs time, and field B is small.

**Recommendation.** Option 1, unless the team values misroute margin over simplicity. Either way, record the other one as alternative 1 in the decision entry with its numbers. Both pass on validation and match on field A, so the entry should say plainly that this is a judgement call.

### A3. DEC-007 is still a draft at the old setting

**Status, 11 Dec:** Done 11 Dec: DEC-014 written (DEC-009 to DEC-013 are taken by pull request #19). DEC-007 is marked "superseded by DEC-014" in the index only; its entry is unchanged. Kunal still to review.

**What is wrong.** DEC-007 records the original baseline's setting (threshold 0.55, `to_fraud` 0.3) as a draft. Since then:

- The grid found a cheaper setting with the `to_human` rule.
- Field A was scored, and 5 of 90 fraud missed triggers DEC-007's own condition for reopening it (see A1).
- A replacement entry is drafted in `context/baseline/baseline_grid.md` section 9.8 but not in the log.

**Why it matters.** The decision log is a graded requirement (R4: at least three alternatives with numbers). Today it records a setting nobody intends to ship.

**Options.**

1. **Close DEC-007 as superseded,** and add a new entry from the 9.8 draft. This follows the log's rule: never edit an old entry; new evidence opens a new one.
2. **Finalise DEC-007 as is,** then supersede it immediately. This is accurate as history but adds an extra step.
3. **Rewrite DEC-007 in place.** It is still a draft, so this is defensible, but it loses the record of why the first setting was chosen.

**Recommendation.** Option 1, after A1 and A2. The new entry should:

- fix B3 (the double-count);
- state the field A limit from A1;
- carry the note that field A is not an independent test of the pick;
- list at least three alternatives with numbers. Section 9.8 already has five.

Kunal reviews it, since DEC-007 is co-owned.

---

## B. Stale or wrong documentation

Each is a small edit. Together they are what a reviewer or grader will notice first, because the documents contradict the data.

### B1. The PRD says validation has 2,000 rows and no out-of-scope messages

**Status, 11 Dec:** Done (by Kunal, before 11 Dec): `docs/PRD.md:47` now gives 2,100 messages, 100 out-of-scope.

**What is wrong.** `docs/PRD.md:47` says "`data/splits/val.csv` has 2,000 messages and none are out-of-scope… the threshold is tuned without it". The file has 2,100 rows, including 100 out-of-scope messages, and the threshold was tuned with them.

**Why it matters.** It presents a gap that has been fixed as still open, and it contradicts every result file.

**Options.** (a) Rewrite the bullet to describe the current split. (b) Delete it and rely on the risk table, once B8 is fixed.

**Recommendation.** (a). Say that validation is 2,100 messages, 100 of them out-of-scope (4.8% against 8.9% in the frozen test). The mix difference is still worth stating.

### B2. The split decision entry records validation as 2,000 rows

**Status, 11 Dec:** Done 11 Dec: DEC-008 records the addition; DEC-001 is left unedited and is read with it.

**What is wrong.** `docs/DECISIONS.md:58` says "Training: 8,003 rows; validation: 2,000 rows." That was true before the out-of-scope messages were added.

**Why it matters.** The entry is accurate for the Banking77 part, but it reads as the size of `val.csv`.

**Options.** (a) A new entry recording the addition (this is B4, DEC-008), which this entry can then be read alongside. (b) Edit the entry, which breaks the log's "never edit" rule.

**Recommendation.** (a). Writing DEC-008 fixes both B2 and B4.

### B3. DEC-007 counts the 100 out-of-scope messages twice

**Status, 11 Dec:** Done 11 Dec: DEC-014 gives the partition as 2,100 (2,000 Banking77 + 100 out-of-scope). DEC-007 left unedited.

**What is wrong.** `docs/DECISIONS.md:65` says "`data/splits/val.csv` (2,000) plus the 100 messages of `data/oos_val.csv`… 2,100 messages". `val.csv` already contains the 100, so a reader following this against today's file would add them again (2,200).

**Why it matters.** Someone reproducing the numbers would get different results.

**Options.** (a) Fix it in A3's replacement entry. (b) Edit DEC-007 now; it is a draft.

**Recommendation.** (a): write the replacement as "`data/splits/val.csv` (2,100: 2,000 Banking77 + 100 out-of-scope)". If DEC-007 stays visible for long, (b) is acceptable, since it is still a draft.

### B4. DEC-008 is cited but doesn't exist

**Status, 11 Dec:** Done 11 Dec: DEC-008 drafted from `src/data.py` and the client's leak check; Nitya to confirm as owner.

**What is wrong.** DEC-007 says "see DEC-008 in the Data Owner's pull request" for the decision to add `oos_val.csv` to validation. No DEC-008 is in the log.

**Why it matters.** Adding out-of-scope messages to validation changed every result. It is exactly the kind of decision the log is for, and a reader following the reference finds nothing.

**Options.** (a) Nitya writes DEC-008 with its numbers: before and after row counts, the out-of-scope share against the frozen test, and the overlap check. (b) Remove the reference from DEC-007's replacement.

**Recommendation.** (a). The facts are already in `src/data.py` and `context/baseline/data_flow.md` section 3. It also fixes B2.

### B5. DEC-007's numbering note is wrong

**Status, 11 Dec:** Done 11 Dec: a numbering line under the index says DEC-002 to DEC-006 were never used, and DEC-009 to DEC-013 are in pull request #19.

**What is wrong.** `docs/DECISIONS.md:62` says "`src/keyword_router.py` already cites DEC-006, so this takes DEC-007". No file in `src/` mentions DEC-006, and DEC-002 to DEC-006 don't exist.

**Why it matters.** It makes the log look as if five entries are missing.

**Options.** (a) Drop the note in the replacement entry, and number new entries from DEC-002 onwards. (b) Keep DEC-007 and DEC-008 as they are, and add a line in the index that DEC-002 to DEC-006 were never used.

**Recommendation.** (b). Other documents already cite DEC-007 and DEC-008, so renumbering would break references.

### B6. The PRD's sweep count is stale

**Status, 11 Dec:** Done (by Kunal); now "43 of 98" after the DEC-014 rerun.

**What is wrong.** `docs/PRD.md:74` says "33 of 84 swept operating points pass". The current sweep (`results/val/baseline_sweep.csv`) has 98 points (14 thresholds × 7 fraud rules), and 38 pass.

**Options.** Change it to "38 of 98".

**Recommendation.** Do that, citing the file.

### B7. The PRD cites a missing commit and a wrong command

**Status, 11 Dec:** Done (by Kunal); line 68 rewritten again on 11 Dec for the DEC-014 rerun.

**What is wrong.** `docs/PRD.md:68` says numbers "reproduce from commit 544836c… with `python src/baseline.py run`". That commit doesn't exist, and `baseline.py` takes no `run` argument.

**Options.** Cite `2525b4a` (where the baseline code was committed; the result files record `bd643c3`, same code), and the command `python src/baseline.py`.

**Recommendation.** Do that. Once E1 and E2 are done, a commit on `main` is better still.

### B8. A PRD risk row describes finished work

**Status, 11 Dec:** Done (by Kunal); the row now cites DEC-008.

**What is wrong.** `docs/PRD.md:98` lists "Validation has no out-of-scope messages…" as a high risk, with the action "add `data/oos_val.csv` tonight". That was done.

**Options.** (a) Mark it closed, with the date and a reference to DEC-008. (b) Delete it.

**Recommendation.** (a). A closed risk shows the process worked. Then add the real remaining risk: out-of-scope measured on only 100 messages, where 4 of 100 is consistent with 5 to 30 of 300 on the frozen test.

### B9. The PRD's neural row reads like a decision already taken

**Status, 11 Dec:** Done (by Kunal).

**What is wrong.** `docs/PRD.md:75` says, for the PyTorch classifier, "Decided against the baseline on Wed at its own threshold", with status "Open". It means "will be decided", but reads as "was decided against".

**Options.** Reword to "To be compared with the baseline at its own operating point (Stage 3)".

**Recommendation.** Do that.

### B10. The baseline summary calls the grid uncommitted

**Status, 11 Dec:** Done 11 Dec: item 9.2 marked done at `2c8da9c`; line 367 corrected.

**What is wrong.** `private/baseline_summary.md:339` (item 9.2) and `:367` say the grid is uncommitted. It went in at `2c8da9c`.

**Options.** Mark 9.2 done, with the commit, and drop "(uncommitted)" from line 367.

**Recommendation.** Do that. The file is private, so this is for your own accuracy.

### B11. `results/README.md` overstates who writes the numbers

**Status, 11 Dec:** Done 11 Dec: `results/README.md` now names `src/sweep.py` and `src/grid.py` and the `verdicts()` cross-check.

**What is wrong.** It says "Every number you report comes from a file in this folder, written by `client/accept.py`." The sweep (`baseline_sweep.csv`) and grid (`grid/models.csv`, `points.csv`) files are written by project scripts. Those scripts import the client's `metrics()` unchanged, and the grid's pass or fail agrees with the client's `verdicts()` on all 11,844 points.

**Why it matters.** It matters little: the spirit holds. But it is the starter's text, so a grader may check the letter.

**Options.** Add one line saying sweep and grid files come from `src/sweep.py` and `src/grid.py` using the client's `metrics()`, with the cross-check.

**Recommendation.** Add the line when convenient.

---

## C. Code and results

### C1. The code still runs the original baseline

**Status, 11 Dec:** Done 11 Dec: `src/settings.py` holds the pick; `baseline.py`, `sweep.py`, `chart.py` and `confusion.py` rerun. Every value equals the grid row (validation Rs 2,045.71, field A 3 of 90, Rs 23,644). `models/baseline.pkl` regenerated with its setup, so `predict.py` no longer needs its old-format fallback. Tests: 215 pass.

**What is wrong.** `src/settings.py` holds word 1–2-grams, C = 10, threshold 0.55, `to_fraud` 0.3. `src/baseline.py` builds only a word TF-IDF, so it cannot produce the grid's pick (character 2–5-grams) or the alternative (word + character). `models/baseline.pkl` and every `results/*/baseline*` file are the original baseline.

**Why it matters.** The documents recommend one system, and the code ships another. `predict.py` (D2) and the frozen-test run will use whatever `baseline.py` saves.

**Options.**

1. **Extend `baseline.py`** with a feature setting in `settings.py`: word, character or both. Set the chosen values and rerun `baseline.py`, `sweep.py` and `chart.py`. The sweep's thresholds (0.30 to 0.95) already cover both candidates' points (0.50 and 0.55), so it needs no change.
2. **Reuse `fit_one` from `src/grid.py`** inside `baseline.py`, so both share one model-building function. Less duplication, but a bigger change.
3. **Keep the original baseline** and present the grid pick only as "the next version". Honest, but it leaves Rs 400 per 1,000 on the table and a mismatch to explain.

**Recommendation.** Option 1 after A2, with a test that the rerun reproduces the grid's numbers for the chosen setup (Rs 2,046 or Rs 1,943). That proves the two scripts agree.

**Progress (9 Dec 2026, uncommitted).** The code part is done; only the settings switch is left.

- `src/baseline.py` now trains any of the grid's 94 setups: preprocessing, features, C, labels, class weight, `min_df` and calibration. Choose with `--preset original|grid_pick|grid_alt` (`settings.PRESETS`) or `--key "<grid key>"`, which uses that model's best point from `results/val/grid/models.csv`. `--threshold`, `--fraud-rule` and `--fraud-rule-p` override the point. `--tag` and `--out` keep the outputs away from the committed `baseline.*` files.
- `settings.py` still defaults to the original baseline, so `python src/baseline.py` writes the same files as before.
- `tests/test_baseline.py`: 198 smoke tests pass.
  - All 94 grid setups build, predict and route.
  - The decision layer matches `grid.route` at all 126 points, with and without an out-of-scope class.
  - Keys convert to setups and back unchanged.
  - The presets match their grid rows.
- Full runs, written to the scratchpad and not committed:
  - **Original:** prediction and probability files identical byte for byte to the committed ones. Validation Rs 2,447.62; field A 5 of 90 fraud missed.
  - **Pick:** Rs 2,045.71, 1.32% misroutes, 4 of 100 out-of-scope leaked; field A 3 fraud missed, Rs 23,644. Intent accuracy 89.2%. Matches `models.csv` in every column.
  - **Alternative:** Rs 1,942.86, 0.83% misroutes; field A 3 fraud missed, Rs 23,622. Intent accuracy 90.0%. Matches `models.csv` in every column.
- `models/baseline.pkl` now stores `config`, `vectorizers` and `model`. `predict.py` (D2) should read this format.

**Still to do.**

- After A2, set the chosen values in `settings.py` (with the decision entry from A3), then rerun `baseline.py`, `sweep.py` and `chart.py`.
- `sweep.py` reads only the default probability file and ignores the `OOS` column that setups with an out-of-scope class write. This doesn't matter for either candidate, since both use intent labels only.
- C2 (confidence) was left unchanged on purpose, so the original's files would reproduce byte for byte.

### C2. The confidence column is wrong after a fraud override

**Status, 11 Dec:** Done 11 Dec: `chosen_confidence()` in `src/baseline.py`, used by the result files and by `src/predict.py`; tested in `tests/test_baseline.py`.

**What is wrong.** `src/baseline.py:80` and `:83` write `confidence = max(queue probabilities)` for every message. When the fraud rule sends a message to FRAUD or HUMAN, the confidence still belongs to the top queue. For example, a message routed to FRAUD can carry 0.7, which is its CARDS probability.

**Why it matters.** Scoring ignores confidence, so no result changes. But `predict.py` must show a queue with a confidence, and an agent seeing "FRAUD, 0.70" would read 0.70 as the fraud probability.

**Options.**

1. Report the probability of the queue actually chosen: P(FRAUD) when the rule sends to FRAUD, and the top queue's probability for HUMAN.
2. Write two columns: `top_queue_prob` and `fraud_prob`.
3. Leave it, and document that confidence means "top queue probability".

**Recommendation.** Option 1, because it is what a reader expects. It is a two-line change in `route_row`.

### C3. "Freeze my account" messages are missed

**What is wrong.** In every model inspected, **every** field A fraud miss is a CLINC150 `freeze_account` message, for example *"i want my account locked out"* → ACCOUNT.

- Banking77 has no "freeze my account" intent, so the model has never seen this meaning.
- In training, "block" and "lock" mostly appear in `pin_blocked`, a CARDS intent.
- The bank maps `freeze_account` to FRAUD but the near-identical `account_blocked` to ACCOUNT (`client/field_a_map.csv`).

**Why it matters.** It is the whole reason no model meets the bank's fraud rate on field A (A1). No setting fixes it: the best of 94 models still misses 2.

**Options.**

1. **Guard rule in `predict.py`:** a message matching freeze, lock or block plus account or card goes to HUMAN, or to FRAUD.
   - Cheap and transparent.
   - It was designed after seeing field A's errors, so field A can no longer test it. Say so, and test it on field B.
   - Check first on validation how many Banking77 messages it catches (for example `pin_blocked`) and what that costs.
2. **Add training data** for the meaning: new "freeze my account" messages written by the team, labelled as a fraud intent.
   - Never copy or paraphrase field A messages, which would leak them into training.
   - Needs a change request, because the bank owns the intent map.
3. **Change request to the client** about the mapping: should `freeze_account` really be FRAUD while `account_blocked` is ACCOUNT? Include three example messages and the cost effect (each miss costs Rs 2,040).
4. **Accept and document it** as a known limitation in the README.

**Recommendation.** Option 3 now, since it is cheap and the brief rewards it. Then option 1 sending to HUMAN rather than FRAUD: a wrong HUMAN costs Rs 12, a wrong FRAUD Rs 40. Measure it on validation and field B, and state that field A was used to design it. Option 2 only if the client agrees.

### C4. The variant comparison is not tied to a commit

**What is wrong.** The 10 measured variants in `context/baseline/baseline_choice.md` came from a script run in the scratchpad, which isn't in the repo. The numbers can't be traced to code.

**Why it matters.** Requirement: every number names its source. These numbers are cited in decision drafts.

**Options.**

1. Commit the script (for example `src/variants.py`), rerun it, and commit its output files.
2. Drop the variant table and cite the grid instead. The grid covers most of the same variants and is committed with its results.

**Recommendation.** Option 2, unless a variant cited in a decision isn't in the grid. The grid is the larger, committed version of the same experiment.

### C5. The grid needs trimming and a stricter out-of-scope rule

**What is wrong.**

- The grid trains "lemma + character-only" models. Character features read the raw text, so lemmatising changes nothing and these are duplicates of the "none" runs. For example, `s1|lemma|char25|C=5` has exactly the pick's numbers.
- A setup passes with up to 10 of 100 out-of-scope leaked. On 100 messages, 10 is consistent with well over 30 of 300 on the frozen test.

**Why it matters.** The duplicates waste about a sixth of stage 1, and can make a duplicate look like the winner (as above). The loose out-of-scope rule lets setups through that could fail the frozen test.

**Options.**

1. Skip lemma when the features are character-only. Add a rule of at most 4 of 100 out-of-scope on validation, or 3 for real margin.
2. Leave the grid as is, since it is finished, and apply both only if there is a run 2.

**Recommendation.** Option 2 for now. Apply option 1 before any rerun, and note the duplicates wherever the grid's results are cited.

---

## D. Stage 3 deliverables missing

These are outside the Baseline Owner's role, but they decide the Stage 3 gate.

### D1. No neural model

**Status, 11 Dec:** Partly done: `src/neural.py` is in pull request #19, not on `dev`. Its comparisons use the DEC-007 baseline (Rs 2,448); redo them against DEC-014 (Rs 2,046).

**What is wrong.** There is no `src/neural.py`, no loss log, no loss curve, no stopping rule, and no saved model. The owner is still not named in `docs/CONTRIBUTIONS.md`.

**Why it matters.** Requirement R3, and the comparison table (keyword, baseline, neural) can't be built without it.

**Options.**

1. Name an owner today and build the planned `nn.EmbeddingBag` classifier. It is small and fast to train on 8,003 messages.
2. Rohit builds it, reusing the data loading and scoring code from `baseline.py`, and the role is recorded honestly in `CONTRIBUTIONS.md`.

**Recommendation.** Option 1 if someone is available today. The stopping rule must be written **before** training and stated in the README. Its operating point must be chosen on validation with the same 126-point search, and field A used only to reject.

### D2. No `src/predict.py`

**Status, 11 Dec:** Done (by Kunal): `src/predict.py` and `tests/test_predict.py`.

**What is wrong.** There is no script that loads the saved model, without retraining, and returns a queue or HUMAN with a confidence.

**Why it matters.** Requirement R7 and demo steps D1 to D3. Empty or nonsense input must go to HUMAN.

**Options.** (a) Kunal writes it against `models/baseline.pkl` now, and it is updated when C1 changes the model. (b) Wait for C1.

**Recommendation.** (a). The interface doesn't depend on the features. Include C2's confidence fix and the C3 guard rule once decided.

### D3. Field sample B not collected

**Done for the baseline, Fri 11 Dec.** 43 messages, labelled twice (30 of 43 agree, kappa 0.64), scored once with the saved DEC-014 model: 1 of 5 fraud missed, 2 of 12 misroutes, 27.9% auto-routed, Rs 57,023 per 1,000 (`results/field/b_baseline.json`). PRD evidence rule 3 and DEC-014's misroute trigger are met. Keyword router scored on B too. Still open: the neural model on B, and a note of how the 13 disagreements were settled. The text below is the issue as first written.

**What is wrong.** `data/field_b.csv` has only its header. There is no `label_1` or `label_2`, no agreement score, and no field B results.

**Why it matters.** Field A has now been used to reject models and narrow the grid's search, so **field B is the only fully independent check** on other people's wording. Requirement R6 needs the agreement figure in the README.

**Options.**

1. Each member collects 10 messages from people outside the team, as the brief says. Two members label them independently, then run `client/accept.py agree` and settle disagreements.
2. If collection is slow, score what exists and say how many messages it is.

**Recommendation.** Option 1, as a top priority. Score the chosen baseline on it **once**, after A2, and don't tune on it.

### D4. No main video

**What is wrong.** There is no `video/main.mp4`. Each member records a chapter; 8 to 10 minutes in total.

**Options.** Record chapters now from what exists, or after A2 and C1 so the baseline chapter shows the final system.

**Recommendation.** Record the baseline chapter after C1. Other chapters needn't wait.

### D5. README results are blank

**Status, 11 Dec:** Partly done: run steps, field samples, limitations, team, verdict, architecture, decisions, stopping rule and AI session are recorded. Main/top-up video files and chapter details are absent, and other members' AI use is not recorded.

**What is wrong.** The README has no product name, verdict table, known limitations, run commands, timings or architecture diagram filled in.

**Why it matters.** Requirement R8. It is the first thing a grader reads.

**Options.** Fill it as each piece lands, or in one pass at Stage 4.

**Recommendation.** Start the "known limitations" section now, since its content is known:

- the field A failures and the "freeze" gap;
- out-of-scope measured on only 100 messages;
- one split, with no error bars;
- field A is not an independent test of the pick.

---

## E. Housekeeping

### E1. The follow-up fixes are uncommitted

**Status, 11 Dec:** Done.

**What is wrong.** `context/baseline/baseline_grid.md`, `context/baseline/data_flow.md`, `context/baseline/grid_run_1.md`, `context/baseline/issues.md`, `docs/DECISIONS.md`, `results/val/baseline.json` and `results/field/a_baseline.json` are changed but not committed.

**Why it matters.** Until committed, nobody else sees them, and the JSONs' `bd643c3` stamp isn't explained by any commit.

**Options.** One commit with a message explaining the re-score: same numbers, stamped from a checkout of `bd643c3` because the baseline code is unchanged since `2525b4a`.

**Recommendation.** Do that.

### E2. The branch is not pushed and has no pull request

**Status, 11 Dec:** Done: branch pushed; pull requests #9 to #17 merged.

**What is wrong.** `baseline_owner_rohit` exists only locally, with no pull request. Gates count only when files are on `main`.

**Options.** Push, then open a pull request to `dev` (or `main`, per the team's flow) with a named reviewer. The review covers the code, the results and the decision drafts.

**Recommendation.** Do it today, after E1. Kunal is the natural reviewer for the decision entries, Nitya for the data and result files.
