# Who did what

As of 11 Dec 2026, Rohit and Kunal have partial contribution records; Nitya's and Mohit's activity details, reviewer records, and all video chapter times are not recorded in this checkout. `context/baseline/issues.md` tracks the remaining gaps. "Not recorded" means the repository does not establish the detail; it is not a claim that the work was not done.

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. A member whose contribution is thin can score lower than the team. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, the split, the leak check, the final frozen-test runs | What counts as a fair test |
| Baseline and Operating-Point Owner | `src/baseline.py`, the trade-off chart | The threshold and any fraud rule |
| Neural Model Owner | `src/neural.py`, the loss log and curve | The stopping rule and the model choice |
| Product and Field Owner | `src/predict.py`, field sample B scoring, the cost chart, `docs/PRD.md` | Whether to ship, in the client's money |

Team of three: there is no Product and Field Owner. The PRD goes to the Data Owner, `src/predict.py` to the Baseline Owner and the cost chart to the Neural Owner, and all three gather field sample B, which has 30 messages.

## Members

There is one block per member. Each member should complete their own missing details.

### Rohit (rohitpandeyecon-del)

| Field | Entry |
|---|---|
| Role | Baseline and Operating-Point Owner |
| Files I own | `src/baseline.py`, `src/keyword_router.py`, `src/sweep.py`, `src/chart.py`, `src/grid.py`, `src/confusion.py`, `src/field_b.py`, `src/final.py`, `src/train_metrics.py`, `src/settings.py`, `context/baseline/` |
| Pull requests I authored | #9 to #15, #17, #27, #31 |
| Pull requests I reviewed | None recorded |
| Decisions I own | DEC-014; DEC-007 with the Product and Field Owner (superseded) |
| The one number I will defend, and its file | Rs 2,560 per 1,000 on the frozen test, in `results/final/baseline.json` |
| My chapter in the main video (start time) | Not recorded; `video/main.mp4` is absent from this checkout |

### Nitya (nitya-555)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner |
| Files I own | `src/data.py`, the split, the leak check, and frozen-test runs (role assignment; individual contribution details not recorded here) |
| Pull requests I authored | Not recorded in this checkout |
| Pull requests I reviewed | Not recorded in this checkout |
| Decisions I own | Data-splitting and evaluation decisions (entry numbers/reviews not recorded here) |
| The one number I will defend, and its file | Not recorded in this checkout |
| My chapter in the main video (start time) | Not recorded; `video/main.mp4` is absent from this checkout |

### Mohit (MohitPasupuleti)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | Neural model, loss log and curve (implementation is on unmerged `feat/neural-model`) |
| Pull requests I authored | PR #19 (`feat/neural-model`) |
| Pull requests I reviewed | Not recorded in this checkout |
| Decisions I own | Neural model and stopping rule; DEC-009 to DEC-013 on the neural branch |
| The one number I will defend, and its file | Rs 1,878 per 1,000 on validation, `results/val/neural.json` on the branch; comparison against DEC-014 remains open |
| My chapter in the main video (start time) | Not recorded; `video/main.mp4` is absent from this checkout |

### Kunal Pidiha (KunalwritesCode)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | `docs/PRD.md`, `src/predict.py` and `tests/test_predict.py`, `data/field_b.csv` and its scoring, the cost view in the PRD and DEC-007, `context/context.md` |
| Pull requests I authored | #4 (PRD, DEC-007, field B brief), #18 (team review), #20 (status of `issues.md`), and the pull request adding `src/predict.py` |
| Pull requests I reviewed | Not recorded in this checkout |
| Decisions I own | DEC-007 (the baseline's operating point, with the Baseline and Operating-Point Owner); the ship or do not ship call in the client's money |
| The one number I will defend, and its file | Cost per 1,000 messages at the chosen operating point, in `results/val/baseline.json` (Rs 2,046 on validation with out-of-scope messages, for the setup chosen in DEC-014) |
| My chapter in the main video (start time) | Not recorded; `video/main.mp4` is absent from this checkout |
