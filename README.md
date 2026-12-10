# <Product name>: support inbox triage for an Indian digital bank

<One paragraph, three sentences at most. Who uses this, what it decides for every message, and what it saves the bank, in the client's money. Write it last, when you have the numbers.>

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Frozen-test runs at tag `<v1-freeze>`, commit `<hash>`, written by `client/accept.py test`. Copy the numbers from `results/final/*.json`; never type them from memory.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | | | | | | |
| TF-IDF plus logistic regression | | | | | | |
| PyTorch model | | | | | | |

<One sentence: which system you recommend the bank ships, and the single number that decides it.>

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries
python client/build_data.py       # downloads and checks the data; builds the frozen test
python src/predict.py "my card was stolen"   # route one message with the saved model, no training
python src/keyword_router.py && python src/baseline.py && python src/sweep.py   # reproduce the keyword and baseline result files
python src/chart.py               # regenerate the threshold trade-off chart
python src/predict.py --model models/neural.pt "my card was stolen"
python src/predict.py --model models/neural.pt ""
python src/neural.py charts        # regenerate neural loss and threshold charts
```

Measured on a laptop on Thu 10 Dec, not yet on a 2-core Codespace: `predict.py` about 1 second, `keyword_router.py` under 1 second, `baseline.py` about 35 seconds (the DEC-014 setup, re-timed Fri 11 Dec), `sweep.py` and `chart.py` under 1 second each. Tests: `python -m pytest tests -q`.

## Architecture

With the saved neural model, `predict.py` turns words and character fragments into two pooled embedding vectors. A small PyTorch network predicts 77 banking intents and an out-of-scope class. The router sums the intent probabilities by queue and applies the saved thresholds and account-lock guard to decide between a queue and HUMAN. The client scorer checks saved predictions against labelled messages.

| Model on validation | Fraud misroutes | OOS auto-routes | Misroutes among automated | Automation | Rs per 1,000 | Client terms |
|---|---:|---:|---:|---:|---:|---|
| Keyword router | 64/160 | 2/100 | 22.46% | 74.86% | 70,693.33 | Fail |
| Original TF-IDF baseline | 0/160 | 5/100 | 1.26% | 83.10% | 2,447.62 | Pass |
| Grid-pick TF-IDF baseline | 0/160 | 4/100 | 1.32% | 86.76% | 2,045.71 | Pass |
| Saved PyTorch model | 0/160 | 4/100 | 2.00% | 90.38% | 1,878.10 | Pass |

The saved neural model correctly predicted the specific intent for 88.0% of the 2,000 Banking77 validation messages. The routing results above include all 2,100 messages. Scores are in [results/val](results/val) and the grid pick is documented in [grid_run_1.md](context/baseline/grid_run_1.md).

This command trains the selected architecture on the committed splits and writes the predictions, scores, and charts using the policy in `src/settings.py`.

```bash
python src/neural.py train
```

The [model comparison](results/val/neural/comparison.csv) records four runs on the same validation set. The [decision log](docs/DECISIONS.md#dec-012-keep-one-neural-training-workflow-11-december-2026) describes the test plan and why the combined word and character model won.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline threshold 0.50, competing fraud at 0.10 | The original baseline cost Rs 2,447.62 per 1,000 on validation. The grid pick costs Rs 2,045.71. | [DEC-014](docs/DECISIONS.md) |
| Neural routing policy at 0.65, competing fraud at 0.05, OOS at 0.01 | Before the account guard, 0.75 cost Rs 1,889.52 and 0.70 cost Rs 1,893.33 compared with Rs 1,872.38 at 0.65 | [DEC-010 and DEC-011](docs/DECISIONS.md) |
| Account-lock requests can require a human review | Field A fraud misroutes fell from 12 to 9. Validation cost rose from Rs 1,872.38 to Rs 1,878.10 | [DEC-011](docs/DECISIONS.md) |

**Neural stopping rule.** Stop after five epochs without a cumulative validation cross-entropy improvement of 0.001, or after 45 epochs. The selected run stopped at epoch 14 and restored epoch 9, which had the lowest validation loss. The loss log and charts are under [results/val/neural](results/val/neural).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Both systems fail. Keyword router: 26 of 90 fraud missed, 11.5% misroutes, Rs 151,078 per 1,000. Baseline (DEC-014 setup): 3 of 90 fraud missed, 53.9% auto-routed, 6.7% misroutes, Rs 23,644 per 1,000; the first setting (DEC-007) missed 5 and cost Rs 35,911 | `results/field/a_keyword.json`, `results/field/a_baseline.json` |
| B | 40 messages with two labels each | The recorded labels agree on 40 of 40 (100%), with Cohen's kappa of 1.00. Model scoring is pending. | `data/field_b.csv`, `python client/accept.py agree --file data/field_b.csv` |

The baseline fails four of the five terms on Field A, and every fraud miss is a "freeze my account" message. Field B gives the team a separate set of messages to check.

The saved neural model also fails Field A, with 9 of 90 fraud messages misrouted and 31 of 283 automated routes wrong. Field A informed the account-lock guard, so the before and after [field scores](results/field) describe the known sample.

## Known limitations

- Fails on other wording: field sample A fails four of five terms (`results/field/a_baseline.json`).
- Every field A fraud miss is a "freeze my account" message; Banking77 has no such intent (`context/baseline/issues.md` C3).
- Out-of-scope is measured on only 100 validation messages; 4 or 5 of 100 is weak evidence for the frozen test's 300.
- One split and one seed, no error bars: setups within about Rs 100 per 1,000 of each other are tied.
- Field A was used to filter models in the grid (`src/grid.py`), so it is not an independent test of the grid's pick.
- No Indian context in training: 0 of 8,003 messages mention UPI, KYC, rupees, NEFT or IMPS; Hinglish is absent (`docs/PRD.md`).
- 19 training texts also appear in the frozen test, one with a conflicting label (`docs/DECISIONS.md` DEC-001).
- No model meets the bank's fraud rate on field A (4 of 240, so 1 of 90): the baseline misses 3 of 90 (`docs/DECISIONS.md` DEC-014).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Nitya | nitya-555 | Data and Evaluation Owner | |
| Rohit | rohitpandeyecon-del | Baseline and Operating-Point Owner | |
| Mohit | MohitPasupuleti | Neural Model Owner | |
| Kunal Pidiha | KunalwritesCode | Product and Field Owner | |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, <length>. Chapters: <mm:ss member, part>; <...>.

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

<Three or four sentences: which tools, for what, what you rejected, and where the chats are kept (`ai/`).>

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
