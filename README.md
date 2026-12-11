# TRIAGE: support inbox triage for an Indian digital bank

TRIAGE reads each message sent to the bank's support team and either routes it to one of seven queues or hands it to a person. It is for the bank's support operations team, which today reads every message at Rs 12,000 per 1,000. On the frozen test the TF-IDF baseline brought that to Rs 2,560 per 1,000, a saving of Rs 9,440, and passed all five of the bank's terms (`results/final/baseline.json`).

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Frozen-test runs at commit `7925890`, written by `client/accept.py test` (`results/final/*.json`, `results/test_runs.log`). The log marks them "dirty" only because Git still held the old Windows line endings of `data/frozen_test.csv` in its cache; every file was byte for byte as committed. There is no `v1-freeze` tag yet. The PyTorch model has not been run.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84 | 9 | 22.6% | 71.5% | Rs 59,593 | **Fail** (fraud, misroutes, cost) |
| TF-IDF plus logistic regression | 0 | 22 | 1.6% | 83.1% | Rs 2,560 | **Pass** (all five) |
| PyTorch model | | | | | | |

Of the two systems run on the frozen test we recommend the TF-IDF baseline over the keyword router, decided by fraud: it sent 0 of 240 fraud messages to a wrong queue against the router's 84. This comes with a warning: it fails on both field samples, so it is not yet shown to work on your customers' own wording.

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries
python client/build_data.py       # downloads and checks the data; builds the frozen test
python src/predict.py "my card was stolen"   # route one message with the saved model, no training
python src/keyword_router.py && python src/baseline.py && python src/sweep.py   # reproduce the keyword and baseline result files
python src/chart.py               # regenerate the threshold trade-off chart
python src/field_b.py             # score field sample B with the saved model
python src/final.py               # frozen-test predictions; score with client/accept.py test
python src/predict.py --model models/neural.pt "my card was stolen"
python src/predict.py --model models/neural.pt ""
python src/neural.py charts        # regenerate neural loss and threshold charts
```

Measured on a laptop on Thu 10 Dec, not yet on a 2-core Codespace: `predict.py` about 1 second, `keyword_router.py` under 1 second, `baseline.py` about 35 seconds (the DEC-014 setup, re-timed Fri 11 Dec), `sweep.py` and `chart.py` under 1 second each. Tests: `python -m pytest tests -q`.

## Architecture

```mermaid
flowchart LR
    M[Incoming message] --> E{Empty or blank?}
    E -- yes --> H[HUMAN]
    E -- no --> V["TF-IDF, character 2 to 5 grams"]
    V --> L["Logistic regression, 77 intents<br/>models/baseline.pkl"]
    L --> Q["Sum intent probabilities into 7 queues<br/>client/intent_to_queue.csv"]
    S["src/settings.py<br/>threshold 0.50, to_human 0.1"] --> R
    Q --> R{"FRAUD at least 0.1 but not the top queue,<br/>or top queue below 0.50?"}
    R -- yes --> H
    R -- no --> A[One of the seven queues]
    A --> C[client/accept.py scores the predictions]
    H --> C
```

The model gives a probability for each of 77 intents, and these are added up into the seven queues. A message goes to its top queue only if that queue is confident enough and fraud has not been flagged elsewhere; otherwise a person reads it. The operating point is saved inside the model file, so `src/predict.py` needs no retraining.

### Neural model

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
| Baseline: character 2 to 5 grams, C = 5, threshold 0.50, `to_human` 0.1 | Word 1 + character 2 to 5 grams: Rs 1,943 on validation but needs a second vectorizer. Word 1 to 2 + character 2 to 5, C = 80: Rs 1,659 but 16 of 90 fraud missed on field A. Balanced class weights: 9 to 13 of 90 fraud missed on field A | `docs/DECISIONS.md` DEC-014 |
| Neural: threshold 0.65, `to_human` 0.05, OOS cutoff 0.01 | Word-only model: Rs 2,400, 10 of 100 out-of-scope. Character-only: Rs 2,543. Higher dropout: Rs 2,027. Chosen: Rs 1,878 | [DEC-009 through DEC-012](docs/DECISIONS.md) |
| The one change from the error sheet: not made yet | The 24 baseline validation misroutes are listed in `docs/ERROR_SHEET.csv`, still untagged | |

**Stopping rule for the neural model:** stop after five epochs without a cumulative validation cross-entropy improvement of 0.001, or after 45 epochs. The selected run stopped at epoch 14 and restored epoch 9. See [the neural learning curves](results/val/neural).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Both systems fail. Keyword router: 26 of 90 fraud missed, 11.5% misroutes, Rs 151,078 per 1,000. Baseline (DEC-014 setup): 3 of 90 fraud missed, 53.9% auto-routed, 6.7% misroutes, Rs 23,644 per 1,000; the first setting (DEC-007) missed 5 and cost Rs 35,911 | `results/field/a_keyword.json`, `results/field/a_baseline.json` |
| B | 43 messages written by people outside the team, labelled twice (agreement 30 of 43, 70%; Cohen's kappa 0.64) | Baseline (DEC-014 setup) fails four of five terms: 1 of 5 fraud missed, 0 of 5 out-of-scope auto-routed, 2 of 12 misroutes (16.7%), 27.9% auto-routed, Rs 57,023 per 1,000. Keyword router fails the same four terms: 2 of 5 fraud missed, 0 of 5 out-of-scope, 7 of 19 misroutes (36.8%), 44.2% auto-routed, Rs 106,233. Neural score pending for this revision | `results/field/b_baseline.json`, `results/field/b_keyword.json` |

Field samples A and B both say the baseline's validation pass does not carry over to other people's wording. On B it hands 31 of 43 messages to a person, and its misroute rate among auto-routed messages is 16.7% against 1.32% on validation, more than double, so we do not claim the client's third claim (`docs/PRD.md`, evidence rule 3). B is small (12 auto-routed messages), so this is a warning rather than proof. B was scored once with the saved model and nothing was tuned on it.

The two labellers disagreed on 13 of the 43 messages; the final label matches the first labeller's (`label_1`) on all 13.

The saved neural model failed Field A with 9 of 90 fraud misroutes and 31 errors across 283 automated routes. The score is in [results/field/a_neural.json](results/field/a_neural.json).

## Known limitations

- Fails on other wording: field sample A fails four of five terms (`results/field/a_baseline.json`) and so does field sample B (`results/field/b_baseline.json`).
- Every field A fraud miss is a "freeze my account" message; Banking77 has no such intent (`context/baseline/issues.md` C3).
- On field sample B only 12 of 43 messages are auto-routed, and none of its 5 fraud messages reaches the FRAUD queue: 4 go to a person and 1 to CARDS.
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

The Baseline and Operating-Point Owner used Claude Code (Claude) to write and run baseline code, score the field samples and the frozen test, and draft documentation. Numbers come from files written by the scorer or by committed scripts, and reruns were checked against earlier predictions. What was rejected, and the checks made, are recorded in `ai/`. Other members: add your own tools and use here.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
