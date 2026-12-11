# <Product name>: support inbox triage for an Indian digital bank

<One paragraph, three sentences at most. Who uses this, what it decides for every message, and what it saves the bank, in the client's money. Write it last, when you have the numbers.>

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Frozen-test runs at commit `7925890`, written by `client/accept.py test` (`results/final/*.json`, `results/test_runs.log`). The log marks them "dirty" only because Git still held the old Windows line endings of `data/frozen_test.csv` in its cache; every file was byte for byte as committed. There is no `v1-freeze` tag yet. The PyTorch model has not been run.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84 | 9 | 22.6% | 71.5% | Rs 59,593 | **Fail** (fraud, misroutes, cost) |
| TF-IDF plus logistic regression | 0 | 22 | 1.6% | 83.1% | Rs 2,560 | **Pass** (all five) |
| PyTorch model | | | | | | |

<One sentence: which system you recommend the bank ships, and the single number that decides it.>

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries
python client/build_data.py       # downloads and checks the data; builds the frozen test
python src/predict.py "my card was stolen"   # route one message with the saved model, no training
python src/keyword_router.py && python src/baseline.py && python src/sweep.py   # reproduce the keyword and baseline result files
python src/chart.py               # regenerate the threshold trade-off chart
python src/field_b.py             # score field sample B with the saved model
python src/final.py               # frozen-test predictions; score with client/accept.py test
```

Measured on a laptop on Thu 10 Dec, not yet on a 2-core Codespace: `predict.py` about 1 second, `keyword_router.py` under 1 second, `baseline.py` about 35 seconds (the DEC-014 setup, re-timed Fri 11 Dec), `sweep.py` and `chart.py` under 1 second each. Tests: `python -m pytest tests -q`.

## Architecture

<Replace this paragraph with your own diagram, as an image in `docs/` or a Mermaid block: every component from an incoming message to a queue or a person, the saved models, the settings file and the scorer. Then explain in two or three sentences how a message flows through it.>

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| <operating point for the baseline> | | `docs/DECISIONS.md` DEC-00n |
| <operating point for the neural model> | | |
| <the one change from the error sheet> | | |

**Stopping rule for the neural model:** <the rule, and the epoch where it stopped>.

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Both systems fail. Keyword router: 26 of 90 fraud missed, 11.5% misroutes, Rs 151,078 per 1,000. Baseline (DEC-014 setup): 3 of 90 fraud missed, 53.9% auto-routed, 6.7% misroutes, Rs 23,644 per 1,000; the first setting (DEC-007) missed 5 and cost Rs 35,911 | `results/field/a_keyword.json`, `results/field/a_baseline.json` |
| B | 43 messages written by people outside the team, labelled twice (agreement 30 of 43, 70%; Cohen's kappa 0.64) | Baseline (DEC-014 setup) fails four of five terms: 1 of 5 fraud missed, 0 of 5 out-of-scope auto-routed, 2 of 12 misroutes (16.7%), 27.9% auto-routed, Rs 57,023 per 1,000. Keyword router fails the same four terms: 2 of 5 fraud missed, 0 of 5 out-of-scope, 7 of 19 misroutes (36.8%), 44.2% auto-routed, Rs 106,233. Neural model not scored on B | `results/field/b_baseline.json`, `results/field/b_keyword.json` |

Field samples A and B both say the baseline's validation pass does not carry over to other people's wording. On B it hands 31 of 43 messages to a person, and its misroute rate among auto-routed messages is 16.7% against 1.32% on validation, more than double, so we do not claim the client's third claim (`docs/PRD.md`, evidence rule 3). B is small (12 auto-routed messages), so this is a warning rather than proof. B was scored once with the saved model and nothing was tuned on it.

The two labellers disagreed on 13 of the 43 messages; the final label matches the first labeller's (`label_1`) on all 13.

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

<Three or four sentences: which tools, for what, what you rejected, and where the chats are kept (`ai/`).>

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
