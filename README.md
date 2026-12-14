# TRIAGE: support inbox triage for an Indian digital bank

![Build 3](https://img.shields.io/badge/Build%203-IIT%20Gandhinagar%20PG%20Diploma-14171F) ![Frozen test](https://img.shields.io/badge/Frozen%20test-passes%20all%205%20terms-1E8E63) ![Cost per 1,000](https://img.shields.io/badge/Cost%20per%201%2C000-Rs%202%2C560-2440F0)

TRIAGE reads each message sent to the bank's support team and either routes it to one of seven queues or hands it to a person. It is for the bank's support operations team, which today reads every message at Rs 12,000 per 1,000. On the frozen test the TF-IDF baseline brought that to Rs 2,560 per 1,000, a saving of Rs 9,440, and passed all five of the bank's terms (`results/final/baseline.json`).

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

The keyword router and baseline were scored once each at the `v1-freeze` commit `7925890` (`results/final/*.json`, `results/test_runs.log`). The log marks both runs "dirty" because Git held old Windows line endings for `data/frozen_test.csv` in its cache; the file matched the committed bytes. The local `v1-freeze` tag points to `7925890`; remote tag publication could not be verified from this checkout. The selected neural ensemble was merged in PR #35 and scored afterward on validation and field samples A and B. It has no `v1-freeze` result.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84 | 9 | 22.6% | 71.5% | Rs 59,593 | **Fail** (fraud, misroutes, cost) |
| TF-IDF plus logistic regression | 0 | 22 | 1.6% | 83.1% | Rs 2,560 | **Pass** (all five) |
| Saved neural ensemble (merged after freeze) | Not scored | Not scored | Not scored | Not scored | Not scored | No `v1-freeze` result |

Among the two systems scored at `v1-freeze`, the TF-IDF baseline is stronger than the keyword router: it sent 0 of 240 fraud messages to a wrong queue against the router's 84 and passed all five frozen-test terms. The later neural ensemble is cheaper on validation and performs better on both field samples on several measures, but it also fails field-sample terms and has no frozen-test result.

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
python src/neural.py charts        # regenerate the neural loss curve
```

Reported timings: measured on a laptop on Thu 10 Dec; the DEC-014 baseline was re-timed Fri 11 Dec. `predict.py` about 1 second, `keyword_router.py` under 1 second, `baseline.py` about 35 seconds, and `sweep.py` and `chart.py` under 1 second each. A 2-core Codespace timing has not been recorded. To run the project's test suite, use `python -m pytest tests -q`.

## Architecture

![Animated diagram of the TRIAGE routing pipeline: a message is vectorized, classified into 77 intents, summed into 7 queues, and either sent to a queue or handed to a person, before being scored by client/accept.py](docs/architecture.svg)

<details>
<summary>Diagram source (Mermaid)</summary>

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

</details>

The model gives a probability for each of 77 intents, and these are added up into the seven queues. A message goes to its top queue only if that queue is confident enough and fraud has not been flagged elsewhere; otherwise a person reads it. The operating point is saved inside the model file, so `src/predict.py` needs no retraining.

### Neural model

The saved neural model averages two small PyTorch networks. Each predicts intents and queues from pooled word and character embeddings. Routing blends their scores with the existing TF-IDF checkpoint and applies the thresholds saved in the neural bundle.

| Model on validation | Fraud misroutes | OOS auto-routes | Misroutes among automated | Automation | Rs per 1,000 | Client terms |
|---|---:|---:|---:|---:|---:|---|
| Keyword router | 64/160 | 2/100 | 22.46% | 74.86% | 70,693.33 | Fail |
| Original TF-IDF baseline | 0/160 | 5/100 | 1.26% | 83.10% | 2,447.62 | Pass |
| Grid-pick TF-IDF baseline | 0/160 | 4/100 | 1.32% | 86.76% | 2,045.71 | Pass |
| Saved neural ensemble | 0/160 | 5/100 | 1.65% | 89.24% | 1,881.90 | Pass |

The routing results include all 2,100 validation messages. See the [neural scorer output](results/val/neural.json).

This command trains the selected architecture on the committed splits and writes the predictions, scores, and loss curve using the policy in `src/settings.py`.

```bash
python src/neural.py train
```

The [neural experiment record](context/Neural/README.md) contains the architecture comparisons, routing policies, and field results.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline: character 2 to 5 grams, C = 5, threshold 0.50, `to_human` 0.1 | Word 1 + character 2 to 5 grams: Rs 1,943 on validation but needs a second vectorizer. Word 1 to 2 + character 2 to 5, C = 80: Rs 1,659 but 16 of 90 fraud missed on field A. Balanced class weights: 9 to 13 of 90 fraud missed on field A | `docs/DECISIONS.md` DEC-014 |
| Neural ensemble with queue threshold 0.625, competing fraud review at 0.05 and OOS cutoff 0.01 | The earlier OOS cutoff of 0.04 automatically routed 10 of 100 OOS messages; the final cutoff reduced that to five. | [DEC-016](docs/DECISIONS.md#dec-016-select-the-queue-and-intent-ensemble-11-december-2026) |
| The one change from the error sheet: not made yet | The 24 baseline validation misroutes are listed in `docs/ERROR_SHEET.csv` and remain untagged. | `docs/ERROR_SHEET.csv`; `context/baseline/issues.md` N12 |

**Neural stopping rule.** Stop after five epochs without an inner-validation loss improvement of 0.001 or at 28 epochs. Both runs stopped at epoch 9. The full-training refits used four epochs for seed 42 and five for seed 43. See the [loss curve](results/val/neural/loss.png).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Keyword router fails three measured terms: 26 of 90 fraud missed, 11.5% misroutes, Rs 151,078 per 1,000. Baseline (DEC-014) fails four: 3 of 90 fraud missed, 53.9% automated, 6.7% misroutes, Rs 23,644; DEC-007 missed 5 and cost Rs 35,911. Neural ensemble passes fraud and cost but fails misroute rate and automation: 0 of 90 fraud missed, 17 of 244 automated messages misrouted (6.97%), 67.8% automated, Rs 5,755.56 | `results/field/a_keyword.json`, `results/field/a_baseline.json`, `results/field/a_neural.json` |
| B | 43 messages written by people outside the team, labelled twice (agreement 30 of 43, 70%; Cohen's kappa 0.64) | Baseline (DEC-014) and keyword router each fail four terms. Baseline: 1 of 5 fraud missed, 2 of 12 misroutes (16.7%), 27.9% automated, Rs 57,023. Keyword: 2 of 5 fraud missed, 7 of 19 misroutes (36.8%), 44.2% automated, Rs 106,233. Neural ensemble also fails four: 1 of 5 fraud missed, 0 of 5 OOS auto-routed, 2 of 16 misroutes (12.5%), 37.2% automated, Rs 55,906.98 | `results/field/b_baseline.json`, `results/field/b_keyword.json`, `results/field/b_neural.json` |

Field samples A and B both say the baseline's validation pass does not carry over to other people's wording. On B it hands 31 of 43 messages to a person, and its misroute rate among auto-routed messages is 16.7% against 1.32% on validation, more than double, so we do not claim the client's third claim (`docs/PRD.md`, evidence rule 3). B is small (12 auto-routed messages), so this is a warning rather than proof. B was scored once with the saved model and nothing was tuned on it.

The two labellers disagreed on 13 of the 43 messages; the final label matches the first labeller's (`label_1`) on all 13. The disagreements were settled by Kunal and Mohit, who reviewed Nitya's labels and agreed the final label.

The neural ensemble passed the Field A fraud and cost terms and failed automation and misroute rate. It misrouted zero fraud messages and made 17 errors across 244 automated routes. On field B it missed one of five fraud messages and failed misroute, automation, and cost terms. See the [neural field scorer outputs](results/field/a_neural.json) and [field B scorer output](results/field/b_neural.json).

Earlier neural Field B scores use the 40-message sample and are recorded in the [neural experiment record](context/Neural/README.md).

## Known limitations

- Fails on other wording: field sample A fails four of five terms (`results/field/a_baseline.json`) and so does field sample B (`results/field/b_baseline.json`).
- The baseline's three field A fraud misses are "freeze my account" messages; Banking77 has no such intent (`context/baseline/issues.md` C3). The neural ensemble has no field A fraud misses but fails the misroute and automation terms.
- On field sample B the baseline auto-routes only 12 of 43 messages, and none of its 5 fraud messages reaches FRAUD. The neural ensemble auto-routes 16 and also misses one of five fraud messages; both field B results fail four terms.
- Out-of-scope is measured on only 100 validation messages; 4 or 5 of 100 is weak evidence for the frozen test's 300.
- The baseline uses one split and one seed. Its setups within about Rs 100 per 1,000 are effectively tied.
- Field A was used to filter models in the grid (`src/grid.py`), so it is not an independent test of the grid's pick.
- No Indian context in training: 0 of 8,003 messages mention UPI, KYC, rupees, NEFT or IMPS; Hinglish is absent (`docs/PRD.md`).
- 19 training texts also appear in the frozen test, one with a conflicting label (`docs/DECISIONS.md` DEC-001).
- The grid baseline exceeds the bank's fraud rate on Field A: it misses 3 of 90, above the limit of 1 of 90 (`docs/DECISIONS.md` DEC-014).
- Validation cost alone cannot separate safe grid models from unsafe ones: all 72 Stage 1 models pass the bank's five validation terms, but only 19 hold Field A fraud misses to 5 of 90 or fewer, and only 6 to 3 of 90 or fewer; the single cheapest model (Rs 1,659) misses 16 of 90 (`results/val/grid/models.csv`).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Nitya | nitya-555 | Data and Evaluation Owner | Not recorded; no main video in this checkout |
| Rohit | rohitpandeyecon-del | Baseline and Operating-Point Owner | Not recorded; no main video in this checkout |
| Mohit | MohitPasupuleti | Neural Model Owner | Not recorded; no main video in this checkout |
| Kunal Pidiha | KunalwritesCode | Product and Field Owner | Not recorded; no main video in this checkout |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## How we used AI

Two AI sessions are recorded: the Baseline and Operating-Point Owner's Claude Code session (`ai/2026-12-11_rohit_claude.md`) and the Neural Model Owner's Codex session (`ai/2026-12-11_neural.md`). Other members' AI use is not recorded in this checkout.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
