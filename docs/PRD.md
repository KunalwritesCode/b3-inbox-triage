# Product requirements: support inbox triage for the bank

One page when filled. Cut words, never sections. Each section follows a letter of TRIAGE, the framework to think from the brief (our construction).

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Product and Field Owner | <two teammates, filled in the pull request> | v1, Tue 8 Dec | <#n> |

Figures marked (invented) come from the bank's teaching scenario, not from a real bank. Every validation number below is written by `client/accept.py`; the files named are produced by `src/keyword_router.py`, `src/baseline.py` and `src/sweep.py` and must be committed before this PRD is merged.

## T: Task. The problem in the client's money

Today a person reads every message in the support inbox: Rs 12 per message, so Rs 12,000 per 1,000 messages (invented), paid by the bank's support operation while customers wait. Our system takes one decision per message: send it to one of seven queues (FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH) or hand it to a person (HUMAN). A correct auto-route costs nothing; a wrong one costs Rs 40; a fraud message that waits in a non-fraud queue costs Rs 40 plus Rs 2,000 extra (invented).

**Users and their journey.** The customer writes in. The triage agent today reads everything; with the system they read only the messages it hands over. Queue agents work the six ordinary queues and re-route what arrives wrongly. The fraud desk freezes cards within minutes. The operations lead owns the cost per 1,000 messages and signs off the five terms.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Empty or not readable?}
  B -- yes --> H[HUMAN: triage agent reads it]
  B -- no --> C{Fraud signal strong enough?}
  C -- yes --> F[FRAUD queue: fraud desk freezes the card]
  C -- no --> D{Top queue sure enough?}
  D -- no --> H
  D -- yes --> Q[One of six ordinary queues: queue agent]
  Q --> M{Wrong queue?}
  M -- yes --> R[Agent re-routes: Rs 40]
  M -- no --> Z[Resolved, no extra cost]
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| A fraud message routed to a non-fraud queue | The customer, whose card stays live while the message waits | Rs 40 + Rs 2,000 = Rs 2,040 (`client/accept.py` counts it as a misroute and as a missed fraud) | The money actually stolen in the wait, complaints, regulator and trust damage |
| A misroute between two ordinary queues | The customer waits longer; a queue agent re-routes | Rs 40 | The length of the extra wait |
| An out-of-scope message auto-routed | A queue agent reads something that is not banking | Rs 40 (the scorer counts it as a misroute) | The customer's real question is never answered |
| A clear banking message handed to a person | The triage agent does work the system should have done | Rs 12 | A slower reply, and the saving the bank bought the system for |

Reading the cost model: handing over (Rs 12) beats auto-routing (Rs 40 if wrong) whenever the system is more than 30% likely to be wrong (12 / 40). Where the wrong answer could be fraud (Rs 2,040), the system should hand over unless it is almost certain: the break-even is about 0.6% (12 / 2,040). This is our arithmetic from the scorer's constants, and it is why the fraud rule exists.

## I: Inputs. What you have and what you lack

- **What the data is.** Banking77 (10,003 customer messages, 77 intents, mapped to the seven queues; CC BY 4.0) for training and validation, CLINC150 for out-of-scope messages, and a frozen test of 3,380 messages (240 fraud, 300 out-of-scope). Source: `docs/DATA_AUDIT.md`.
- **Its biggest weakness for an Indian bank.** The training split has no Indian context: 0 of 8,003 messages mention UPI, KYC, rupees, INR, Aadhaar, Paytm, NEFT or IMPS, and 153 mention pounds, euros or dollars (counted from `data/splits/train.csv`). Hinglish is absent.
- **How field sample B tests it.** 40 messages written by people outside the team in their own words, labelled twice, with the labeller agreement reported by `client/accept.py agree`. A result that would worry us: misroutes among auto-routed messages on B more than double the validation rate.
- **A gap in our own validation.** `data/splits/val.csv` has 2,000 messages and none are out-of-scope, so the out-of-scope term cannot be measured and the threshold is tuned without it. The frozen test is 8.9% out-of-scope (300 of 3,380); a validation set with the 100 messages in `data/oos_val.csv` is 4.8%. See the risk table.

## Scope and non-goals

- In scope: English messages; one decision per message (a queue or HUMAN); a command that routes one message with a saved model; pass or fail against the five terms; written limitations.
- Not in scope this week: replying to customers; changing the bank's queue map (a change request never changes our scores); live Freshdesk integration; Hinglish or other languages as a supported feature (we only measure them in field sample B); voice, images or attachments; tuning on the frozen test.

## Success measures linked to the client terms

| Client term | How we measure it | Our target on validation, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue (limit 4 of 240, 1.7%) | `client/accept.py score` | at most 1 of 160 (0.6%) | `results/val/baseline.json` |
| Out-of-scope messages auto-routed (limit 30 of 300, 10%) | same, on validation including `oos_val.csv` | at most 7 of 100 | same |
| Misroutes among auto-routed (limit 3%) | same | at most 2% | same |
| Messages auto-routed (at least 70%) | same | at least 75% | same |
| Cost per 1,000 messages (below Rs 12,000) | same | at most Rs 6,000 | same |

Why stricter than the limits: the limits are judged once on a frozen test with a different mix (8.9% out-of-scope against 4.8% in validation) and 240 fraud messages instead of 160; a threshold tuned on validation does worse on new data, and a pass by a hair could be luck. These targets are our proposal; the team confirms them in the pull request.

## A: Alternatives. Eliminated one at a time, with a number

All numbers are on validation including the 100 out-of-scope messages (2,100 messages), at the operating point named. They reproduce from commit 544836c of the baseline branch with `python src/keyword_router.py`, `python src/baseline.py run` and `python src/sweep.py`.

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Send everything to a person | Today's process | No wrong calls | Nothing is automated | 0% auto-routed; cost is exactly Rs 12,000 per 1,000, and the term says below | Eliminated, 8 Dec |
| The bank's keyword router | `client/keyword_rules.csv`, first match wins | 74.9% auto-routed; 2 of 100 out-of-scope auto-routed | It fails the fraud and misroute terms | 64 of 160 fraud messages auto-routed to a wrong queue; Rs 70,693 per 1,000 (`results/val/keyword.json`) | Eliminated, 8 Dec |
| TF-IDF plus logistic regression | `src/baseline.py` | At threshold 0.55 with the fraud rule `to_fraud` at 0.3: 0 of 160 fraud missed, 5 of 100 out-of-scope auto-routed, 1.3% misroutes, 83.1% auto-routed | Needs a threshold; 33 of 84 swept operating points pass all five terms | Rs 2,448 per 1,000 (`results/val/baseline_sweep.csv`) | Kept as candidate, 8 Dec |
| PyTorch classifier | `src/neural.py`, Wed 9 Dec | Not yet measured | Not yet measured | Decided against the baseline on Wed at its own threshold | Open |

## G: Guardrails. When the system refuses and hands over

| Condition | What happens | The test that proves it |
|---|---|---|
| Empty or whitespace-only message | HUMAN | `route()` in `src/keyword_router.py` already does this; `src/test_predict.py` (Thu) covers the saved-model command |
| A message that is not about banking | HUMAN, because the top queue falls below the threshold | out-of-scope rows in `data/oos_val.csv`: 5 of 100 slip through at the candidate point, so this guardrail is not yet strong enough to promise |
| Top queue probability below the threshold | HUMAN | `src/sweep.py` rows: every threshold is scored by the client's scorer |
| Fraud probability at or above the fraud rule's minimum | FRAUD queue, never a non-fraud queue | `fraud_missed` in the sweep table; 0 of 160 at the candidate point |
| Nonsense such as `asdfgh` | HUMAN | `src/test_predict.py` (Thu); not yet written |
| Saved model missing | The command stops with a message and never guesses | `src/test_predict.py` (Thu); not yet written |

## E: Evidence that would change the decision

1. **Fraud.** If, at the chosen operating point, more than 2 of 160 validation fraud messages go to a non-fraud queue, or more than 3% of the 90 fraud messages in field sample A do, we refuse to ship that operating point. Client term: fraud auto-routed to a wrong queue. Sets: validation and `data/field_a.csv`.
2. **Out-of-scope.** If more than 10% of out-of-scope messages are auto-routed on validation with `oos_val.csv` included, we refuse to ship it. Client term: out-of-scope auto-routed.
3. **Real writing.** If misroutes among auto-routed messages on field sample B are more than double the validation rate, we do not claim the third client claim and we write it as a limitation. With 40 messages this is a warning, not proof.

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Validation has no out-of-scope messages and the split is meant to freeze after Tue 8 Dec, 23:59 IST | High | High: the threshold is tuned without the out-of-scope term | Add `data/oos_val.csv` to `data/splits/val.csv` tonight, record it in `docs/DECISIONS.md`, rerun `src/baseline.py` and `src/sweep.py` | Data and Evaluation Owner |
| `main` still holds the starter, and the daily PM check reads `main` | High | Medium: the PM reports nothing done | Reviewed pull request from `dev` into `main` | Whole team |
| No commits yet on the neural branch with the Wed 9 Dec gate near | High | High | Neural owner pushes the tokenizer and a first loss log tomorrow morning | Neural Model Owner |
| Field sample B not collected, and labelling needs two people | Medium | High: it feeds the third client claim | Brief writers tonight, 40 messages by Wed noon, `label_1` and `label_2` by Wed evening | Product and Field Owner |
| Commits are uneven, so some members may have no merged reviewed pull request | Medium | Medium: marks are individual | Every member opens and reviews at least one pull request before the gate | Whole team |
| 19 training texts also appear in the frozen test | Known | Low: it can flatter the frozen result | Report it as a limitation, as `docs/DECISIONS.md` DEC-001 does | Data and Evaluation Owner |
