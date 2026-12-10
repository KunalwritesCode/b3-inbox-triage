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
<command>                         # route one message with the saved model, no training
<command>                         # reproduce every result file from scratch
<command>                         # regenerate the threshold trade-off chart
```

<State how long each command takes on a 2-core Codespace. A stranger should be able to clone and run this in under five minutes.>

### Mean-embedding neural model with OOS handling (DEC-013)

The default is the OOS-aware mean model. It learns the 77 banking intents plus one explicit `out_of_scope` class using the existing 8,003 banking training messages and the 100 designated `data/oos_train.csv` messages. These OOS messages have no normalised overlap with training banking messages or validation. The input tokenizer, hidden architecture, Adam settings, batch size and stopping rule are unchanged. No source datasets or client maps were edited; no LSTM or conformal layer was added.

```bash
source .venv/bin/activate
python src/neural.py train --mode banking      # cold-start reproduction: create the control first
python src/neural.py train                     # selected OOS-aware mode; uses preserved control score
python src/neural.py predict --text "where do black holes come from"
python src/neural.py predict --text "My card was stolen"
python src/neural.py plot
python src/neural.py plot --show                # optional desktop windows
python src/neural.py predict --mode banking --text "where do black holes come from"  # preserved 77-class control
python client/accept.py score --gold data/splits/val.csv --pred results/val/neural/mean_oos/predictions.csv --out results/val/neural/mean_oos/score.json
python -m pytest tests/test_neural.py -q
```

`--mode oos` explicitly selects the new mode; `--mode banking` selects the control. `NEURAL_USE_OOS` in settings chooses the default. An explicit train command retrains only the chosen mode; prediction and plotting never train. A random 100-message memorisation diagnostic is followed by fresh full-training weights and optimiser state.

- Selected weights and full inference settings: `models/neural/mean_oos.pt`; readable vocabulary: `models/neural/vocab_oos.json`.
- Current loss/accuracy, gradient figures and run settings: `results/neural/mean_oos/{loss.csv,loss.png,gradient_norms.png,run.json}`.
- Current routing evidence and all 126 alternatives: `results/val/neural/mean_oos/{probabilities.csv,predictions.csv,sweep.csv,score.json}`.
- Before/after evidence and all 100 OOS validation messages: `results/neural/mean_oos/comparison.json` and `oos_review.csv`.
- The unchanged 77-class control remains at `models/neural/mean.pt`, `results/neural/mean/` and `results/val/neural/mean/`. The original cost-only 78-class candidate is retained in `cost_only_` files for transparency.

The first cost-only OOS policy eliminated the fraud miss but still auto-routed 10 OOS messages. The OOS-targeted policy selection filters for fewer OOS auto-routes, no worse fraud misses and no higher cost than the reference, while requiring all five client terms. This refinement was made after inspecting the first validation sweep and is disclosed in DEC-013. The selected policy retains the control's 0.95 threshold and no fraud override: OOS auto-routing falls from 10 to 6, fraud misses from 1 to 0, and cost from Rs 4,171.43 to Rs 3,474.29 per 1,000. Automation falls from 75.71% to 72.95% but remains above 70%.

Training is CPU-only and measured on this Mac; Codespaces execution has not been tested. No field or frozen-test score is claimed. Historical LSTM/conformal experiments remain under `results/archive/` and are not active models. Empty, all-unknown or punctuation-only inputs defer, but the model still misroutes some OOS messages and is not a universal banking detector.

## Architecture

The default neural component is a shallow feedforward text classifier with learned word embeddings and explicit OOS training. Lowercase text is split by the existing NLTK TreebankWordTokenizer. Its 2,747-entry vocabulary comes only from the 8,103 permitted training messages. Right-padding gives a maximum of 96 tokens; no training messages were truncated in the measured run.

| Step | Operation | Output for a batch of 64 | Learned parameters |
|---|---|---|---:|
| Input | Token IDs | 64 x 96 | 0 |
| Representation | Embedding: 2,747 entries, 100 dimensions | 64 x 96 x 100 | 274,700 |
| Message vector | Mean excluding PAD, retaining zero UNK in denominator | 64 x 100 | 0 |
| Hidden dense layer | Linear: 100 to 64, then ReLU | 64 x 64 | 6,464 |
| Regularisation | Dropout: 0.3 during training | 64 x 64 | 0 |
| Output dense layer | Linear: 64 to 78 logits | 64 x 78 | 5,070 |
| Inference | Softmax: 77 banking intents plus OOS | 64 x 78 | 0 |
| Aggregation | Official banking map plus separate OOS probability | 64 x 8 probabilities | 0 |
| Routing | Seven queues or HUMAN; OOS is never an output queue | One decision/message | 0 |

There are **three parameterised blocks**, **one dense hidden layer**, and **286,234 nominal parameters**. Pooling, ReLU, dropout and softmax add no learned weights. Cross-entropy takes raw logits. Inference sums the 77 banking intent probabilities into seven queues and keeps the OOS probability separately; those seven queues plus OOS sum to one. Do not renormalise banking probabilities after discarding OOS: that would make the model appear confident about banking again.

If OOS is more probable than every banking queue, defer to HUMAN. Otherwise apply the selected queue threshold/fraud policy and input guard. This includes requests outside the supported intent set, which can include unsupported banking services, not just non-banking topics. No keyword rules were derived from validation errors.

### Why no LSTM

The initial matched 30-epoch comparison (DEC-010) gave mean loss 0.5531 / intent accuracy 85.10%, versus LSTM 0.7108 / 81.80%. Mean had nine passing routing points; LSTM had none and failed automation at its fallback point. Recurrent complexity did not show a benefit in that experiment, so we kept the smaller model. This does not prove a tuned LSTM could never win or that it suffered vanishing gradients. Mean pooling discards order and can mishandle negation scope, ordering and multiple requests.

### Notebook concepts and model selection

`tokenize`, `build_vocab`, `encode_texts`, `make_loader` and `prepare_data` create the tensors. `InboxNetwork.forward` implements embedding, pooling and dense operations. `train_one_epoch` clears gradients, computes cross-entropy, calls `backward()` and takes an Adam step on each batch of 64. `evaluate` uses eval/no-grad mode; `fit` logs losses/gradient norms and restores the best validation checkpoint. Dropout 0.3 and weight decay 1e-5 regularise the model. Learning rate is 0.001, seed 42, maximum 60 epochs, patience three and min_delta 0.001. The 8,103 training rows give 127 minibatch updates per epoch, including the final batch of 39 messages.

The 78-class model selects its checkpoint using cross-entropy on all 2,100 validation messages; the reference 77-class loss uses only 2,000 banking rows, so their raw losses are not directly comparable. Banking intent accuracy uses the same 2,000 rows for both models. The OOS model stopped at epoch 37, restoring epoch 34: validation loss 0.6459, banking intent accuracy 86.45%. These are development results, not a global minimum or independent test score.

The 126-point routing sweep is scored by the client. For the OOS experiment, select the cheapest passing point that also improves OOS auto-routing and does not worsen fraud misses or cost relative to the control. If none does, do not promote it. The selected policy is threshold 0.95, no fraud override. The cheaper cost-only point used a FRAUD override and leaked four more OOS messages; retaining no override costs Rs 68.57 more per 1,000 but better meets this experiment's OOS objective. This extra validation selection is documented rather than presented as an untouched check.

| Validation term | Old neural | Selected OOS neural | Limit |
|---|---:|---:|---|
| Fraud misrouted | 1/160 | 0/160 | At most 2/160 |
| OOS auto-routed | 10/100 | 6/100 | At most 10/100 |
| Misroutes among automated decisions | 16/1,590 (1.01%) | 12/1,532 (0.78%) | At most 3% |
| Automation | 75.71% | 72.95% | At least 70% |
| Cost/1,000 | Rs 4,171.43 | Rs 3,474.29 | Below Rs 12,000 |

All five terms pass, with a real trade-off: 58 more human handovers. The original baseline (Rs 2,447.62) and verified grid candidate (Rs 2,045.71) are still cheaper. Unit tests, validation acceptance and frozen-test acceptance are different checks. No new field/frozen score or universal OOS guarantee is claimed; only 100 OOS training examples and one validation split/seed were used.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| <operating point for the baseline> | | `docs/DECISIONS.md` DEC-00n |
| <operating point for the neural model> | | |
| <the one change from the error sheet> | | |

**Stopping rule for the neural model:**
- **Rule fixed before the current experiment:** monitor cross-entropy on the 2,100 banking-plus-OOS validation messages in default OOS mode (2,000 banking rows in control mode); stop after three epochs without an improvement of at least 0.001 relative to the last significant improvement, or after 60 epochs. Independently restore the checkpoint with the lowest observed validation loss.
- **Actual outcomes:** see `results/neural/mean_oos/run.json`, loss CSV and plots (DEC-013). Default OOS-mode loss includes OOS rows; banking intent accuracy excludes them; routing metrics include all validation messages.

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | | `results/field/` |
| B | <n> messages written by people outside the team; labeller agreement <x>% (kappa <y>) | | `results/field/` |

<Two sentences: what the field samples say about the client's third claim.>

## Known limitations

- <Each limitation in one line, with the evidence or the reason you could not test it.>

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| | | Data and Evaluation Owner | |
| | | Baseline and Operating-Point Owner | |
| | | Neural Model Owner | |
| | | Product and Field Owner | |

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
