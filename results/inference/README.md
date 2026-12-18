# Inference

Runs the two saved final models, baseline (`models/baseline.pkl`) and neural (`models/neural.pt`), without retraining. Each model produces its own output; they are never blended. The script is `src/inference.py`.

Run every command from the repository root.

## One message

```
# Both models, one line each
python src/inference.py "There's a payment on my card I don't recognise"

# Baseline only
python src/inference.py --model baseline "my card was stolen"

# Neural only
python src/inference.py --model neural "my card was stolen"
```

Output is one line per model: `model  queue  confidence`. A blank message goes to `HUMAN`.

## Example queries and their output

Real output from running both models. `HUMAN` means the model hands the message to a person. The confidence is the model's own score for the queue it chose.

```
$ python src/inference.py "There's a payment on my card I don't recognise"
baseline	FRAUD	confidence 0.96
neural	FRAUD	confidence 0.99

$ python src/inference.py "My card is about to expire, what should I do?"
baseline	CARDS	confidence 0.95
neural	CARDS	confidence 0.99

$ python src/inference.py "Why was I charged a fee on my transfer?"
baseline	CHARGES	confidence 1.00
neural	CHARGES	confidence 1.00

$ python src/inference.py "How do I top up my account with a bank transfer?"
baseline	TRANSFERS	confidence 0.98
neural	TRANSFERS	confidence 0.99

$ python src/inference.py "My account is locked after too many PIN attempts"
baseline	CARDS	confidence 0.90
neural	HUMAN	confidence 0.97

$ python src/inference.py "Where can I withdraw cash abroad?"
baseline	HUMAN	confidence 0.47
neural	HUMAN	confidence 0.53

$ python src/inference.py "What's the best pizza place in town?"
baseline	HUMAN	confidence 0.34
neural	HUMAN	confidence 0.19

$ python src/inference.py "asdfgh"
baseline	HUMAN	confidence 0.25
neural	HUMAN	confidence 0.34
```

The models can disagree. On the PIN-lock message the baseline picks CARDS, while the neural model hands it to a person (its account-lock guard). Off-topic and nonsense text goes to `HUMAN` in both.

## A CSV of messages (batch)

The input needs `id` and `text` columns.

```
# Both models
python src/inference.py --input data/frozen_test.csv --outdir results/inference

# Baseline only
python src/inference.py --model baseline --input data/frozen_test.csv --outdir results/inference

# Neural only
python src/inference.py --model neural --input data/frozen_test.csv --outdir results/inference
```

This writes `baseline.csv` and/or `neural.csv` to `--outdir` (default `results/inference`), with columns `id, queue, confidence`. Message text is never printed.

## Options

| Option | Meaning |
|---|---|
| `text` | One message, in quotes. Use this or `--input`, not both |
| `--input` | CSV with `id` and `text` columns |
| `--outdir` | Folder for batch outputs (default `results/inference`) |
| `--model` | `baseline`, `neural` or `both` (default `both`) |

## Score the outputs

`score` does not log. `test` appends to `results/test_runs.log`, so run it only for an official frozen-test run.

```
python client/accept.py score --gold data/frozen_test.csv --pred results/inference/baseline.csv
python client/accept.py score --gold data/frozen_test.csv --pred results/inference/neural.csv
```

## Frozen-test results (n = 3,380)

Both models pass all five of the bank's terms.

| Term | Limit | Baseline | Neural |
|---|---|---|---|
| Fraud auto-routed to a wrong queue | ≤ 4 of 240 | 0 | 2 |
| Out-of-scope auto-routed | ≤ 30 of 300 | 22 | 30 |
| Misroutes among auto-routed | ≤ 3% | 1.6% | 2.2% |
| Auto-routed share | ≥ 70% | 83.1% | 85.6% |
| Cost per 1,000 | below Rs 12,000 | Rs 2,560 | Rs 3,678 |
