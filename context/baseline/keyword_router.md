# The keyword router: what it is, how it works and how it scores

The keyword router is the bank's current way of triaging its support inbox, rebuilt in `src/keyword_router.py`. It is the **reference system**: every model in this repo has to beat it on the bank's terms. This page explains everything about it in one read: the rules, the code, how it is scored, the full calculations, and what the numbers mean.

Historical analysis, state as of Wed 9 Dec 2026. Its detailed breakdown covers validation and field sample A only. The current script also scores field B; the router has frozen-test results at commit `7925890`. See `context/final_metrics.md` and the root README for the current result summary.

---

## 1. Where it fits

The bank (an invented Indian digital bank, for teaching) gets about 40,000 support messages a week. Each must go to one of seven queues, or to a person (`HUMAN`) who reads it and routes it by hand.

| Queue | What belongs there |
|---|---|
| FRAUD | Lost or stolen card or phone, compromised card, payments, withdrawals or direct debits the customer does not recognise |
| CARDS | Delivery, activation, PIN, card not working, virtual cards, Apple Pay and Google Pay, limits |
| CHARGES | Fees, refunds, pending or reverted payments, exchange rates, charged twice |
| TRANSFERS | Sending and receiving money, beneficiaries, failed or pending transfers |
| TOPUPS | Adding money to the card, top-up limits, failed top-ups |
| ACCOUNT | Identity checks, personal details, passcode, closing the account |
| CASH | ATMs and cash withdrawals |

Today the bank routes with fixed keyword rules, and agents fix the mistakes by hand. Our job is a system that beats this on the bank's five terms (section 5). Following the brief's PROVE loop, the **R (Reference first)** step is to measure the router before building anything. That is what this file covers.

The router also answers the client's first unchecked claim: *"Our agents say about one message in five lands in the wrong queue."*

---

## 2. The rules

The rules live in `client/keyword_rules.csv`, supplied by the bank. That file is **never edited**: everything in `client/` is the client's and is used as supplied. It has three columns: `order`, `queue`, `pattern`. Each pattern is a regular expression, and `|` means "or".

```
order  queue      pattern
1      FRAUD      \bstolen\b|\bfraud|don'?t recogni[sz]e|not recogni[sz]e|didn'?t make|unauthori[sz]ed|\bhacked\b|lost my (card|phone)|compromised
2      CASH       \batm\b|\bcash\b|withdraw
3      TOPUPS     top[ -]?up|topping
4      TRANSFERS  transfer|beneficiary|sent money|send money|receiv
5      CHARGES    \bfees?\b|charged?\b|exchange rate|refund|twice
6      ACCOUNT    verif|identity|passcode|close my account|personal details|\baddress\b
7      CARDS      \bcard\b|\bpin\b|contactless|apple pay|google pay|virtual|visa|mastercard
```

How to read the regex pieces:

| Piece | Meaning | Matches | Does not match |
|---|---|---|---|
| `\b` | word boundary | `\batm\b` matches "the ATM" | "atmosphere" |
| `?` | the character before is optional | `don'?t` matches "don't" and "dont" | |
| `[sz]` | either character | `recogni[sz]e` matches "recognise" and "recognize" | |
| `(card\|phone)` | either word | `lost my (card\|phone)` matches "lost my phone" | "my card is lost" |
| no `\b` | matches inside words | `receiv` matches "receive", "received", "receiving" | |

**The rules apply in order and the first match wins.** FRAUD is first because the bank treats it as most urgent. CARDS is last because "card" appears in almost every message about this bank's product, a prepaid travel card. A message that matches no rule goes to `HUMAN`.

---

## 3. The code, `src/keyword_router.py`, block by block

Run it from the repository root:

```
python src/keyword_router.py      # about 2 seconds, no training
```

Settings are read from `src/settings.py`: file paths, the list of queues, and `KEYWORD_IGNORE_CASE = True`.

### Block 1: load the rules in order

```python
rules = pd.read_csv(settings.KEYWORD_RULES)
rules = rules.sort_values('order')
print(rules)

flags = 0
if settings.KEYWORD_IGNORE_CASE:
    flags = re.IGNORECASE
```

Sorting by `order` enforces the bank's priority even if the file's rows were ever reordered. The rules are printed so every run's log shows exactly which rules were used. `flags` makes matching ignore case (see section 8 for why).

### Block 2: route one message

```python
def route_message(text):
    for i in range(len(rules)):
        if re.search(rules['pattern'].iloc[i], text, flags):
            return rules['queue'].iloc[i]
    return 'HUMAN'
```

1. Take rule 1 and search for its pattern **anywhere** in the message (`re.search`, not a match from the start).
2. If it is found, return that rule's queue and stop: later rules are never checked.
3. Otherwise try rule 2, and so on to rule 7.
4. If no rule matched, return `HUMAN`.

The function is checked on two messages before it is used:

| Message | Result | Why |
|---|---|---|
| "There's a payment on my card I don't recognise." | FRAUD | rule 1 matches "don't recognise" |
| "Will it rain in Goa this weekend?" | HUMAN | no rule matches |

Two more examples show how **order** decides the outcome:

| Message | Result | Why |
|---|---|---|
| "I lost my card at the ATM" | FRAUD | rule 1 ("lost my card") is checked before rule 2 ("atm"). Correct. |
| "Why was I charged for a card transfer?" | TRANSFERS | rule 4 ("transfer") is checked before rule 5 ("charged"), so a fee question lands in TRANSFERS |

### Block 3: route the evaluation sets (at the time: validation and field A)

`.apply(route_message)` runs the function on every message's `text`, storing the result in a new column `pred`:

- **validation**, `data/splits/val.csv`: 2,100 messages;
- **field sample A**, `data/field_a.csv`: 360 messages written by other people.

Field B scoring was added later; the current script also routes `data/field_b.csv`.

The router has nothing to train, so it does not use `data/splits/train.csv`.

### Block 4: write predictions in the scorer's format

The scorer accepts a CSV with exactly the columns `id, queue`, where `queue` is one of the seven queues or `HUMAN`. The script keeps `id` and `pred`, renames `pred` to `queue`, and writes:

- `results/val/keyword.csv`
- `results/field/a_keyword.csv`
- `results/field/b_keyword.csv` (added later)

### Block 5: score with the client's script

```python
subprocess.run([sys.executable, "client/accept.py", "score",
                "--gold", settings.VAL,
                "--pred", f"{settings.VAL_RESULTS}/keyword.csv",
                "--out", f"{settings.VAL_RESULTS}/keyword.json"], check=True)
```

This runs the bank's scorer exactly as a person would type it at the command line. The scorer compares each prediction with the true queue, prints the terms table and saves the numbers as JSON, together with the current git commit. `check=True` stops the script if the scorer refuses the file, for example because of a missing id. The current script also scores field sample B into `results/field/b_keyword.json`.

**The JSON files are the evidence.** Any number quoted in the README or the decision log must come from them.

### Block 6: the client's first claim

```python
auto = val[val['pred'] != 'HUMAN'].copy()
auto['is_misrouted'] = (auto['pred'] != auto['queue']).astype(int)
```

The script keeps only messages the router auto-routed, flags the ones that went to the wrong queue, and prints the share: **22.5%**.

---

## 4. The validation set it is scored on

`data/splits/val.csv` holds 2,100 messages:

| Gold queue | Messages |
|---|---|
| CHARGES | 512 |
| CARDS | 478 |
| TRANSFERS | 282 |
| TOPUPS | 237 |
| ACCOUNT | 202 |
| FRAUD | 160 |
| CASH | 129 |
| OUT_OF_SCOPE | 100 |
| **Total** | **2,100** |

- 2,000 messages come from Banking77 (real-style bank messages, 77 intents mapped to queues by the bank).
- 100 are **out of scope**, from CLINC150: chit-chat or questions about other services. `OUT_OF_SCOPE` appears only in gold labels. A system should send these to `HUMAN`, and auto-routing one to any queue counts as a misroute.

---

## 5. How the bank scores a system

The scorer, `client/accept.py`, counts four things:

- **n**: all messages (2,100).
- **h**: messages handed to a person (prediction `HUMAN`).
- **m**: misroutes, meaning messages auto-routed to a queue that is not their gold queue (an out-of-scope message auto-routed anywhere counts).
- **f**: fraud messages auto-routed to a non-fraud queue. Sending fraud to `HUMAN` is safe; sending it to CARDS or CASH is not, because only the fraud desk can freeze a card.

**Cost per 1,000 messages = (40 m + 12 h + 2,000 f) / n × 1,000**

| Cost | Rs | Meaning |
|---|---|---|
| per misroute | 40 | an agent finds the message in the wrong queue and moves it |
| per message handed to a person | 12 | a person reads it and routes it |
| extra per fraud message in a wrong queue | 2,000 | the card stays live while fraud waits (on top of the Rs 40) |

The five terms are judged officially on the frozen test (3,380 messages, 240 fraud, 300 out of scope). On validation the scorer scales the two count limits to the set's size: **at most 2 of 160** fraud and **at most 10 of 100** out of scope.

| Term | Limit |
|---|---|
| Fraud messages auto-routed to a wrong queue | at most 4 of 240 (2 of 160 on validation) |
| Out-of-scope messages auto-routed | at most 30 of 300 (10 of 100 on validation) |
| Misroutes among auto-routed messages | at most 3% |
| Messages auto-routed | at least 70% |
| Cost per 1,000 messages | below Rs 12,000 (today's cost of a person reading every message) |

---

## 6. Results on validation, with the full calculation

### The terms table

| Term | Result | Limit | Verdict |
|---|---|---|---|
| Fraud auto-routed to a wrong queue | 64 of 160 | at most 2 of 160 | **FAIL** |
| Out of scope auto-routed | 2 of 100 | at most 10 of 100 | PASS |
| Misroutes among auto-routed | 353 of 1,572 (22.5%) | at most 3% | **FAIL** |
| Messages auto-routed | 1,572 of 2,100 (74.9%) | at least 70% | PASS |
| Cost per 1,000 messages | Rs 70,693 | below Rs 12,000 | **FAIL** |

**Three of five terms fail.**

### The cost, step by step

| Part | Count | × Rs | = Rs |
|---|---|---|---|
| Misroutes (m) | 353 | 40 | 14,120 |
| Handed to a person (h) | 528 | 12 | 6,336 |
| Fraud in a wrong queue (f) | 64 | 2,000 | 128,000 |
| **Total for 2,100 messages** | | | **148,456** |

**148,456 / 2,100 × 1,000 = Rs 70,693 per 1,000 messages.**

That is almost six times what the bank pays today (Rs 12,000). **86% of the cost (Rs 128,000) comes from the 64 fraud messages** left in queues that cannot freeze a card.

### Where every message went

Rows are the true queue; columns are where the router sent it. The diagonal is correct.

| True ↓ / Sent → | ACCOUNT | CARDS | CASH | CHARGES | FRAUD | TOPUPS | TRANSFERS | HUMAN | Total |
|---|---|---|---|---|---|---|---|---|---|
| ACCOUNT | **91** | 10 | 1 | 0 | 1 | 0 | 2 | 97 | 202 |
| CARDS | 1 | **357** | 7 | 6 | 0 | 22 | 19 | 66 | 478 |
| CASH | 0 | 7 | **109** | 2 | 0 | 0 | 3 | 8 | 129 |
| CHARGES | 0 | 37 | 56 | **231** | 0 | 16 | 54 | 118 | 512 |
| FRAUD | 0 | 21 | 28 | 13 | **59** | 0 | 2 | 37 | 160 |
| OUT_OF_SCOPE | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 98 | 100 |
| TOPUPS | 1 | 7 | 20 | 1 | 0 | **165** | 5 | 38 | 237 |
| TRANSFERS | 0 | 3 | 3 | 1 | 0 | 2 | **207** | 66 | 282 |
| **Total** | 93 | 443 | 225 | 254 | 60 | 205 | 292 | 528 | 2,100 |

Misroutes by true queue: CHARGES 163, FRAUD 64, CARDS 55, TOPUPS 34, ACCOUNT 14, CASH 12, TRANSFERS 9, OUT_OF_SCOPE 2. **Total 353.**

### How reliable each rule is when it fires

"Right" means the message really belonged to the queue the rule sent it to.

| Rule (queue) | Messages sent | Right | Share right |
|---|---|---|---|
| 1 FRAUD | 60 | 59 | 98.3% |
| 6 ACCOUNT | 93 | 91 | 97.8% |
| 5 CHARGES | 254 | 231 | 90.9% |
| 7 CARDS | 443 | 357 | 80.6% |
| 3 TOPUPS | 205 | 165 | 80.5% |
| 4 TRANSFERS | 292 | 207 | 70.9% |
| 2 CASH | 225 | 109 | **48.4%** |

The FRAUD rule is almost always right when it fires, but it fires for only 59 of the 160 fraud messages. The CASH rule is wrong more often than it is right. It sits second, so it catches any fraud or charges message that mentions "cash" or "withdraw" before the right rule is reached.

---

## 7. Why it fails: the three patterns behind most errors

### a. Fraud described in words the rule does not list (64 missed)

Of the 160 fraud messages, 59 went to FRAUD, 37 to a person (safe) and **64 to a wrong queue**: 28 to CASH, 21 to CARDS, 13 to CHARGES and 2 to TRANSFERS.

| Fraud intent | Messages | To FRAUD | To a person | To a wrong queue |
|---|---|---|---|---|
| cash_withdrawal_not_recognised | 41 | 7 | 4 | **30** |
| direct_debit_payment_not_recognised | 41 | 13 | 16 | 12 |
| card_payment_not_recognised | 26 | 9 | 9 | 8 |
| compromised_card | 16 | 9 | 0 | 7 |
| lost_or_stolen_card | 12 | 6 | 0 | 6 |
| lost_or_stolen_phone | 24 | 15 | 8 | 1 |

Customers rarely use the rule's exact phrases:

- *"I got a notice from my app that I withdrew cash but I don't remember doing so."* → CASH. "don't remember" is not in the FRAUD rule, so "cash" (rule 2) wins.
- *"Why do I see a random withdrawal in my app?"* → CASH.
- *"Someone stole my card!"* → CARDS. The rule has `\bstolen\b`, not "stole".
- *"My card is lost! Please help me!"* → CARDS. The rule has "lost my card", not "card is lost".

### b. Rule order sends charges questions elsewhere (163 CHARGES misroutes)

CHARGES is rule 5, so rules 2 to 4 get first look at every charges message:

- *"The exchange rate is incorrect for my cash withdrawal transaction."* → CASH (rule 2, "cash").
- *"What exchange rate will I receive?"* → TRANSFERS. Rule 4's `receiv` matches "receive" before rule 5's "exchange rate" is checked.
- *"Will I be charged a fee for a SEPA transfer?"* → TRANSFERS (rule 4, "transfer").
- *"Card payment still pending."* → CARDS. Pending payments belong to CHARGES, but no CHARGES keyword is present and "card" matches rule 7.

### c. No keyword at all (528 handed to a person)

430 in-scope messages match nothing and go to a person, for example *"How much are the rates of exchange?"* or *"The rate applied to my purchase in a foreign currency was wrong."* These cost Rs 12 each but are safe. The other 98 are out-of-scope messages, which are correctly handed over.

### Out of scope: the one term it passes

98 of 100 out-of-scope messages match no rule and go to a person. The two that leak:

- *"how long will it take me to pay off my card if i pay an extra $50 a month over the minimum"* → CARDS ("card").
- *"what is the purpose or benefit of a cash advance"* → CASH ("cash").

It passes this term because it rarely matches anything unfamiliar, not because it recognises out-of-scope messages.

---

## 8. Our one interpretation: matching ignores case

The bank's patterns are all lower case, and `client/` does not say whether case matters. We match **ignoring case** (`KEYWORD_IGNORE_CASE = True` in `src/settings.py`), so "ATM" and "Card" at the start of a sentence still match. For comparison, case-sensitive matching on the same validation set gives:

| | Ignore case (used) | Case-sensitive |
|---|---|---|
| Auto-routed | 1,572 (74.9%) | 1,481 (70.5%) |
| Misroutes | 353 (22.5%) | 349 (23.6%) |
| Fraud in a wrong queue | 64 | 63 |
| Out of scope auto-routed | 2 | 2 |
| Handed to a person | 528 | 619 |
| Cost per 1,000 | Rs 70,693 | Rs 70,186 |

The verdict is the same either way: the same three terms fail and the misroute rate is about one in five. This choice should be recorded in `docs/DECISIONS.md`.

---

## 9. Field sample A: other people's wording

`data/field_a.csv` holds 360 CLINC150 test messages from 12 banking and card intents, mapped to the bank's queues by `client/field_a_map.csv`. 90 of them are fraud. Nothing was tuned on it, and it has no out-of-scope messages.

| Term | Result | Limit (scaled) | Verdict |
|---|---|---|---|
| Fraud auto-routed to a wrong queue | 26 of 90 | at most 1 of 90 | **FAIL** |
| Out of scope auto-routed | 0 of 0 | | n/a |
| Misroutes among auto-routed | 30 of 261 (11.5%) | at most 3% | **FAIL** |
| Messages auto-routed | 261 of 360 (72.5%) | at least 70% | PASS |
| Cost per 1,000 messages | Rs 151,078 | below Rs 12,000 | **FAIL** |

**Cost:** (40 × 30 + 12 × 99 + 2,000 × 26) / 360 × 1,000 = (1,200 + 1,188 + 52,000) / 360 × 1,000 = **Rs 151,078**.

Where the 90 fraud messages went:

| Field A intent (mapped to FRAUD) | To FRAUD | To a person | To a wrong queue |
|---|---|---|---|
| report_lost_card (30) | 7 | 0 | **23 to CARDS** |
| report_fraud (30) | 15 | 12 | 3 to CHARGES |
| freeze_account (30) | 0 | 30 | 0 |

The lost-card failure is worse than on validation. People write *"please help me report my lost card"* or *"where do i report that my card was lost"*, and the FRAUD rule only knows the exact phrase "lost my card". The cost per 1,000 doubles because a quarter of the sample is fraud, so every miss weighs more.

---

## 10. What this means

1. **The client's first claim is supported.** 22.5% of auto-routed messages land in the wrong queue on validation, about one in five, matching what the agents report.
2. **The router fails the bank's terms badly.** It fails three of five on validation, and its cost (Rs 70,693 per 1,000) is almost six times today's all-human cost. Its biggest cost is fraud: 64 of 160 fraud messages wait in queues that cannot freeze a card.
3. **The errors come from fixed phrases and fixed order,** not bad luck. Customers describe fraud in many ways ("stole", "don't remember", "random withdrawal"). An early rule (CASH, TRANSFERS) catches messages that belong to a later one (CHARGES). This is exactly what a learned model that weighs all words together should fix.
4. **It sets the bar.** At the time of this analysis, the first TF-IDF baseline setting (DEC-007) passed all five terms on validation at Rs 2,448 per 1,000, with 0 of 160 fraud missed. DEC-014 later selected a different setup at Rs 2,046; it passes validation and the frozen test but fails on field A and B. See `context/final_metrics.md` and the root README.

---

## 11. Files and status

| File | What it is |
|---|---|
| `client/keyword_rules.csv` | the bank's rules (never edited) |
| `src/keyword_router.py` | the router and its scoring |
| `src/settings.py` | paths and `KEYWORD_IGNORE_CASE` |
| `results/val/keyword.csv` | validation predictions (`id, queue`) |
| `results/val/keyword.json` | validation scores: **the evidence** |
| `results/field/a_keyword.csv` | field sample A predictions |
| `results/field/a_keyword.json` | field sample A scores |
| `results/field/b_keyword.csv`, `.json` | field sample B predictions and scores |
| `results/final/keyword.csv`, `.json` | frozen-test predictions and score |

**Current status:** `src/keyword_router.py` and its field B scoring are committed. Its frozen-test result is recorded at `results/final/keyword.json` and in `results/test_runs.log`, at commit `7925890`; the local `v1-freeze` tag points to that commit. Remote tag publication could not be verified from this checkout. The case-insensitive matching setting is `KEYWORD_IGNORE_CASE = True` in `src/settings.py`.
