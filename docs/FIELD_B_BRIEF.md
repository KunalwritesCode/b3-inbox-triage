# Field sample B: how we collect it

Owner: Product and Field Owner. File: `data/field_b.csv` (columns `id,text,label_1,label_2,queue`, ids `B01`, `B02`, and so on). It tests the client's third claim with real people's writing. It is never used for training or tuning.

## Target

The collection target was 40 messages for a team of four, 10 gathered by each member. The committed `data/field_b.csv` contains 43 messages (B01–B43). Writers are people outside the team: family, friends, people in other cohorts. Aim for at least five different writers, and some messages in every queue, plus a few that are not about banking.

## What to send each writer (copy and paste)

> Hi! I am helping test a tool that sorts messages sent to a bank's customer support. Could you write me 3 to 5 short messages, exactly as you would type them to your own bank's support about a real kind of problem (a card, a payment, a transfer, a top-up, your account, cash from an ATM)? Write the way you normally write: UPI, rupees, KYC, short forms or Hinglish are welcome. Please invent every detail. Do not use your real name, phone number, account or card number, or anyone else's. A few messages that are not about banking at all are useful too. Thank you!

## Before a message goes into the file

1. Remove or replace any name, phone number, email, account or card number, address or date of birth. If in doubt, invent a different one.
2. One message per row; keep the writer's own spelling and language. Do not tidy it.
3. Give it the next id (`B01`, `B02`, ...). Do not record who wrote it.
4. Never paste a message from `data/frozen_test.csv` or this file into an AI chat.

## Labelling

Two members label every message independently against `client/queues.md`, without seeing each other's labels: `label_1` by the member who collected it, `label_2` by a different member. A label is one of FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH or OUT_OF_SCOPE. When a message fits more than one queue, label the queue that must act first; a message that reports possible fraud is FRAUD, whatever else it asks.

Then run `python client/accept.py agree --file data/field_b.csv`, settle every disagreement by talking it through, write the settled label in `queue`, and record in the README how disagreements were settled and the agreement number the scorer printed.

## Scoring

After the baseline and neural predictions exist: `python client/accept.py score --gold data/field_b.csv --pred results/field/b_<system>.csv --out results/field/b_<system>.json`. Report it apart from the frozen test.

## Current status, 11 Dec 2026

The keyword router, DEC-014 baseline, and merged neural ensemble have been scored on all 43 messages. The two labellers agree on 30 (70%; Cohen's kappa 0.64); the 13 disagreements were settled by Kunal and Mohit, who reviewed Nitya's labels. The baseline auto-routes 12 messages, with 2 misroutes (16.7%), 1 of 5 fraud messages missed, and 27.9% auto-routed overall. The neural ensemble auto-routes 16, with 2 misroutes (12.5%), 1 of 5 fraud messages missed, 0 of 5 OOS messages auto-routed, and cost Rs 55,906.98 per 1,000; it fails four terms. The neural ensemble has no frozen-test result; only the keyword router and baseline were scored at `v1-freeze`. See `results/field/b_baseline.json`, `results/field/b_keyword.json`, `results/field/b_neural.json`, and `context/baseline/issues.md` N18.
