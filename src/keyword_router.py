# The bank's current keyword router, built from client/keyword_rules.csv
# Rules are tried in order, the first match wins, and no match means HUMAN.
# Run from the repository root:  python src/keyword_router.py

import re
import subprocess
import sys

import pandas as pd

import settings

# 1. Load the rules, in the bank's order
rules = pd.read_csv(settings.KEYWORD_RULES)
rules = rules.sort_values('order')
print(rules)

flags = 0
if settings.KEYWORD_IGNORE_CASE:
    flags = re.IGNORECASE


# 2. Route one message: the queue of the first rule that matches, else HUMAN
def route_message(text):
    for i in range(len(rules)):
        if re.search(rules['pattern'].iloc[i], text, flags):
            return rules['queue'].iloc[i]
    return 'HUMAN'


print(route_message("There's a payment on my card I don't recognise."))
print(route_message("Will it rain in Goa this weekend?"))

# 3. Route validation and field sample A
val = pd.read_csv(settings.VAL)
val['pred'] = val['text'].apply(route_message)

field_a = pd.read_csv(settings.FIELD_A)
field_a['pred'] = field_a['text'].apply(route_message)

# 4. Write the predictions in the scorer's format: id, queue
val_pred = val[['id', 'pred']].rename(columns={'pred': 'queue'})
val_pred.to_csv(f"{settings.VAL_RESULTS}/keyword.csv", index=False)

field_a_pred = field_a[['id', 'pred']].rename(columns={'pred': 'queue'})
field_a_pred.to_csv(f"{settings.FIELD_RESULTS}/a_keyword.csv", index=False)

# 5. Score both with the client's script, unchanged
subprocess.run([sys.executable, "client/accept.py", "score",
                "--gold", settings.VAL,
                "--pred", f"{settings.VAL_RESULTS}/keyword.csv",
                "--out", f"{settings.VAL_RESULTS}/keyword.json"], check=True)

subprocess.run([sys.executable, "client/accept.py", "score",
                "--gold", settings.FIELD_A,
                "--pred", f"{settings.FIELD_RESULTS}/a_keyword.csv",
                "--out", f"{settings.FIELD_RESULTS}/a_keyword.json"], check=True)

# 6. The client's first claim: about one message in five lands in the wrong queue
auto = val[val['pred'] != 'HUMAN'].copy()
auto['is_misrouted'] = (auto['pred'] != auto['queue']).astype(int)
print('Auto-routed:', len(auto), 'of', len(val))
print('Misrouted among auto-routed (%):', round(auto['is_misrouted'].mean()*100, 1))
