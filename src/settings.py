# Every setting that changes a result lives here (requirement R4: the operating point is in a config file).
# Change a value only with a new entry in docs/DECISIONS.md that gives the numbers behind it.

# Data
TRAIN = "data/splits/train.csv"
VAL = "data/splits/val.csv"
FIELD_A = "data/field_a.csv"
INTENT_MAP = "client/intent_to_queue.csv"
KEYWORD_RULES = "client/keyword_rules.csv"

# Results and models
VAL_RESULTS = "results/val"
FIELD_RESULTS = "results/field"
BASELINE_MODEL = "models/baseline.pkl"

QUEUES = ['FRAUD', 'CARDS', 'CHARGES', 'TRANSFERS', 'TOPUPS', 'ACCOUNT', 'CASH']

# Keyword router: the bank's rules are lower case, so they are matched ignoring case
KEYWORD_IGNORE_CASE = True

# TF-IDF plus logistic regression
NGRAM_RANGE = (1, 2)
LOGREG_C = 10
RANDOM_SEED = 42

# Operating point of the baseline, chosen on validation with src/sweep.py
THRESHOLD = 0.55
FRAUD_RULE = 'to_fraud'      # 'none', 'to_fraud' or 'to_human'
FRAUD_RULE_P = 0.30
