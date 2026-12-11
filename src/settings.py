# Every setting that changes a result lives here (requirement R4: the operating point is in a config file).
# Change a value only with a new entry in docs/DECISIONS.md that gives the numbers behind it.

# Data
TRAIN = "data/splits/train.csv"
VAL = "data/splits/val.csv"
FIELD_A = "data/field_a.csv"
FIELD_B = "data/field_b.csv"
FROZEN_TEST = "data/frozen_test.csv"
INTENT_MAP = "client/intent_to_queue.csv"
KEYWORD_RULES = "client/keyword_rules.csv"

# Results and models
VAL_RESULTS = "results/val"
FIELD_RESULTS = "results/field"
FINAL_RESULTS = "results/final"
BASELINE_MODEL = "models/baseline.pkl"

QUEUES = ['FRAUD', 'CARDS', 'CHARGES', 'TRANSFERS', 'TOPUPS', 'ACCOUNT', 'CASH']

# Keyword router: the bank's rules are lower case, so they are matched ignoring case
KEYWORD_IGNORE_CASE = True

# TF-IDF plus logistic regression. The choices are the ones the grid tried (src/grid.py, context/baseline/baseline_grid.md).
# Feature sets: (word n-gram range or None, character n-gram range or None)
FEATURE_SETS = {
    'word11': ((1, 1), None),
    'word12': ((1, 2), None),
    'char25': (None, (2, 5)),
    'word11+char25': ((1, 1), (2, 5)),
    'word12+char25': ((1, 2), (2, 5)),
    'word12+char35': ((1, 2), (3, 5)),
}
PREP = 'none'                # 'none' or 'lemma' (lemmas feed the word features; character features read the raw text)
FEATURES = 'char25'          # a key of FEATURE_SETS (DEC-014: the grid's pick)
LOGREG_C = 5
LABELS = 'intent'            # 'intent' (77 intents) or 'intent_oos' (plus the 100 out-of-scope training messages as a class)
CLASS_WEIGHT = 'none'        # 'none' or 'balanced'
MIN_DF = 1
CALIBRATION = 'none'         # 'none' or 'sigmoid' (3-fold CalibratedClassifierCV)
RANDOM_SEED = 42

# Operating point of the baseline, chosen on validation by the grid's 126-point search (DEC-014)
THRESHOLD = 0.50
FRAUD_RULE = 'to_human'      # 'none', 'to_fraud' or 'to_human'
FRAUD_RULE_P = 0.10

# Named setups for `python src/baseline.py --preset NAME`. The values above are 'grid_pick' (DEC-014).
# Choosing a different one as THE baseline needs a new decision entry.
PRESETS = {
    # DEC-007 draft, superseded by DEC-014: s1|none|word12|C=10|intent|cw=none|min_df=1|cal=none at the sweep's point
    'original': {'prep': 'none', 'feat': 'word12', 'C': 10, 'labels': 'intent', 'cw': 'none', 'min_df': 1,
                 'cal': 'none', 'threshold': 0.55, 'fraud_rule': 'to_fraud', 'fraud_rule_p': 0.30},
    # Grid pick, THE baseline since DEC-014: s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none (val Rs 2,046 per 1,000)
    'grid_pick': {'prep': 'none', 'feat': 'char25', 'C': 5, 'labels': 'intent', 'cw': 'none', 'min_df': 1,
                  'cal': 'none', 'threshold': 0.50, 'fraud_rule': 'to_human', 'fraud_rule_p': 0.10},
    # Closest alternative: s1|none|word11+char25|C=3|intent|cw=none|min_df=1|cal=none (val Rs 1,943 per 1,000)
    'grid_alt': {'prep': 'none', 'feat': 'word11+char25', 'C': 3, 'labels': 'intent', 'cw': 'none', 'min_df': 1,
                 'cal': 'none', 'threshold': 0.55, 'fraud_rule': 'to_human', 'fraud_rule_p': 0.20},
}

# The grid's results, used by `--key` to look up a model's best operating point
GRID_MODELS = "results/val/grid/models.csv"
LEMMA_CACHE = "results/val/grid/cache_lemma.csv"
OOS_TRAIN = "data/oos_train.csv"

# Selected neural ensemble (DEC-016).
NEURAL_MODEL = 'models/neural.pt'
NEURAL_RESULTS = 'results/val/neural'
NEURAL = {
    'batch_size': 64, 'word_dim': 100, 'char_dim': 48, 'hidden': 96,
    'dropout': 0.30, 'word_dropout': 0.15, 'lr': 0.003, 'weight_decay': 0.0001,
    'epochs': 28, 'patience': 5, 'min_delta': 0.001, 'max_tokens': 96,
}
NEURAL_SEEDS = (42, 43)
NEURAL_QUEUE_LOSS = 0.55
NEURAL_GRID_WEIGHT = 0.25
NEURAL_SCHEDULE = {'factor': 0.5, 'patience': 2, 'threshold': 0.001,
                   'threshold_mode': 'abs', 'min_lr': 0.00025}
NEURAL_CHAR_LIMIT = 16000
NEURAL_POLICY = {
    'threshold': 0.625, 'fraud_rule': 'to_human', 'fraud_rule_p': 0.05,
    'oos_limit': 0.01, 'account_guard': True,
}
NEURAL_ACCOUNT = r'\baccounts?\b'
NEURAL_LOCK = r'\b(?:freez\w*|lock\w*|block\w*|suspend\w*|restrict\w*|disabl\w*)\b'
