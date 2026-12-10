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
FEATURES = 'word12'          # a key of FEATURE_SETS
LOGREG_C = 10
LABELS = 'intent'            # 'intent' (77 intents) or 'intent_oos' (plus the 100 out-of-scope training messages as a class)
CLASS_WEIGHT = 'none'        # 'none' or 'balanced'
MIN_DF = 1
CALIBRATION = 'none'         # 'none' or 'sigmoid' (3-fold CalibratedClassifierCV)
RANDOM_SEED = 42

# Operating point of the baseline, chosen on validation with src/sweep.py
THRESHOLD = 0.55
FRAUD_RULE = 'to_fraud'      # 'none', 'to_fraud' or 'to_human'
FRAUD_RULE_P = 0.30

# Named setups for `python src/baseline.py --preset NAME`. The values above are 'original'.
# Choosing a different one as THE baseline needs a decision entry (issues A2, A3, C1).
PRESETS = {
    # DEC-007 draft: s1|none|word12|C=10|intent|cw=none|min_df=1|cal=none at the sweep's point
    'original': {'prep': 'none', 'feat': 'word12', 'C': 10, 'labels': 'intent', 'cw': 'none', 'min_df': 1,
                 'cal': 'none', 'threshold': 0.55, 'fraud_rule': 'to_fraud', 'fraud_rule_p': 0.30},
    # Grid pick: s1|none|char25|C=5|intent|cw=none|min_df=1|cal=none (val Rs 2,046 per 1,000)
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

# Mean-embedding network; architecture and command consolidation (DEC-012).
NEURAL_SEED = 42
NEURAL_EMBED_DIM = 100
NEURAL_HIDDEN_DIM = 64
NEURAL_DROPOUT = 0.3
NEURAL_LR = 0.001
NEURAL_WEIGHT_DECAY = 0.00001
NEURAL_BATCH_SIZE = 64
NEURAL_MAX_LENGTH = 96
NEURAL_MAX_EPOCHS = 60          # maximum, not a target: keep the best validation checkpoint
NEURAL_PATIENCE = 3
NEURAL_MIN_DELTA = 0.001
NEURAL_NUM_THREADS = 1
NEURAL_PAD_ID = 0
NEURAL_UNK_ID = 1
NEURAL_MODEL = "models/neural/mean.pt"
NEURAL_VOCAB = "models/neural/vocab.json"
NEURAL_RESULTS = "results/neural/mean"
NEURAL_VAL_RESULTS = "results/val/neural/mean"

# Separate experiment using only the 100 designated OOS training examples (DEC-013).
# OOS mode passed the documented safety/cost comparison; the 77-class control is preserved.
NEURAL_USE_OOS = True
NEURAL_OOS_MODEL = "models/neural/mean_oos.pt"
NEURAL_OOS_VOCAB = "models/neural/vocab_oos.json"
NEURAL_OOS_RESULTS = "results/neural/mean_oos"
NEURAL_OOS_VAL_RESULTS = "results/val/neural/mean_oos"

# Search ranges, not a forced routing point. The chosen point is saved with the weights.
# Current best-loss checkpoint: threshold 0.95, no fraud override; see DEC-011/012.
NEURAL_THRESHOLDS = tuple(round(0.10 + 0.05 * i, 2) for i in range(18))
NEURAL_FRAUD_RULES = (('none', 0.0), ('to_fraud', 0.2), ('to_fraud', 0.3), ('to_fraud', 0.4),
                     ('to_human', 0.1), ('to_human', 0.2), ('to_human', 0.3))
NEURAL_SANITY_N = 100
NEURAL_SANITY_EPOCHS = 200
NEURAL_SANITY_LR = 0.01
NEURAL_SANITY_TARGET = 0.98
