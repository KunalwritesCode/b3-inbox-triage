# TF-IDF plus logistic regression on the 77 intents, folded into the bank's seven queues
# A message is auto-routed only when its top queue is confident enough; otherwise a person reads it.
# Run from the repository root:  python src/baseline.py

import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import settings

# 1. Load the split and the bank's intent-to-queue map
train = pd.read_csv(settings.TRAIN)
val = pd.read_csv(settings.VAL)
field_a = pd.read_csv(settings.FIELD_A)
intent_map = pd.read_csv(settings.INTENT_MAP)

print('Train messages:', train.shape[0], '| intents:', train['category'].nunique())
print('Validation messages:', val.shape[0])
print(val['queue'].value_counts())

# 2. Train on the 77 intents (the 100 out-of-scope training messages are not used)
vectorizer = TfidfVectorizer(ngram_range=settings.NGRAM_RANGE, sublinear_tf=True)
X_train = vectorizer.fit_transform(train['text'])
y_train = train['category']

model = LogisticRegression(C=settings.LOGREG_C, max_iter=3000, random_state=settings.RANDOM_SEED)
model.fit(X_train, y_train)

with open(settings.BASELINE_MODEL, 'wb') as f:
    pickle.dump({'vectorizer': vectorizer, 'model': model}, f)
print('Saved', settings.BASELINE_MODEL)

# 3. Intent probabilities, then queue probabilities: a queue's probability is the sum over its intents
intent_to_queue = intent_map.set_index('intent')['queue']


def get_queue_probs(df):
    X = vectorizer.transform(df['text'])
    intent_probs = pd.DataFrame(model.predict_proba(X), columns=model.classes_)
    queue_probs = pd.DataFrame({'id': df['id'].values})
    for queue in settings.QUEUES:
        queue_intents = intent_to_queue[intent_to_queue == queue].index
        queue_probs[queue] = intent_probs[queue_intents].sum(axis=1).values
    return queue_probs


val_probs = get_queue_probs(val)
field_a_probs = get_queue_probs(field_a)
display_cols = ['id'] + settings.QUEUES
print(val_probs[display_cols].head().round(3))

# Saved so the sweep can try operating points without retraining
val_probs.to_csv(f"{settings.VAL_RESULTS}/baseline_probs.csv", index=False)
field_a_probs.to_csv(f"{settings.FIELD_RESULTS}/a_baseline_probs.csv", index=False)

# 4. The operating point from settings.py
#    to_fraud: a message whose FRAUD probability reaches FRAUD_RULE_P goes to FRAUD
#    to_human: a message whose FRAUD probability reaches FRAUD_RULE_P, but whose top queue is not FRAUD, goes to a person
#    then any message whose top queue probability is below THRESHOLD goes to a person


def route_row(row):
    top_queue = row[settings.QUEUES].astype(float).idxmax()
    confidence = row[top_queue]
    if settings.FRAUD_RULE == 'to_fraud' and row['FRAUD'] >= settings.FRAUD_RULE_P:
        return 'FRAUD'
    if settings.FRAUD_RULE == 'to_human' and row['FRAUD'] >= settings.FRAUD_RULE_P and top_queue != 'FRAUD':
        return 'HUMAN'
    if confidence < settings.THRESHOLD:
        return 'HUMAN'
    return top_queue


val_probs['queue'] = val_probs.apply(route_row, axis=1)
val_probs['confidence'] = val_probs[settings.QUEUES].max(axis=1)

field_a_probs['queue'] = field_a_probs.apply(route_row, axis=1)
field_a_probs['confidence'] = field_a_probs[settings.QUEUES].max(axis=1)

print('Validation routing:')
print(val_probs['queue'].value_counts())

# 5. Write the predictions and score them with the client's script, unchanged
val_probs[['id', 'queue', 'confidence']].round(4).to_csv(f"{settings.VAL_RESULTS}/baseline.csv", index=False)
field_a_probs[['id', 'queue', 'confidence']].round(4).to_csv(f"{settings.FIELD_RESULTS}/a_baseline.csv", index=False)

subprocess.run([sys.executable, "client/accept.py", "score",
                "--gold", settings.VAL,
                "--pred", f"{settings.VAL_RESULTS}/baseline.csv",
                "--out", f"{settings.VAL_RESULTS}/baseline.json"], check=True)

subprocess.run([sys.executable, "client/accept.py", "score",
                "--gold", settings.FIELD_A,
                "--pred", f"{settings.FIELD_RESULTS}/a_baseline.csv",
                "--out", f"{settings.FIELD_RESULTS}/a_baseline.json"], check=True)

# 6. Intent accuracy on the Banking77 part of validation (the vendor's 93% claim is on intents)
b77 = val[val['queue'] != 'OUT_OF_SCOPE'].copy()
b77['pred_intent'] = model.predict(vectorizer.transform(b77['text']))
b77['is_correct'] = np.where(b77['pred_intent'] == b77['category'], 1, 0)
print('Intent accuracy on validation (%):', round(b77['is_correct'].mean()*100, 1))
