# Predictions on the frozen test for the keyword router and the saved baseline model, without retraining.
# Writes predictions only. The client's script does the scoring and logs every run:
#   python src/final.py
#   python client/accept.py test --pred results/final/keyword.csv --name keyword
#   python client/accept.py test --pred results/final/baseline.csv --name baseline
# Message text is never printed.

from pathlib import Path

import pandas as pd

import settings
from baseline import chosen_confidence, get_queue_probs, route
from keyword_router import route_message
from predict import load_bundle


def keyword_predictions(df):
    return pd.DataFrame({'id': df['id'], 'queue': df['text'].apply(route_message)})


def baseline_predictions(df):
    bundle = load_bundle(settings.BASELINE_MODEL)
    cfg = bundle['config']
    df = df.copy()
    if cfg['prep'] == 'lemma':
        from grid import lemmatize_texts
        df['text_lemma'] = lemmatize_texts(df['text'])
    intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']
    probs = get_queue_probs(bundle['vectorizers'], bundle['model'], df, intent_to_queue)
    probs['queue'] = route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
    probs['confidence'] = chosen_confidence(probs, probs['queue'])
    return probs[['id', 'queue', 'confidence']].round(4)


def main():
    frozen = pd.read_csv(settings.FROZEN_TEST)
    out = Path(settings.FINAL_RESULTS)
    out.mkdir(parents=True, exist_ok=True)
    keyword_predictions(frozen).to_csv(out / 'keyword.csv', index=False)
    baseline_predictions(frozen).to_csv(out / 'baseline.csv', index=False)
    print('Predictions written for', len(frozen), 'messages in', out)


if __name__ == '__main__':
    main()
