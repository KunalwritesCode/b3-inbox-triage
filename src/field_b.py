# Score field sample B with the saved baseline model, without retraining.
# The setup and operating point are the ones saved inside the model file (src/baseline.py writes them).
# Message text is never printed: docs/FIELD_B_BRIEF.md keeps field B out of AI chats.
# Run from the repository root:
#   python src/field_b.py        writes results/field/b_baseline.csv, b_baseline_probs.csv and b_baseline.json

import pandas as pd

import settings
from baseline import QUEUES, chosen_confidence, get_queue_probs, route, score
from predict import load_bundle


def main():
    bundle = load_bundle(settings.BASELINE_MODEL)
    cfg = bundle['config']
    field_b = pd.read_csv(settings.FIELD_B)
    if cfg['prep'] == 'lemma':
        from grid import lemmatize_texts
        field_b['text_lemma'] = lemmatize_texts(field_b['text'])
    intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']

    probs = get_queue_probs(bundle['vectorizers'], bundle['model'], field_b, intent_to_queue)
    probs.to_csv(f"{settings.FIELD_RESULTS}/b_baseline_probs.csv", index=False)
    probs['queue'] = route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
    probs['confidence'] = chosen_confidence(probs, probs['queue'])

    pred = f"{settings.FIELD_RESULTS}/b_baseline.csv"
    probs[['id', 'queue', 'confidence']].round(4).to_csv(pred, index=False)
    print('Setup:', cfg)
    print('Mean top-queue confidence:', round(probs[QUEUES].max(axis=1).mean(), 2))
    score(settings.FIELD_B, pred, f"{settings.FIELD_RESULTS}/b_baseline.json")


if __name__ == '__main__':
    main()
