# Route one message with the saved baseline model, without retraining (requirement R7, demo steps D1 to D3)
# Prints the queue, or HUMAN, and the confidence behind that decision.
# Run from the repository root:
#   python src/predict.py "There's a payment on my card I don't recognise"
#   python src/predict.py --model models/baseline_grid_alt.pkl "my card was stolen"
# The setup and operating point are the ones saved inside the model file (src/baseline.py writes them),
# so a new baseline needs no change here.

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

import settings
from baseline import QUEUES, get_queue_probs, route


def load_bundle(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"No saved model at {path}. Train one first with: python src/baseline.py")
    # The model may be saved by a newer scikit-learn patch release; tests/test_predict.py checks predictions still match
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', InconsistentVersionWarning)
        with open(path, 'rb') as f:
            bundle = pickle.load(f)
    if 'config' not in bundle:
        # shortcut: the committed model predates src/baseline.py saving its setup, and only ever held the original
        # baseline; drop this branch once models/baseline.pkl is regenerated with python src/baseline.py
        bundle = {'config': settings.PRESETS['original'], 'vectorizers': [('text', bundle['vectorizer'])],
                  'model': bundle['model']}
    return bundle


def predict(text, bundle, intent_to_queue):
    # Empty, blank or missing text goes to a person: there is nothing to route
    if text is None or str(text).strip() == '':
        return 'HUMAN', 0.0
    cfg = bundle['config']
    df = pd.DataFrame({'id': ['msg'], 'text': [str(text)]})
    if cfg['prep'] == 'lemma':
        from grid import lemmatize_texts
        df['text_lemma'] = lemmatize_texts(df['text'])
    probs = get_queue_probs(bundle['vectorizers'], bundle['model'], df, intent_to_queue)
    queue = route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p']).iloc[0]
    # Report the probability of the queue actually chosen (FRAUD when the fraud rule sends it there);
    # for HUMAN, the top queue's probability, which fell short of the threshold
    if queue in QUEUES:
        confidence = float(probs[queue].iloc[0])
    else:
        confidence = float(probs[QUEUES].max(axis=1).iloc[0])
    return queue, round(confidence, 4)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Route one message with the saved baseline model.')
    parser.add_argument('text', nargs='?', default='', help='the customer message, in quotes')
    parser.add_argument('--model', default=settings.BASELINE_MODEL, help='saved model file')
    parser.add_argument('--input', help='CSV with id and text columns for neural batch prediction')
    parser.add_argument('--out', help='destination for neural batch predictions')
    args = parser.parse_args(argv)

    if Path(args.model).suffix == '.pt':
        import neural
        neural.torch.set_num_threads(2)
        if not Path(args.model).is_file():
            parser.error(f'No saved neural model at {args.model}')
        if bool(args.input) != bool(args.out) or (args.input and args.text):
            parser.error('Use one message, or supply --input and --out together')
        model, bundle = neural.load_model(args.model)
        frame = (pd.read_csv(args.input, dtype={'id': str}) if args.input
                 else pd.DataFrame({'id': ['message'], 'text': [args.text]}))
        result = neural.predict(neural.probabilities(model, bundle, frame), **bundle['policy'])
        if args.input:
            result.to_csv(args.out, index=False)
            return None
        queue, confidence = result.iloc[0][['queue', 'confidence']]
        print(f"{queue}\tconfidence {confidence:.2f}")
        return queue, confidence
    if args.input or args.out:
        parser.error('Batch prediction requires a neural .pt model')
    bundle = load_bundle(args.model)
    intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']
    queue, confidence = predict(args.text, bundle, intent_to_queue)
    print(f"{queue}\tconfidence {confidence:.2f}")
    return queue, confidence


if __name__ == '__main__':
    main()
