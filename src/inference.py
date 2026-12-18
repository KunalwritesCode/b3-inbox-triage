# Run the final saved models, baseline and neural, separately on new messages. No retraining.
# Each model writes its own output; the two are never blended here.
# Run from the repository root:
#   python src/inference.py "There's a payment on my card I don't recognise"
#   python src/inference.py --model baseline "my card was stolen"
#   python src/inference.py --input data/frozen_test.csv --outdir results/inference
# Batch input is a CSV with id and text columns. Output files: <outdir>/baseline.csv and <outdir>/neural.csv
# with columns id, queue, confidence. Message text is never printed in batch mode.

import argparse
from pathlib import Path

import pandas as pd

import settings
from baseline import chosen_confidence, get_queue_probs, route
from predict import load_bundle

MODELS = ('baseline', 'neural')


def baseline_inference(frame):
    bundle = load_bundle(settings.BASELINE_MODEL)
    cfg = bundle['config']
    frame = frame.copy()
    if cfg['prep'] == 'lemma':
        from grid import lemmatize_texts
        frame['text_lemma'] = lemmatize_texts(frame['text'])
    intent_to_queue = pd.read_csv(settings.INTENT_MAP).set_index('intent')['queue']
    probs = get_queue_probs(bundle['vectorizers'], bundle['model'], frame, intent_to_queue)
    probs['queue'] = route(probs, cfg['threshold'], cfg['fraud_rule'], cfg['fraud_rule_p'])
    probs['confidence'] = chosen_confidence(probs, probs['queue'])
    # Blank or missing text goes to a person, as in src/predict.py
    blank = frame['text'].isna() | (frame['text'].astype(str).str.strip() == '')
    probs.loc[blank.to_numpy(), ['queue', 'confidence']] = ['HUMAN', 0.0]
    return probs[['id', 'queue', 'confidence']].round(4)


def neural_inference(frame):
    import neural
    neural.torch.set_num_threads(2)
    if not Path(settings.NEURAL_MODEL).is_file():
        raise SystemExit(f'No saved neural model at {settings.NEURAL_MODEL}')
    model, bundle = neural.load_model(settings.NEURAL_MODEL)
    result = neural.predict(neural.probabilities(model, bundle, frame), **bundle['policy'])
    return result[['id', 'queue', 'confidence']].round(4)


RUNNERS = {'baseline': baseline_inference, 'neural': neural_inference}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the final baseline and neural models separately.')
    parser.add_argument('text', nargs='?', default='', help='one customer message, in quotes')
    parser.add_argument('--input', help='CSV with id and text columns, for batch inference')
    parser.add_argument('--outdir', default='results/inference', help='folder for batch outputs')
    parser.add_argument('--model', choices=MODELS + ('both',), default='both', help='which model to run')
    args = parser.parse_args(argv)

    if bool(args.input) == bool(args.text):
        parser.error('Give one message, or --input, but not both')
    names = MODELS if args.model == 'both' else (args.model,)

    if args.input:
        frame = pd.read_csv(args.input, dtype={'id': str})
        out = Path(args.outdir)
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            RUNNERS[name](frame).to_csv(out / f'{name}.csv', index=False)
            print(f'{name}: {len(frame)} predictions written to {out / (name + ".csv")}')
        return None

    frame = pd.DataFrame({'id': ['message'], 'text': [args.text]})
    results = {}
    for name in names:
        queue, confidence = RUNNERS[name](frame).iloc[0][['queue', 'confidence']]
        results[name] = (queue, float(confidence))
        print(f'{name}\t{queue}\tconfidence {confidence:.2f}')
    return results


if __name__ == '__main__':
    main()
