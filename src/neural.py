"""Train and score the selected PyTorch model, or redraw its loss curve."""
import argparse
import random
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import baseline
import settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'client'))
import accept

OOS = 'OUT_OF_SCOPE'
QUEUES = settings.QUEUES
TOKENIZE = CountVectorizer(token_pattern=r"(?u)\b\w+\b").build_analyzer()
CHAR_FEATURES = {'analyzer': 'char_wb', 'ngram_range': (2, 5)}


def make_vocab(texts):
    words = {'<PAD>': 0, '<UNK>': 1}
    for text in texts:
        for token in TOKENIZE(text):
            if token not in words:
                words[token] = len(words)
    vectorizer = TfidfVectorizer(**CHAR_FEATURES, max_features=settings.NEURAL_CHAR_LIMIT)
    vectorizer.fit(texts)
    chars = {gram: int(index) for gram, index in vectorizer.vocabulary_.items()}
    return words, chars, vectorizer.idf_.tolist()


def encode(texts, bundle):
    words = bundle['words']
    max_tokens = bundle['config']['max_tokens']
    word_rows, safe = [], []
    for text in texts:
        tokens = TOKENIZE(text)
        ids = [words.get(token, 1) for token in tokens[:max_tokens]]
        safe.append(len(tokens) <= max_tokens and any(index > 1 for index in ids))
        word_rows.append(ids + [0] * (max_tokens - len(ids)))

    counts = CountVectorizer(**CHAR_FEATURES, vocabulary=bundle['chars']).transform(texts)
    idf = np.asarray(bundle['idf'])
    char_rows, char_weights = [], []
    for start, stop in zip(counts.indptr[:-1], counts.indptr[1:]):
        ids = counts.indices[start:stop]
        weights = (1 + np.log(counts.data[start:stop])) * idf[ids]
        weights /= max(np.linalg.norm(weights), 1e-8)
        # An empty bag still needs one padding slot when predicted on its own.
        char_rows.append(torch.tensor(ids + 1 if len(ids) else [0], dtype=torch.long))
        char_weights.append(torch.tensor(weights if len(weights) else [0], dtype=torch.float32))

    words = torch.tensor(word_rows, dtype=torch.long)
    chars = nn.utils.rnn.pad_sequence(char_rows, batch_first=True)
    weights = nn.utils.rnn.pad_sequence(char_weights, batch_first=True)
    return words, chars, weights, np.asarray(safe, dtype=bool)


class TriageNetwork(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        config = bundle['config']
        self.word_embedding = nn.EmbeddingBag(len(bundle['words']), config['word_dim'], padding_idx=0)
        self.char_embedding = nn.EmbeddingBag(len(bundle['chars']) + 1, config['char_dim'],
                                              padding_idx=0, mode='sum')
        self.hidden = nn.Linear(config['word_dim'] + config['char_dim'], config['hidden'])
        self.dropout = nn.Dropout(config['dropout'])
        self.output = nn.Linear(config['hidden'], len(bundle['classes']))
        self.word_dropout = config.get('word_dropout', 0)
        self.queue = nn.Linear(config['hidden'], len(QUEUES) + 1) if 'states' in bundle else None

    def forward(self, words, chars, weights):
        words = words.masked_fill(words == 1, 0)
        if self.training and self.word_dropout:
            words = words.masked_fill(torch.rand(words.shape, device=words.device) < self.word_dropout, 0)
        word_vector = self.word_embedding(words)
        char_vector = self.char_embedding(chars, per_sample_weights=weights)
        hidden = torch.relu(self.hidden(torch.cat([word_vector, char_vector], dim=1)))
        hidden = self.dropout(hidden)
        intents = self.output(hidden)
        return intents if self.queue is None else (intents, self.queue(hidden))


def with_typo(text, key):
    words = [match for match in re.finditer(r'[A-Za-z]{5,}', text)
             if match.group().lower() not in {'cannot', 'never', 'without', 'didnt', 'shouldnt'}]
    if not words:
        return text
    rng = random.Random(str(key))
    word = rng.choice(words)
    value = word.group()
    swaps = [i for i in range(1, len(value) - 2) if value[i] != value[i + 1]]
    if not swaps:
        return text
    i = word.start() + rng.choice(swaps)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def queue_ids(bundle):
    queues = QUEUES + [OOS]
    return torch.tensor([queues.index(bundle['mapping'][label]) for label in bundle['classes']])


def batches(frame, bundle, shuffle=False):
    words, chars, weights, _ = encode(frame.text.tolist(), bundle)
    labels = {name: i for i, name in enumerate(bundle['classes'])}
    targets = frame.category.where(frame.queue != OOS, OOS).map(labels)
    return DataLoader(TensorDataset(words, chars, weights, torch.tensor(targets.to_numpy())),
                      batch_size=bundle['config']['batch_size'], shuffle=shuffle)


def run_epoch(model, rows, lookup, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, queue_weight = 0., settings.NEURAL_QUEUE_LOSS
    with torch.set_grad_enabled(training):
        for words, chars, weights, labels in rows:
            intents, queues = model(words, chars, weights)
            loss = (queue_weight * nn.functional.cross_entropy(queues, lookup[labels])
                    + (1 - queue_weight) * nn.functional.cross_entropy(intents, labels))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite neural loss')
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            total += loss.item() * len(labels)
    return total / len(rows.dataset)


def training_data(frame, mapping, excluded):
    words, chars, idf = make_vocab(frame.text)
    bundle = dict(words=words, chars=chars, idf=idf, classes=sorted(mapping), mapping=mapping,
                  config=dict(settings.NEURAL), policy=dict(settings.NEURAL_POLICY), states=[])
    augmented = frame.loc[frame.queue.ne(OOS)].copy()
    augmented['text'] = [with_typo(text, key) for key, text in zip(augmented.id, augmented.text)]
    augmented = augmented.loc[~augmented.text.map(accept.norm).isin(excluded)]
    rows = batches(pd.concat([frame, augmented], ignore_index=True), bundle, shuffle=True)
    return bundle, rows


def training_run(bundle, seed):
    torch.manual_seed(seed)
    model = TriageNetwork(bundle)
    config = bundle['config']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    return model, optimizer


def fit(train, val):
    mapping = pd.read_csv(settings.INTENT_MAP).set_index('intent').queue.to_dict()
    mapping[OOS] = OOS
    groups = train.text.map(accept.norm)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
    a, b = next(split.split(train, train.queue, groups))
    inner, hold = train.iloc[a], train.iloc[b]
    excluded = set(val.text.map(accept.norm))
    inner_excluded = excluded | set(groups.iloc[b])
    config = settings.NEURAL
    inner_bundle, inner_rows = training_data(inner, mapping, inner_excluded)
    held = batches(hold, inner_bundle)
    bundle, full_rows = training_data(train, mapping, excluded)
    lookup = queue_ids(bundle)
    history, states, epochs = [], [], []

    for seed in settings.NEURAL_SEEDS:
        model, optimizer = training_run(inner_bundle, seed)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **settings.NEURAL_SCHEDULE)
        meaningful, stale = float('inf'), 0
        curve = []
        for epoch in range(1, config['epochs'] + 1):
            lr = optimizer.param_groups[0]['lr']
            train_loss = run_epoch(model, inner_rows, lookup, optimizer)
            val_loss = run_epoch(model, held, lookup)
            curve.append((seed, epoch, lr, train_loss, val_loss))
            scheduler.step(val_loss)
            if val_loss < meaningful - config['min_delta']:
                meaningful, stale = val_loss, 0
            else:
                stale += 1
            if stale >= config['patience']:
                break

        selected = min(curve, key=lambda row: row[-1])[1]
        history.extend(curve)
        print(f'Seed {seed} stopped at epoch {epoch}, refitting through epoch {selected}')
        model, optimizer = training_run(bundle, seed)
        for _, _, lr, _, _ in curve[:selected]:
            optimizer.param_groups[0]['lr'] = lr
            run_epoch(model, full_rows, lookup, optimizer)
        states.append(model.state_dict())
        epochs.append(selected)

    bundle.update(states=states, seeds=list(settings.NEURAL_SEEDS), epochs=epochs,
                  grid_weight=settings.NEURAL_GRID_WEIGHT)
    columns = ['seed', 'epoch', 'lr', 'train_loss', 'val_loss']
    return bundle, pd.DataFrame(history, columns=columns)


def load_model(path):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    models = nn.ModuleList()
    for state in bundle['states'] if 'states' in bundle else [bundle['state']]:
        model = TriageNetwork(bundle)
        model.load_state_dict(state)
        models.append(model)
    if bundle.get('grid_weight', 0):
        from predict import load_bundle
        grid_path = Path(__file__).resolve().parents[1] / settings.BASELINE_MODEL
        bundle['grid'] = load_bundle(grid_path)
    return models.eval(), bundle


def probabilities(models, bundle, frame):
    if frame.id.duplicated().any():
        raise ValueError('Prediction IDs must be unique')
    queues = QUEUES + ['OOS']
    legacy = 'states' not in bundle
    mapping = np.eye(len(queues), dtype=np.float32)[queue_ids(bundle)]
    rows, intents, safe = [], [], []
    texts = frame.text.fillna('').astype(str).reset_index(drop=True)
    size = bundle['config']['batch_size']
    with torch.no_grad():
        for start in range(0, len(frame), size):
            words, chars, weights, valid = encode(texts.iloc[start:start + size].tolist(), bundle)
            scores = []
            for model in models:
                output = model(words, chars, weights)
                intent, queue = (output, None) if legacy else output
                p = intent.softmax(dim=1).numpy()
                by_queue = p @ mapping
                if queue is None:
                    intents.extend(np.asarray(bundle['classes'])[p.argmax(axis=1)])
                else:
                    by_queue = .5 * by_queue + .5 * queue.softmax(dim=1).numpy()
                scores.append(by_queue)
            rows.extend(np.mean(scores, axis=0))
            safe.extend(valid)
    probs = pd.DataFrame(rows, columns=queues)
    probs.insert(0, 'id', frame.id.to_numpy())
    probs['safe'] = np.asarray(safe, dtype=bool)
    if legacy:
        probs['intent'] = intents
    if len(frame) and 'grid' in bundle:
        grid = bundle['grid']
        intent_map = pd.Series(bundle['mapping'])
        grid_input = pd.DataFrame({'id': frame.id.to_numpy(), 'text': texts})
        grid_probs = baseline.get_queue_probs(grid['vectorizers'], grid['model'], grid_input, intent_map)
        weight = bundle['grid_weight']
        probs[QUEUES] = (1 - weight) * probs[QUEUES].to_numpy() + weight * (
            grid_probs[QUEUES].to_numpy() * (1 - probs.OOS.to_numpy()[:, None]))
    probs['account_action'] = (texts.str.contains(settings.NEURAL_ACCOUNT)
                               & texts.str.contains(settings.NEURAL_LOCK)).to_numpy()
    return probs


def predict(probs, threshold, fraud_rule, fraud_rule_p, oos_limit, account_guard):
    queue = baseline.route(probs, threshold, fraud_rule, fraud_rule_p)
    defer = ~probs.safe | (probs.OOS >= oos_limit)
    if 'intent' in probs:
        defer |= probs.intent.eq(OOS)
    if account_guard:
        defer |= probs.account_action & (queue != 'FRAUD')
    queue[defer] = 'HUMAN'
    confidence = probs[QUEUES].max(axis=1).where(queue != 'FRAUD', probs.FRAUD)
    return pd.DataFrame({'id': probs.id, 'queue': queue, 'confidence': confidence})


def load_training_data():
    oos = pd.read_csv(settings.OOS_TRAIN).assign(category=OOS)
    train = pd.concat([pd.read_csv(settings.TRAIN), oos], ignore_index=True)
    val = pd.read_csv(settings.VAL)
    if set(train.text.map(accept.norm)) & set(val.text.map(accept.norm)):
        raise ValueError('Training and validation texts overlap')
    return train, val


def train_and_score():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, val = load_training_data()
    bundle, history = fit(train, val)
    model_path = Path(settings.NEURAL_MODEL)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    output = Path(settings.VAL_RESULTS) / 'neural.csv'
    torch.set_num_threads(2)
    with TemporaryDirectory(dir=model_path.parent, prefix='neural-') as tmp:
        candidate = Path(tmp) / 'model.pt'
        torch.save(bundle, candidate)
        models, bundle = load_model(candidate)
        probs = probabilities(models, bundle, val)
        pred = predict(probs, **bundle['policy'])
        gold = accept.load_gold(settings.VAL)
        metrics = accept.metrics(gold, dict(zip(pred.id, pred.queue)))
        score = accept.summary(metrics, gold=settings.VAL, pred=output.as_posix(),
                               commit=accept.git('rev-parse', '--short', 'HEAD'))
        if not score['all_terms_pass']:
            raise SystemExit(f'Candidate fails the validation terms: {score}')
        candidate.replace(model_path)

    folder = Path(settings.NEURAL_RESULTS)
    folder.mkdir(parents=True, exist_ok=True)
    history.to_csv(folder / 'loss.csv', index=False)
    pred.to_csv(output, index=False)
    accept.show(f'Scored {output} against {settings.VAL}', metrics)
    accept.save_json(output.with_suffix('.json'), score)
    for name, filename in [('a', settings.FIELD_A), ('b', settings.FIELD_B)]:
        field = pd.read_csv(filename)
        if field.empty:
            continue
        out = Path(settings.FIELD_RESULTS) / f'{name}_neural.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        predict(probabilities(models, bundle, field), **bundle['policy']).to_csv(out, index=False)
        baseline.score(filename, out, out.with_suffix('.json'))


def charts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = Path(settings.NEURAL_RESULTS)
    loss = pd.read_csv(folder / 'loss.csv')
    _, loss_ax = plt.subplots()
    for seed, run in loss.groupby('seed'):
        loss_ax.plot(run.epoch, run.train_loss, '--', label=f'Train {seed}')
        loss_ax.plot(run.epoch, run.val_loss, marker='.', label=f'Inner validation {seed}')
    loss_ax.set(xlabel='Epoch', ylabel='Cross-entropy', title='Neural training and validation loss')

    loss_ax.legend()
    loss_ax.figure.tight_layout()
    loss_ax.figure.savefig(folder / 'loss.png', dpi=140)
    plt.close(loss_ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'charts'])
    if parser.parse_args().action == 'train':
        train_and_score()
    charts()


if __name__ == '__main__':
    main()
