"""Train and score the selected PyTorch model, or redraw its saved charts."""
import argparse
import copy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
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

    def forward(self, word_ids, char_ids, char_weights):
        # Mask unknown words along with padding so they do not affect the mean.
        words = self.word_embedding(word_ids.masked_fill(word_ids == 1, 0))
        chars = self.char_embedding(char_ids, per_sample_weights=char_weights)
        x = torch.relu(self.hidden(torch.cat([words, chars], dim=1)))
        return self.output(self.dropout(x))


def batches(frame, bundle, shuffle=False):
    words, chars, weights, _ = encode(frame.text.tolist(), bundle)
    labels = {name: i for i, name in enumerate(bundle['classes'])}
    targets = frame.category.where(frame.queue != OOS, OOS)
    y = torch.tensor(targets.map(labels).tolist(), dtype=torch.long)
    return DataLoader(TensorDataset(words, chars, weights, y),
                      batch_size=bundle['config']['batch_size'], shuffle=shuffle)


def run_epoch(model, data, loss_fn, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for words, chars, weights, labels in data:
            if training:
                optimizer.zero_grad()
            scores = model(words, chars, weights)
            loss = loss_fn(scores, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
    return total_loss / len(data.dataset), correct / len(data.dataset)


def fit(train, val):
    torch.manual_seed(settings.RANDOM_SEED)
    config = dict(settings.NEURAL)
    mapping = pd.read_csv(settings.INTENT_MAP).set_index('intent').queue.to_dict()
    mapping[OOS] = OOS
    words, chars, idf = make_vocab(train.text)
    bundle = dict(words=words, chars=chars, idf=idf, classes=sorted(mapping),
                  mapping=mapping, config=config, policy=dict(settings.NEURAL_POLICY))
    train_batches = batches(train, bundle, shuffle=True)
    val_batches = batches(val, bundle)
    model = TriageNetwork(bundle)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    loss_fn = nn.CrossEntropyLoss()

    history = []
    best, patience_loss, stale = float('inf'), float('inf'), 0
    for epoch in range(1, config['epochs'] + 1):
        train_loss, train_acc = run_epoch(model, train_batches, loss_fn, optimizer)
        val_loss, val_acc = run_epoch(model, val_batches, loss_fn)
        history.append([epoch, train_loss, val_loss, train_acc, val_acc])
        print(f'Epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  accuracy {val_acc:.2%}')
        if val_loss < best:
            best = val_loss
            bundle.update(state=copy.deepcopy(model.state_dict()), epoch=epoch)
        if val_loss < patience_loss - config['min_delta']:
            patience_loss, stale = val_loss, 0
        else:
            stale += 1
        if stale >= config['patience']:
            break
    columns = ['epoch', 'train_loss', 'val_loss', 'train_accuracy', 'val_accuracy']
    return bundle, pd.DataFrame(history, columns=columns)


def load_model(path):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    # Older checkpoints saved a zero minimum intent probability, which had no effect.
    if bundle.get('policy', {}).get('intent_min') == 0:
        del bundle['policy']['intent_min']
    model = TriageNetwork(bundle)
    model.load_state_dict(bundle['state'])
    model.eval()
    return model, bundle


def probabilities(model, bundle, frame):
    if frame.id.duplicated().any():
        raise ValueError('Prediction IDs must be unique')
    queues = QUEUES + ['OOS']
    classes = np.asarray(bundle['classes'])
    mapping = np.zeros((len(classes), len(queues)), dtype=np.float32)
    for i, label in enumerate(classes):
        queue = bundle['mapping'][label]
        mapping[i, queues.index('OOS' if queue == OOS else queue)] = 1

    rows, intents, safe = [], [], []
    size = bundle['config']['batch_size']
    for start in range(0, len(frame), size):
        texts = frame.text.iloc[start:start + size].fillna('').tolist()
        words, chars, weights, valid = encode(texts, bundle)
        with torch.no_grad():
            p = model(words, chars, weights).softmax(dim=1).numpy()
        rows.extend((p @ mapping).astype(float))
        intents.extend(classes[p.argmax(axis=1)])
        safe.extend(valid)
    probs = pd.DataFrame(rows, columns=queues)
    probs.insert(0, 'id', frame.id.to_numpy())
    probs['safe'] = np.asarray(safe, dtype=bool)
    probs['intent'] = intents
    text = frame.text.fillna('').astype(str).str.lower()
    probs['account_action'] = (text.str.contains(settings.NEURAL_ACCOUNT, regex=True)
                               & text.str.contains(settings.NEURAL_LOCK, regex=True)).to_numpy()
    return probs


def predict(probs, threshold, fraud_rule, fraud_rule_p, oos_limit, account_guard):
    queue = baseline.route(probs, threshold, fraud_rule, fraud_rule_p)
    defer = (~probs.safe) | (probs.intent == OOS) | (probs.OOS >= oos_limit)
    if account_guard:
        defer |= probs.account_action & (queue != 'FRAUD')
    queue[defer] = 'HUMAN'
    confidence = probs[QUEUES].max(axis=1).where(queue != 'FRAUD', probs.FRAUD)
    return pd.DataFrame({'id': probs.id, 'queue': queue, 'confidence': confidence})


def threshold_curve(probs, gold, policy):
    rows = []
    for threshold in settings.NEURAL_THRESHOLDS:
        point = dict(policy, threshold=threshold)
        pred = predict(probs, **point)
        score = accept.metrics(gold, dict(zip(pred.id, pred.queue)))
        rows.append(dict(point, **score, passed=all(ok for _, _, _, ok in accept.verdicts(score)),
                         selected=threshold == policy['threshold']))
    return pd.DataFrame(rows)


def train_and_score():
    train = pd.read_csv(settings.TRAIN)
    oos = pd.read_csv(settings.OOS_TRAIN).assign(category=OOS)
    train = pd.concat([train, oos], ignore_index=True)
    val = pd.read_csv(settings.VAL)
    if set(train.text.map(accept.norm)) & set(val.text.map(accept.norm)):
        raise ValueError('Training and validation texts overlap')
    bundle, history = fit(train, val)
    model_path = Path(settings.NEURAL_MODEL)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent, prefix='neural-') as stage:
        candidate = Path(stage) / 'model.pt'
        torch.save(bundle, candidate)
        model, bundle = load_model(candidate)
        probs = probabilities(model, bundle, val)
        pred = predict(probs, **bundle['policy'])
        gold = accept.load_gold(settings.VAL)
        score = accept.summary(accept.metrics(gold, dict(zip(pred.id, pred.queue))))
        if not (score['all_terms_pass'] and score['cost'] < settings.NEURAL_BASELINE_COST
                and score['fraud_missed'] == 0 and score['oos_auto'] <= 4):
            raise SystemExit(f'Candidate misses the validation target: {score}')
        candidate.replace(model_path)

    folder = Path(settings.NEURAL_RESULTS)
    folder.mkdir(parents=True, exist_ok=True)
    history.to_csv(folder / 'loss.csv', index=False)
    threshold_curve(probs, gold, bundle['policy']).to_csv(folder / 'sweep.csv', index=False)
    output = Path(settings.VAL_RESULTS) / 'neural.csv'
    pred.to_csv(output, index=False)
    baseline.score(settings.VAL, output, output.with_suffix('.json'))
    for name, filename in [('a', settings.FIELD_A), ('b', 'data/field_b.csv')]:
        field = pd.read_csv(filename)
        if field.empty:
            continue
        out = Path(settings.FIELD_RESULTS) / f'{name}_neural.csv'
        out.parent.mkdir(parents=True, exist_ok=True)
        predict(probabilities(model, bundle, field), **bundle['policy']).to_csv(out, index=False)
        baseline.score(filename, out, out.with_suffix('.json'))


def charts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    folder = Path(settings.NEURAL_RESULTS)
    loss = pd.read_csv(folder / 'loss.csv')
    ax = loss.plot(x='epoch', y=['train_loss', 'val_loss'], marker='.')
    ax.set(ylabel='Cross-entropy', title='Neural training and validation loss')
    ax.figure.tight_layout()
    ax.figure.savefig(folder / 'loss.png', dpi=140)
    plt.close(ax.figure)

    table = pd.read_csv(folder / 'sweep.csv')
    ax = table.plot(x='threshold', y='cost', marker='o', label='Neural')
    passing = table[table.passed]
    ax.scatter(passing.threshold, passing.cost, facecolors='none', edgecolors='green',
               s=75, zorder=3, label='Five terms pass')
    ax.axhline(settings.NEURAL_BASELINE_COST, color='grey', linestyle='--', label='Grid baseline')
    selected = table.loc[table.selected, 'threshold'].iloc[0]
    ax.axvline(selected, color='black', linestyle=':', label='Selected threshold')
    ax.set(ylabel='Cost per 1,000 (Rs)', title='Validation routing trade-off')
    ax.legend()
    ax.figure.tight_layout()
    ax.figure.savefig(folder / 'tradeoff.png', dpi=140)
    plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'charts'])
    if parser.parse_args().action == 'charts':
        charts()
    else:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        train_and_score()
        charts()


if __name__ == '__main__':
    main()
