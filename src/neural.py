"""A mean-embedding classifier trained with minibatch backpropagation.

Run: python src/neural.py train
     python src/neural.py train --mode oos   (78 classes with designated OOS training data)
     python src/neural.py predict --text "My card was stolen"
     python src/neural.py plot   (or plot --show for desktop windows)
Training uses train.csv and optionally oos_train.csv. Validation chooses the checkpoint and routing point.
"""

import argparse
import copy
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.tokenize import TreebankWordTokenizer
from torch.utils.data import DataLoader, TensorDataset

import settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'client'))
from accept import metrics, norm, summary

TOKENIZER = TreebankWordTokenizer()
QUEUES = settings.QUEUES
PAD, UNK = settings.NEURAL_PAD_ID, settings.NEURAL_UNK_ID
OOS_LABEL, OOS_ID = 'out_of_scope', 77  # append the OOS class after the 77 sorted banking intents


def run_paths(use_oos):
    if use_oos:
        return {'model': ROOT / settings.NEURAL_OOS_MODEL, 'vocab': ROOT / settings.NEURAL_OOS_VOCAB,
                'results': ROOT / settings.NEURAL_OOS_RESULTS, 'val': ROOT / settings.NEURAL_OOS_VAL_RESULTS}
    return {'model': ROOT / settings.NEURAL_MODEL, 'vocab': ROOT / settings.NEURAL_VOCAB,
            'results': ROOT / settings.NEURAL_RESULTS, 'val': ROOT / settings.NEURAL_VAL_RESULTS}


# 1. Text -> tokens -> vocabulary IDs. The tokenizer is reused; only the vocabulary is learned.
def tokenize(text):
    return TOKENIZER.tokenize(str(text).lower().strip())


def build_vocab(texts):
    counts = Counter(token for text in texts for token in tokenize(text))
    tokens = sorted(counts, key=lambda token: (-counts[token], token))
    return {'<PAD>': PAD, '<UNK>': UNK, **{token: i + 2 for i, token in enumerate(tokens)}}


def encode_texts(texts, vocab, max_length):
    rows, lengths, usable = [], [], []
    for text in texts:
        tokens = tokenize(text)[:max_length]
        ids = [vocab.get(token, UNK) for token in tokens]
        # Empty/all-unknown or punctuation-only input must defer, regardless of model bias.
        usable.append(any(token in vocab and any(c.isalnum() for c in token) for token in tokens))
        lengths.append(max(1, len(ids)))
        ids = ids or [UNK]
        rows.append(ids + [PAD] * (max_length - len(ids)))
    return (torch.tensor(rows, dtype=torch.long), torch.tensor(lengths, dtype=torch.long),
            np.array(usable, dtype=bool))


def make_loader(x, lengths, y, batch_size, shuffle=False):
    generator = torch.Generator().manual_seed(settings.NEURAL_SEED)
    return DataLoader(TensorDataset(x, lengths, y), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0)


def prepare_data(use_oos=None):
    use_oos = settings.NEURAL_USE_OOS if use_oos is None else use_oos
    train = pd.read_csv(ROOT / settings.TRAIN, keep_default_na=False)
    val = pd.read_csv(ROOT / settings.VAL, keep_default_na=False)
    assert train.id.is_unique and val.id.is_unique
    assert not set(train.text.map(norm)) & set(val.text.map(norm)), 'Train/validation text overlap'
    assert not set(train.id) & set(val.id), 'Train/validation ID overlap'
    mapping = pd.read_csv(ROOT / settings.INTENT_MAP).set_index('intent')['queue'].to_dict()
    intents = sorted(train.category.unique())
    assert len(intents) == 77 and set(intents) == set(mapping)
    assert train.category.map(mapping).equals(train.queue), 'Training queue/map mismatch'
    if use_oos:
        oos = pd.read_csv(ROOT / settings.OOS_TRAIN, keep_default_na=False)
        assert len(oos) == 100 and (oos.queue == 'OUT_OF_SCOPE').all()
        assert not set(oos.text.map(norm)) & set(val.text.map(norm)), 'OOS train/validation overlap'
        assert not set(oos.text.map(norm)) & set(train.text.map(norm)), 'OOS/banking training conflict'
        oos['id'] = [f'neural_oos_train_{i:04d}' for i in range(len(oos))]
        oos['category'] = OOS_LABEL
        train = pd.concat([train, oos[train.columns]], ignore_index=True)
        assert train.id.is_unique
        intents = intents + [OOS_LABEL]
        mapping = {**mapping, OOS_LABEL: 'OUT_OF_SCOPE'}
    vocab = build_vocab(train.text)
    x_train, lengths_train, _ = encode_texts(train.text, vocab, settings.NEURAL_MAX_LENGTH)
    x_val, lengths_val, usable_val = encode_texts(val.text, vocab, settings.NEURAL_MAX_LENGTH)
    label_ids = {intent: i for i, intent in enumerate(intents)}
    y_train = torch.tensor(train.category.map(label_ids).to_numpy(), dtype=torch.long)
    # A 77-class model cannot score an OOS target; the 78-class model can.
    in_scope = val.queue != 'OUT_OF_SCOPE'
    assert set(val.loc[in_scope, 'category']) <= set(intents)
    loss_rows = np.ones(len(val), dtype=bool) if use_oos else in_scope.to_numpy()
    mask = torch.tensor(loss_rows)
    y_val = torch.tensor(val.loc[loss_rows, 'category'].map(label_ids).to_numpy(), dtype=torch.long)
    train_loader = make_loader(x_train, lengths_train, y_train, settings.NEURAL_BATCH_SIZE, True)
    val_loader = make_loader(x_val[mask], lengths_val[mask], y_val, settings.NEURAL_BATCH_SIZE)
    lengths = [len(tokenize(text)) for text in train.text]
    return {'train': train, 'val': val, 'vocab': vocab, 'intents': intents, 'mapping': mapping,
            'train_loader': train_loader, 'val_loader': val_loader,
            'x_val': x_val, 'lengths_val': lengths_val, 'usable_val': usable_val,
            'use_oos': use_oos,
            'truncated_train': sum(n > settings.NEURAL_MAX_LENGTH for n in lengths)}


# 2. Mean embeddings -> hidden layer -> ReLU -> dropout -> intent logits.
class InboxNetwork(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_classes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        # UNK stays zero because the complete training vocabulary contains every fitting token.
        # It remains in the mean's denominator; only PAD is excluded.
        with torch.no_grad():
            self.embedding.weight[UNK].zero_()
        self.encoder = nn.Linear(embed_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, lengths):
        embeddings = self.embedding(x)
        mask = (x != PAD).unsqueeze(-1)
        pooled = (embeddings * mask).sum(dim=1) / lengths.unsqueeze(1)
        hidden = self.encoder(pooled)
        return self.output(self.dropout(torch.relu(hidden)))  # raw logits for CrossEntropyLoss


# 3. The same forward/loss/backward/update loop as the course notebooks.
def train_one_epoch(model, loader, optimizer, gradient_log=None):
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    gradient_sums = {'embedding': 0.0, 'hidden': 0.0, 'output': 0.0}
    for x_batch, lengths, y_batch in loader:
        optimizer.zero_grad()
        scores = model(x_batch, lengths)
        loss = loss_fn(scores, y_batch)
        loss.backward()
        if gradient_log is not None:
            # Measure gradients before the update. Monitoring does not clip or change them.
            for name, layer in [('embedding', model.embedding), ('hidden', model.encoder), ('output', model.output)]:
                magnitude = layer.weight.grad.norm().item()
                if not np.isfinite(magnitude):
                    raise RuntimeError(f'Non-finite {name} gradient')
                gradient_sums[name] += magnitude
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    if gradient_log is not None:
        gradient_log.update({f'grad_{name}': value / len(loader) for name, value in gradient_sums.items()})
    return total_loss / len(loader.dataset)


def evaluate(model, loader):
    model.eval()
    total_loss, correct, banking_rows = 0.0, 0, 0
    with torch.no_grad():
        for x_batch, lengths, y_batch in loader:
            scores = model(x_batch, lengths)
            total_loss += nn.functional.cross_entropy(scores, y_batch, reduction='sum').item()
            banking = y_batch != OOS_ID
            correct += ((scores.argmax(dim=1) == y_batch) & banking).sum().item()
            banking_rows += banking.sum().item()
    # Always report banking intent accuracy on the same 2,000 messages, even with 78 classes.
    return total_loss / len(loader.dataset), correct / banking_rows if banking_rows else float('nan')


def fit(model, train_loader, val_loader, learning_rate, weight_decay, max_epochs, patience):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    history, best_weights = [], None
    best_loss, patience_loss, wait, best_epoch = float('inf'), float('inf'), 0, 0
    for epoch in range(1, max_epochs + 1):
        gradients = {}
        train_loss = train_one_epoch(model, train_loader, optimizer, gradient_log=gradients)
        val_loss, val_accuracy = evaluate(model, val_loader)
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError('Non-finite loss; inspect data/gradients before continuing')
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss,
                        'val_accuracy': val_accuracy, **gradients})
        print(f'Epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | accuracy {val_accuracy:.1%}', flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if val_loss <= patience_loss - settings.NEURAL_MIN_DELTA:
            patience_loss, wait = val_loss, 0
        else:
            wait += 1
        if wait >= patience:
            break
    model.load_state_dict(best_weights)
    return pd.DataFrame(history), best_epoch


# 4. Intent probabilities -> queue probabilities -> queue or HUMAN.
def queue_probabilities(model, x, lengths, intents, mapping):
    loader = make_loader(x, lengths, torch.zeros(len(x), dtype=torch.long), settings.NEURAL_BATCH_SIZE)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for x_batch, batch_lengths, _ in loader:
            probabilities.append(model(x_batch, batch_lengths).softmax(dim=1).numpy())
    intent_probs = np.concatenate(probabilities)
    queue_probs = np.column_stack([intent_probs[:, [i for i, intent in enumerate(intents)
                                                  if mapping[intent] == q]].sum(axis=1) for q in QUEUES])
    if OOS_LABEL in intents:
        # Do not renormalise the seven queues: OOS must retain its probability mass.
        queue_probs = np.column_stack([queue_probs, intent_probs[:, intents.index(OOS_LABEL)]])
    return queue_probs


def route(probs, usable, threshold, fraud_rule, fraud_rule_p):
    queue_probs = probs[:, :len(QUEUES)]
    top = np.array(QUEUES)[queue_probs.argmax(axis=1)]
    fraud = probs[:, QUEUES.index('FRAUD')]
    pred = np.where(queue_probs.max(axis=1) >= threshold, top, 'HUMAN')
    if fraud_rule == 'to_fraud':
        pred = np.where(fraud >= fraud_rule_p, 'FRAUD', pred)
    elif fraud_rule == 'to_human':
        pred = np.where((fraud >= fraud_rule_p) & (top != 'FRAUD'), 'HUMAN', pred)
    if probs.shape[1] == len(QUEUES) + 1:
        pred = np.where(probs[:, -1] > queue_probs.max(axis=1), 'HUMAN', pred)
    return np.where(usable, pred, 'HUMAN')


def choose_policy(probs, usable, gold, reference_score=None):
    rows = []
    for threshold in settings.NEURAL_THRESHOLDS:
        for rule, probability in settings.NEURAL_FRAUD_RULES:
            pred = route(probs, usable, threshold, rule, probability)
            measured = metrics(gold, dict(zip(gold, pred)))
            scored = summary(measured)
            rows.append({'threshold': float(threshold), 'fraud_rule': rule, 'fraud_rule_p': probability,
                         **measured, 'all_terms_pass': scored['all_terms_pass'],
                         'failed_terms': sum(v is False for v in scored['terms'].values())})
    sweep = pd.DataFrame(rows).sort_values(['failed_terms', 'cost', 'fraud_missed', 'oos_auto'], kind='stable')
    chosen = sweep.iloc[0]
    selection = 'cost_only'
    if reference_score is not None:
        # Target OOS improvement without buying it with worse fraud safety or higher cost.
        eligible = sweep[sweep.all_terms_pass & (sweep.oos_auto < reference_score['oos_auto'])
                         & (sweep.fraud_missed <= reference_score['fraud_missed'])
                         & (sweep.cost <= reference_score['cost'])]
        if len(eligible):
            chosen = eligible.iloc[0]
            selection = 'oos_improvement_within_reference_cost'
    policy = {k: chosen[k].item() if isinstance(chosen[k], np.generic) else chosen[k]
              for k in ['threshold', 'fraud_rule', 'fraud_rule_p']}
    policy['status'] = 'qualifying' if chosen.all_terms_pass else 'diagnostic_fallback'
    policy['selection'] = selection
    return policy, sweep


def save_scores(gold, pred, path):
    scored = summary(metrics(gold, dict(zip(gold, pred))))
    path.write_text(json.dumps(scored, indent=2) + '\n')
    return scored


def plot_loss(history, path, title, show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.epoch, history.train_loss, label='Training')
    axes[0].plot(history.epoch, history.val_loss, label='Validation')
    best = history.loc[history.val_loss.idxmin()]
    axes[0].scatter(best.epoch, best.val_loss, color='black', label=f'Best checkpoint: epoch {int(best.epoch)}')
    axes[0].set(xlabel='Epoch', ylabel='Cross-entropy loss', title=title)
    axes[1].plot(history.epoch, 100 * history.val_accuracy, label='In-scope validation')
    axes[1].set(xlabel='Epoch', ylabel='Intent accuracy (%)', title='Validation accuracy')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    gradient_fig, ax = plt.subplots(figsize=(8, 4))
    for column, label in [('grad_embedding', 'Embedding'), ('grad_hidden', 'Hidden'), ('grad_output', 'Output')]:
        ax.plot(history.epoch, history[column], label=label)
    ax.set(xlabel='Epoch', ylabel='Mean minibatch gradient L2 norm', title='Weight-gradient diagnostics')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3)
    gradient_fig.tight_layout()
    gradient_fig.savefig(path.with_name('gradient_norms.png'), dpi=120)
    if show:
        plt.show()
    plt.close('all')


# 5. One reproducible run. No calibration split, no field/test access and no hidden training in prediction.
def train_model(use_oos=None):
    use_oos = settings.NEURAL_USE_OOS if use_oos is None else use_oos
    reference_score = None
    if use_oos:
        reference_path = run_paths(False)['val'] / 'score.json'
        if not reference_path.exists():
            raise FileNotFoundError('Create the reference first: python src/neural.py train --mode banking')
        reference_score = json.loads(reference_path.read_text())
    random.seed(settings.NEURAL_SEED)
    np.random.seed(settings.NEURAL_SEED)
    torch.manual_seed(settings.NEURAL_SEED)
    torch.set_num_threads(settings.NEURAL_NUM_THREADS)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    data = prepare_data(use_oos)
    paths = run_paths(use_oos)
    name = 'mean_oos' if use_oos else 'mean'
    config = {'vocab_size': len(data['vocab']), 'embed_dim': settings.NEURAL_EMBED_DIM,
              'hidden_dim': settings.NEURAL_HIDDEN_DIM, 'n_classes': len(data['intents']),
              'dropout': settings.NEURAL_DROPOUT}
    print(f"\n{name.upper()}: {len(data['train'])} train, {len(data['val_loader'].dataset)} validation-loss rows, "
          f"{len(data['val'])} routing rows, {len(data['vocab'])} vocabulary entries", flush=True)
    # Separate diagnostic model; reset seed afterwards so it cannot affect full training.
    sanity = sanity_check(config, data['train_loader'])
    torch.manual_seed(settings.NEURAL_SEED)
    model = InboxNetwork(**config)
    history, best_epoch = fit(model, data['train_loader'], data['val_loader'], settings.NEURAL_LR,
                              settings.NEURAL_WEIGHT_DECAY, settings.NEURAL_MAX_EPOCHS, settings.NEURAL_PATIENCE)
    probs = queue_probabilities(model, data['x_val'], data['lengths_val'], data['intents'], data['mapping'])
    gold = dict(zip(data['val'].id, data['val'].queue))
    policy, sweep = choose_policy(probs, data['usable_val'], gold, reference_score)
    pred = route(probs, data['usable_val'], policy['threshold'], policy['fraud_rule'], policy['fraud_rule_p'])
    out = paths['val']
    out.mkdir(parents=True, exist_ok=True)
    columns = QUEUES + (['OUT_OF_SCOPE'] if use_oos else [])
    pd.DataFrame({'id': data['val'].id, **{q: probs[:, i] for i, q in enumerate(columns)}}).to_csv(out / 'probabilities.csv', index=False)
    pd.DataFrame({'id': data['val'].id, 'queue': pred, 'confidence': probs[:, :len(QUEUES)].max(axis=1)}).to_csv(out / 'predictions.csv', index=False)
    sweep.to_csv(out / 'sweep.csv', index=False)
    scored = save_scores(gold, pred, out / 'score.json')
    model_path = paths['model']
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'config': config, 'intents': data['intents'],
                'mapping': data['mapping'], 'queues': QUEUES, 'policy': policy,
                'max_length': settings.NEURAL_MAX_LENGTH, 'tokenizer': 'TreebankWordTokenizer',
                'lowercase': True, 'vocab': data['vocab'], 'use_oos': use_oos}, model_path)
    paths['vocab'].write_text(json.dumps(data['vocab'], indent=2) + '\n')
    result_dir = paths['results']
    result_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(result_dir / 'loss.csv', index=False)
    plot_loss(history, result_dir / 'loss.png', name)
    result = {'model': name, 'use_oos': use_oos, 'best_epoch': best_epoch, 'stop_epoch': len(history),
              'best_val_loss': float(history.val_loss.min()),
              'intent_accuracy': float(history.loc[history.epoch == best_epoch, 'val_accuracy'].iloc[0]),
              'train_rows': len(data['train']), 'val_loss_rows': len(data['val_loader'].dataset),
              'banking_train_rows': int((data['train'].queue != 'OUT_OF_SCOPE').sum()),
              'oos_train_rows': int((data['train'].queue == 'OUT_OF_SCOPE').sum()),
              'intent_accuracy_rows': int((data['val'].queue != 'OUT_OF_SCOPE').sum()),
              'oos_renormalised': False,
              'validation_loss_scope': 'all banking and OOS' if use_oos else 'banking only',
              'max_length': settings.NEURAL_MAX_LENGTH, 'truncated_train': data['truncated_train'],
              'parameter_count': sum(p.numel() for p in model.parameters()), 'sanity': sanity,
              'config': config, 'learning_rate': settings.NEURAL_LR, 'batch_size': settings.NEURAL_BATCH_SIZE,
              'weight_decay': settings.NEURAL_WEIGHT_DECAY, 'seed': settings.NEURAL_SEED,
              'max_epochs': settings.NEURAL_MAX_EPOCHS, 'patience': settings.NEURAL_PATIENCE,
              'stop_reason': 'epoch_cap' if len(history) == settings.NEURAL_MAX_EPOCHS else 'early_stopping',
              'seconds': round(time.perf_counter() - start, 2), 'policy': policy,
              'passing_points': int(sweep.all_terms_pass.sum()), 'score': scored}
    if use_oos:
        result['reference_score'] = reference_score
    (result_dir / 'run.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f"{name}: best epoch {best_epoch}; val loss {result['best_val_loss']:.4f}; "
          f"{result['passing_points']}/126 passing points; cost Rs {scored['cost']}; {result['seconds']} seconds", flush=True)
    return result


def sanity_check(config, train_loader):
    # Memorisation is a pipeline diagnostic, not validation evidence.
    x, lengths, y = train_loader.dataset.tensors
    # The CSV is ordered by intent: the first 100 rows would be a trivial one-class check.
    selected = torch.randperm(len(y), generator=torch.Generator().manual_seed(settings.NEURAL_SEED))[:settings.NEURAL_SANITY_N]
    loader = make_loader(x[selected], lengths[selected], y[selected], settings.NEURAL_SANITY_N)
    model = InboxNetwork(**{**config, 'dropout': 0.0})
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.NEURAL_SANITY_LR)
    accuracy = 0.0
    for epoch in range(1, settings.NEURAL_SANITY_EPOCHS + 1):
        train_one_epoch(model, loader, optimizer)
        model.eval()
        with torch.no_grad():
            # The diagnostic checks all selected labels, including any OOS examples.
            accuracy = (model(x[selected], lengths[selected]).argmax(dim=1) == y[selected]).float().mean().item()
        if accuracy >= settings.NEURAL_SANITY_TARGET:
            break
    if accuracy < settings.NEURAL_SANITY_TARGET:
        raise RuntimeError(f'Memorisation check failed: {accuracy:.1%}')
    print(f'Sanity check: {accuracy:.1%} on {len(selected)} training messages after {epoch} epochs', flush=True)
    return {'accuracy': accuracy, 'epochs': epoch, 'n': len(selected), 'classes': int(y[selected].unique().numel()),
            'dropout': 0.0, 'learning_rate': settings.NEURAL_SANITY_LR}


def load_model(use_oos=None):
    use_oos = settings.NEURAL_USE_OOS if use_oos is None else use_oos
    checkpoint = torch.load(run_paths(use_oos)['model'], map_location='cpu', weights_only=True)
    model = InboxNetwork(**checkpoint['config'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


def predict_text(text, use_oos=None):
    model, saved = load_model(use_oos)
    x, lengths, usable = encode_texts([text], saved['vocab'], saved['max_length'])
    probs = queue_probabilities(model, x, lengths, saved['intents'], saved['mapping'])
    policy = saved['policy']
    pred = route(probs, usable, policy['threshold'], policy['fraud_rule'], policy['fraud_rule_p'])[0]
    print('Tokens:', tokenize(text))
    print('Queue probabilities:', {q: round(float(probs[0, i]), 4) for i, q in enumerate(QUEUES)})
    if probs.shape[1] > len(QUEUES):
        print('OOS probability:', round(float(probs[0, -1]), 4))
    print('Decision:', pred, '| policy:', policy['status'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'predict', 'plot'])
    parser.add_argument('--text', help='required for predict')
    parser.add_argument('--show', action='store_true', help='plot only: also open desktop windows')
    parser.add_argument('--mode', choices=['banking', 'oos'], help='override the default training-data mode')
    args = parser.parse_args()
    use_oos = settings.NEURAL_USE_OOS if args.mode is None else args.mode == 'oos'
    if args.command == 'train':
        train_model(use_oos)
    elif args.command == 'plot':
        output = run_paths(use_oos)['results']
        plot_loss(pd.read_csv(output / 'loss.csv'), output / 'loss.png', 'Mean-embedding network', args.show)
        print('Saved:', output / 'loss.png', 'and', output / 'gradient_norms.png')
    elif args.text is None:
        parser.error('predict needs --text')
    else:
        predict_text(args.text, use_oos)
