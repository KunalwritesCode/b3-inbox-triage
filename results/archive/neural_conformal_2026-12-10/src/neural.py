# A small PyTorch text classifier for the inbox: the mean of word embeddings, then one linear layer to 77 intents.
# Intent probabilities are summed into the bank's seven queues with the official map, exactly as the baseline does,
# and the same operating point rule (threshold + fraud rule) decides between a queue and HUMAN.
#
# Run from the repository root (decision entry DEC-009; every setting lives in src/settings.py):
#   python src/neural.py partition                 split train.csv into 'fit' (weights, vocabulary) and 'calib' (conformal)
#   python src/neural.py sanity                    can the model memorise 100 fitting messages? (diagnostic only)
#   python src/neural.py train                     train on 'fit', stop on validation loss, save the best model
#   python src/neural.py probs --split val         queue probabilities from the saved model (never trains)
#   python src/neural.py sweep                     126 operating points on the cached validation probabilities
#   python src/neural.py predict --split val       route at the frozen operating point and score with client/accept.py
#   python src/neural.py predict --text "..."      walk one message through tokens, ids, probabilities and decision
#   python src/neural.py plot                      redraw loss.png from loss.csv
#
# Two different "tokenizer" ideas appear below, and they are kept apart on purpose:
#   - the TOKENIZER is reused, not learned: nltk's TreebankWordTokenizer splits text into word strings by fixed rules;
#   - the VOCABULARY is learned: a token -> id table built from the fitting rows only (never calibration,
#     validation or field data). Any token not in it becomes <UNK>.

import argparse
import copy
import hashlib
import itertools
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import nltk
from nltk.tokenize import TreebankWordTokenizer

import settings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from accept import load_gold, metrics, norm, summary, verdicts   # noqa: E402  the client's code, imported unchanged


# ---------------------------------------------------------------------------------------------------------
# 1. Settings and seeds
# ---------------------------------------------------------------------------------------------------------

QUEUES = list(settings.QUEUES)
OOS_CATEGORY = 'out_of_scope'      # the 100 out-of-scope validation rows; not one of the 77 classes
PAD_ID = settings.NEURAL_PAD_ID    # 0, reserved; never produced because batches use offsets, not padding
UNK_ID = settings.NEURAL_UNK_ID    # 1, every token the fitting rows never contained
PAD_TOKEN, UNK_TOKEN = '<PAD>', '<UNK>'
TOKENIZER_NAME = 'nltk.tokenize.TreebankWordTokenizer'
TOKENIZER = TreebankWordTokenizer()   # fixed rules, nothing learned

FRAUD_RULES = [('none', 0.0), ('to_fraud', 0.2), ('to_fraud', 0.3), ('to_fraud', 0.4),
               ('to_human', 0.1), ('to_human', 0.2), ('to_human', 0.3)]
SWEEP_THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)

RESULTS = Path(settings.NEURAL_RESULTS)
LOSS_CSV = RESULTS / 'loss.csv'
LOSS_PNG = RESULTS / 'loss.png'
RUN_METADATA = RESULTS / 'run_metadata.json'
SANITY_JSON = RESULTS / 'sanity_check.json'
PARTITION_SUMMARY = RESULTS / 'partition_summary.json'
VAL_PROBS = Path(settings.VAL_RESULTS) / 'neural_probs.csv'
SWEEP_CSV = Path(settings.VAL_RESULTS) / 'neural_sweep.csv'


def project_path(path):
    # Settings hold paths relative to the repository root. ROOT / an absolute path is that absolute path,
    # so tests can pass files in a temporary folder.
    return ROOT / path


def set_seeds(seed=settings.NEURAL_SEED):
    # Same seed everywhere, deterministic kernels and one CPU thread: a rerun gives the same loss log
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(settings.NEURAL_NUM_THREADS)


def sha256_file(path):
    h = hashlib.sha256()
    with open(project_path(path), 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ids_hash(ids):
    # One fingerprint for a set of message ids (order does not matter)
    return hashlib.sha256('\n'.join(sorted(ids)).encode('utf-8')).hexdigest()


def versions():
    import sklearn
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
            'pandas': pd.__version__, 'nltk': nltk.__version__, 'sklearn': sklearn.__version__}


def write_json(path, data):
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('Saved', path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


# ---------------------------------------------------------------------------------------------------------
# 2. Loading and the fitting / calibration partition of train.csv
# ---------------------------------------------------------------------------------------------------------

def read_messages(path):
    # keep_default_na=False: pandas would otherwise turn a message that reads "NA", "null" or "n/a" into NaN
    return pd.read_csv(project_path(path), keep_default_na=False)


def load_train():
    return read_messages(settings.TRAIN)


def load_val():
    return read_messages(settings.VAL)


def load_intent_map():
    # The client's official map: intent -> queue (77 rows)
    rows = read_messages(settings.INTENT_MAP)
    mapping = dict(zip(rows['intent'], rows['queue']))
    assert set(mapping.values()) <= set(QUEUES), 'the map names a queue outside settings.QUEUES'
    return mapping


def make_partition(train):
    # Group key = the client's leak-check normalisation, so a message and its near-copy (same text after
    # lower-casing and removing punctuation) always land in the same part. Stratified by intent so every intent
    # keeps about 7/8 of its rows for fitting. Fold 0's held-out rows become the calibration set.
    from sklearn.model_selection import StratifiedGroupKFold
    groups = train['text'].map(norm)
    splitter = StratifiedGroupKFold(n_splits=settings.NEURAL_CALIB_FOLDS, shuffle=True,
                                    random_state=settings.NEURAL_SEED)
    _, calib_idx = next(splitter.split(train, train['category'], groups))
    partition = np.full(len(train), 'fit', dtype=object)
    partition[calib_idx] = 'calib'
    part = pd.DataFrame({'id': train['id'].values, 'partition': partition})
    check_partition(train, part)
    return part


def check_partition(train, part):
    assert list(part['id']) == list(train['id']), 'partition must list every train id once, in train order'
    assert part['id'].is_unique, 'duplicate ids in the partition'
    assert set(part['partition']) <= {'fit', 'calib'}
    groups = train['text'].map(norm)
    fit_groups = set(groups[part['partition'].values == 'fit'])
    calib_groups = set(groups[part['partition'].values == 'calib'])
    assert not (fit_groups & calib_groups), 'a normalised text appears in both fit and calib'
    fit_intents = set(train.loc[part['partition'].values == 'fit', 'category'])
    assert fit_intents == set(train['category']), 'some intent has no fitting rows'


def partition_summary(train, part):
    import sklearn
    summary = {'train_rows': int(len(train)), 'train_sha256': sha256_file(settings.TRAIN),
               'sklearn_version': sklearn.__version__,
               'group_key': 'client/accept.py norm(text)',
               'method': f"StratifiedGroupKFold(n_splits={settings.NEURAL_CALIB_FOLDS}, shuffle=True, "
                         f"random_state={settings.NEURAL_SEED}), fold 0 = calib"}
    for name in ['fit', 'calib']:
        rows = train[part['partition'].values == name]
        intent_counts = rows['category'].value_counts()
        summary[name] = {
            'rows': int(len(rows)),
            'groups': int(rows['text'].map(norm).nunique()),
            'intents': int(rows['category'].nunique()),
            'per_queue': {q: int((rows['queue'] == q).sum()) for q in QUEUES},
            'min_intent_count': int(intent_counts.min()),
            'min_intent': sorted(intent_counts[intent_counts == intent_counts.min()].index)[0],
            'max_intent_count': int(intent_counts.max()),
        }
    summary['calib_ids_sha256'] = ids_hash(part.loc[part['partition'] == 'calib', 'id'])
    summary['calib_ids_sha256_definition'] = 'sha256 of "\\n".join(sorted calib ids), UTF-8'
    return summary


def load_partition(train):
    # Returns (fitting rows, calibration ids). Refuses a partition that does not match train.csv row for row.
    # Only the calibration IDS leave this function: training never sees calibration texts (they belong to
    # src/conformal.py, after the operating point is frozen).
    part = read_messages(settings.NEURAL_PARTITION)
    check_partition(train, part)
    fit = train[part['partition'].values == 'fit'].reset_index(drop=True)
    calib_ids = list(part.loc[part['partition'] == 'calib', 'id'])
    return fit, calib_ids


# ---------------------------------------------------------------------------------------------------------
# 3. Tokenising (the reused, rule-based TreebankWordTokenizer; nothing is learned here)
# ---------------------------------------------------------------------------------------------------------

def preprocess(text):
    # Missing text (None / NaN) becomes "", then lower-case and trim. No stop-word removal, no apostrophe stripping.
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return ''
    text = str(text)
    if settings.NEURAL_LOWERCASE:
        text = text.lower()
    return text.strip()


def tokenize(text):
    # Treebank splits contractions ("don't" -> "do", "n't") and punctuation. It was written for single sentences:
    # only a message-final period is split off, so a period inside a message stays attached ("card." != "card").
    return TOKENIZER.tokenize(preprocess(text))


# ---------------------------------------------------------------------------------------------------------
# 4. Vocabulary (learned from the fitting rows only) and encoding
# ---------------------------------------------------------------------------------------------------------

def build_vocab(token_lists, min_count=settings.NEURAL_MIN_COUNT):
    # Deterministic order: most frequent first, ties broken alphabetically. <PAD> = 0, <UNK> = 1, tokens from 2.
    counts = Counter(tok for tokens in token_lists for tok in tokens)
    kept = sorted((tok for tok, c in counts.items() if c >= min_count), key=lambda tok: (-counts[tok], tok))
    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for tok in kept:
        vocab[tok] = len(vocab)
    return vocab


def encode(tokens, vocab):
    # Unseen tokens -> <UNK>. An empty message is treated as one unknown word, so every bag has at least one id
    # and offsets stay simple. The model leaves <UNK> out of the mean (padding_idx), so [UNK, t] acts like [t]
    # and [UNK] alone gives the zero vector. No truncation is needed.
    if len(tokens) == 0:
        return [UNK_ID]
    return [vocab.get(tok, UNK_ID) for tok in tokens]


def token_flags(tokens, vocab):
    n_unknown = sum(1 for tok in tokens if tok not in vocab)
    return {'n_tokens': len(tokens), 'n_unknown': n_unknown,
            'all_unknown': len(tokens) == 0 or n_unknown == len(tokens)}


def encode_texts(texts, vocab):
    # Returns (list of id lists, DataFrame of n_tokens / n_unknown / all_unknown), one entry per text
    token_lists = [tokenize(t) for t in texts]
    encoded = [encode(tokens, vocab) for tokens in token_lists]
    flags = pd.DataFrame([token_flags(tokens, vocab) for tokens in token_lists],
                         columns=['n_tokens', 'n_unknown', 'all_unknown'])
    return encoded, flags


def encode_labels(categories, intents):
    # Class id = position in the sorted intent list. An out-of-scope row has no class id: KeyError on purpose.
    index = {intent: i for i, intent in enumerate(intents)}
    return [index[c] for c in categories]


def text_stats(flags):
    # Message length in tokens and unknown-token rate for one set (reporting only)
    n = flags['n_tokens']
    total = int(n.sum())
    return {'messages': int(len(flags)), 'tokens': total,
            'len_mean': round(float(n.mean()), 2), 'len_median': float(n.median()),
            'len_p95': float(np.percentile(n, 95)), 'len_max': int(n.max()),
            'unk_tokens': int(flags['n_unknown'].sum()),
            'unk_rate': round(float(flags['n_unknown'].sum()) / total, 5) if total else None,
            'all_unknown_messages': int(flags['all_unknown'].sum())}


# ---------------------------------------------------------------------------------------------------------
# 5. Batching: no padding. A batch is one flat tensor of ids plus the offset where each message starts.
# ---------------------------------------------------------------------------------------------------------

class MessageDataset(Dataset):
    def __init__(self, encoded, labels):
        assert len(encoded) == len(labels)
        self.encoded = encoded     # list of id lists (lengths differ)
        self.labels = labels       # list of class ids; -1 where there is no label (out of scope, new text)

    def __len__(self):
        return len(self.encoded)

    def __getitem__(self, i):
        return self.encoded[i], self.labels[i]


def collate_batch(batch):
    # Messages [[5, 9, 2], [7, 3]] become token_ids [5, 9, 2, 7, 3] and offsets [0, 3]:
    # offsets[k] = number of ids before message k = cumulative sum of the earlier lengths.
    id_lists = [ids for ids, _ in batch]
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    lengths = torch.tensor([len(ids) for ids in id_lists], dtype=torch.long)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]])
    token_ids = torch.tensor([i for ids in id_lists for i in ids], dtype=torch.long)
    return token_ids, offsets, labels


def make_loader(encoded, labels, batch_size=settings.NEURAL_BATCH_SIZE, shuffle=False, seed=settings.NEURAL_SEED):
    # Shuffling draws from its own seeded generator, so the batch order does not depend on other random calls
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(MessageDataset(encoded, labels), batch_size=batch_size, shuffle=shuffle,
                      generator=generator, collate_fn=collate_batch, num_workers=0)


# ---------------------------------------------------------------------------------------------------------
# 6. The model
# ---------------------------------------------------------------------------------------------------------

class MeanEmbeddingClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_classes, dropout):
        super().__init__()
        # One 100-number vector per vocabulary entry; EmbeddingBag looks them up and averages each message's bag.
        # padding_idx=UNK_ID (design amendment A1): unknown tokens are left out of the mean, and their row stays
        # at zero with no gradient. A bag of only unknown tokens (or an empty message, encoded as [UNK]) becomes
        # the zero vector, so its logits are just the linear layer's bias: near-prior, low-confidence output.
        # (Otherwise the UNK row would get no loss gradient and only shrink under weight decay, by an amount
        # that depends on how long training ran.) PAD (row 0) is reserved and never looked up.
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, mode='mean', padding_idx=UNK_ID)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, n_classes)

    def forward(self, token_ids, offsets):
        # token_ids: [total ids in batch], offsets: [batch] -> message vectors [batch, embed_dim]
        message_vectors = self.embedding(token_ids, offsets)
        message_vectors = self.dropout(message_vectors)
        return self.fc(message_vectors)    # logits [batch, n_classes]; softmax is applied only after the loss


def model_config(vocab_size, n_classes, dropout=settings.NEURAL_DROPOUT):
    return {'vocab_size': int(vocab_size), 'embed_dim': settings.NEURAL_EMBED_DIM,
            'n_classes': int(n_classes), 'dropout': float(dropout)}


# ---------------------------------------------------------------------------------------------------------
# 7. Training and evaluation loops
# ---------------------------------------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()                                  # dropout on
    total_loss, total_n = 0.0, 0
    for token_ids, offsets, labels in loader:
        optimizer.zero_grad()
        logits = model(token_ids, offsets)
        loss = loss_fn(logits, labels)             # CrossEntropyLoss: mean over this batch, takes raw logits
        loss.backward()
        optimizer.step()
        # The last batch is smaller, so each batch mean counts by its size: the epoch loss is a per-message mean
        total_loss += loss.item() * len(labels)
        total_n += len(labels)
    return total_loss / total_n


def predict_logits(model, loader):
    model.eval()                                   # dropout off
    all_logits, all_labels = [], []
    with torch.no_grad():
        for token_ids, offsets, labels in loader:
            all_logits.append(model(token_ids, offsets))
            all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def top_queue_confidence(logits, queue_matrix):
    # Mean probability of the top queue: a sign of how sure the model is (reported, never used to choose)
    queue_probs = torch.softmax(logits.double(), dim=1) @ queue_matrix
    return float(queue_probs.max(dim=1).values.mean())


def evaluate(model, loader, queue_matrix):
    # Every row needs a real class id, so call this only with in-scope (Banking77) rows
    logits, labels = predict_logits(model, loader)
    assert (labels >= 0).all(), 'evaluate() got rows without a class id (out-of-scope rows?)'
    loss = nn.functional.cross_entropy(logits, labels).item()    # mean over all rows at once
    acc = float((logits.argmax(dim=1) == labels).float().mean())
    return {'loss': loss, 'acc': acc, 'queue_conf': top_queue_confidence(logits, queue_matrix), 'n': len(labels)}


def snapshot_weights(model):
    # A deep copy: later optimiser steps change the model's tensors in place, and a plain state_dict()
    # would only hold references to them
    return copy.deepcopy(model.state_dict())


def fit_model(model, optimizer, train_loader, val_loader, oos_loader, queue_matrix,
              max_epochs=settings.NEURAL_MAX_EPOCHS, patience=settings.NEURAL_PATIENCE,
              min_delta=settings.NEURAL_MIN_DELTA):
    loss_fn = nn.CrossEntropyLoss()
    log, best_state = [], None
    state = {'best_loss': math.inf, 'best_epoch': 0, 'wait': 0}
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val = evaluate(model, val_loader, queue_matrix)
        if not (math.isfinite(train_loss) and math.isfinite(val['loss'])):
            # Without this, a NaN loss is never "best" and training would end in load_state_dict(None)
            raise RuntimeError(f"epoch {epoch}: non-finite loss (train {train_loss}, validation {val['loss']}); "
                               'training stopped, nothing saved')
        oos_logits, _ = predict_logits(model, oos_loader)
        oos_conf = top_queue_confidence(oos_logits, queue_matrix)
        step = stopping_rule(state['best_loss'], state['wait'], val['loss'], epoch, max_epochs, patience, min_delta)
        if step['is_best']:
            best_state = snapshot_weights(model)
            state['best_epoch'] = epoch
        state['best_loss'], state['wait'] = step['best_loss'], step['wait']
        seconds = time.perf_counter() - start
        log.append({'epoch': epoch, 'train_loss': round(train_loss, 6), 'val_loss': round(val['loss'], 6),
                    'val_acc': round(val['acc'], 6), 'val_queue_conf': round(val['queue_conf'], 6),
                    'oos_queue_conf': round(oos_conf, 6), 'seconds': round(seconds, 3),
                    'is_best': step['is_best'], 'best_epoch': state['best_epoch'], 'wait': state['wait']})
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val['loss']:.4f} (n={val['n']}) | "
              f"val acc {val['acc']:.4f} | queue conf B77 {val['queue_conf']:.3f} OOS {oos_conf:.3f} | "
              f"{seconds:.1f}s | best {state['best_epoch']} wait {state['wait']}")
        if step['stop']:
            break
    model.load_state_dict(best_state)              # restore the epoch with the lowest validation loss
    return {'log': log, 'best_epoch': state['best_epoch'], 'best_val_loss': state['best_loss'],
            'stop_epoch': epoch, 'stop_reason': step['reason']}


# ---------------------------------------------------------------------------------------------------------
# 8. Stopping rule (written before training; a pure function so it can be unit-tested)
# ---------------------------------------------------------------------------------------------------------

def stopping_rule(best_loss, wait, val_loss, epoch, max_epochs=settings.NEURAL_MAX_EPOCHS,
                  patience=settings.NEURAL_PATIENCE, min_delta=settings.NEURAL_MIN_DELTA):
    # best_loss: the lowest validation loss before this epoch (inf before epoch 1); wait: epochs without improvement.
    # - Best checkpoint: any decrease, however small, makes this epoch the new best.
    # - Patience: the epoch "improves" only if it beats the previous lowest loss by at least min_delta.
    #   So a tiny decrease moves the best epoch but still counts as a non-improving epoch.
    is_best = val_loss < best_loss
    improved = val_loss <= best_loss - min_delta
    wait = 0 if improved else wait + 1
    reason = None
    if wait >= patience:
        reason = 'patience'
    elif epoch >= max_epochs:
        reason = 'max_epochs'
    return {'is_best': is_best, 'improved': improved, 'wait': wait, 'best_loss': min(best_loss, val_loss),
            'stop': reason is not None, 'reason': reason}


# ---------------------------------------------------------------------------------------------------------
# 9. Saving and loading (only plain types and tensors, so torch.load(weights_only=True) can read the file)
# ---------------------------------------------------------------------------------------------------------

def save_vocab(vocab, path, n_fit_messages):
    data = {'token_to_id': vocab, 'pad_id': PAD_ID, 'unk_id': UNK_ID, 'pad_token': PAD_TOKEN,
            'unk_token': UNK_TOKEN, 'lowercase': settings.NEURAL_LOWERCASE, 'tokenizer': TOKENIZER_NAME,
            'nltk_version': str(nltk.__version__), 'min_count': settings.NEURAL_MIN_COUNT,
            'n_fit_messages': int(n_fit_messages),
            'note': 'learned token-to-id vocabulary from the fitting rows only; the tokenizer itself is reused'}
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return sha256_file(path)


def save_model(path, model, config, intents, intent_to_queue, vocab_sha256, extra):
    checkpoint = {
        'state_dict': {k: v.detach().clone() for k, v in model.state_dict().items()},
        'model_config': config,
        'model_class': 'MeanEmbeddingClassifier',
        'intents': list(intents),
        'queues': list(QUEUES),
        'intent_to_queue': {i: intent_to_queue[i] for i in intents},
        'map_sha256': sha256_file(settings.INTENT_MAP),
        'preprocessing': {'none_nan_to_empty': True, 'lowercase': settings.NEURAL_LOWERCASE, 'strip': True,
                          'empty_message': 'one <UNK> id'},
        'tokenizer': TOKENIZER_NAME,
        'nltk_version': str(nltk.__version__),
        'torch_version': str(torch.__version__),   # TorchVersion is not a plain str for weights_only
        'vocab_sha256': vocab_sha256,
    }
    checkpoint.update(extra)
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return sha256_file(path)


def load_saved_model(model_path=settings.NEURAL_MODEL, vocab_path=settings.NEURAL_VOCAB):
    # Reads only the .pt file, the vocabulary file and the client's map (to check its hash).
    # Never reads train, validation or partition data.
    checkpoint = torch.load(project_path(model_path), map_location='cpu', weights_only=True)
    vocab_sha = sha256_file(vocab_path)
    if vocab_sha != checkpoint['vocab_sha256']:
        raise ValueError(f"{vocab_path} has sha256 {vocab_sha[:12]}..., but the model was trained with "
                         f"{checkpoint['vocab_sha256'][:12]}...: wrong vocabulary file")
    map_sha = sha256_file(settings.INTENT_MAP)
    if map_sha != checkpoint['map_sha256']:
        raise ValueError(f"{settings.INTENT_MAP} changed since training (sha256 {map_sha[:12]}...)")
    if checkpoint['queues'] != QUEUES:
        raise ValueError('queue order in the model differs from settings.QUEUES')
    vocab_file = json.loads(project_path(vocab_path).read_text(encoding='utf-8'))
    model = MeanEmbeddingClassifier(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    intents = checkpoint['intents']
    return {'model': model, 'vocab': vocab_file['token_to_id'], 'intents': intents, 'queues': checkpoint['queues'],
            'intent_to_queue': checkpoint['intent_to_queue'],
            'queue_matrix': build_queue_matrix(intents, checkpoint['queues'], checkpoint['intent_to_queue']),
            'model_sha256': sha256_file(model_path), 'vocab_sha256': vocab_sha, 'map_sha256': map_sha,
            'partition_sha256': checkpoint.get('partition_sha256'),
            'calib_ids_sha256': checkpoint.get('calib_ids_sha256'),
            'metadata': {k: v for k, v in checkpoint.items() if k != 'state_dict'}}


# ---------------------------------------------------------------------------------------------------------
# 10. Inference: intent probabilities -> queue probabilities -> queue or HUMAN
# ---------------------------------------------------------------------------------------------------------

def build_queue_matrix(intents, queues, intent_to_queue):
    # M[i, q] = 1 if intent i belongs to queue q, else 0: shape [77, 7], one 1 per row.
    # intent_probs [batch, 77] @ M [77, 7] = queue_probs [batch, 7]: each column adds up its intents' probabilities.
    matrix = torch.zeros(len(intents), len(queues), dtype=torch.float64)
    for i, intent in enumerate(intents):
        matrix[i, queues.index(intent_to_queue[intent])] = 1.0
    return matrix


def queue_probabilities(bundle, texts):
    # One row per text (same order and, for a Series, the same index): 7 queue probabilities plus diagnostics.
    # Uses the saved model only: never trains, never reads train or calibration files.
    index = texts.index if isinstance(texts, pd.Series) else pd.RangeIndex(len(texts))
    encoded, flags = encode_texts(list(texts), bundle['vocab'])
    loader = make_loader(encoded, [-1] * len(encoded), shuffle=False)
    logits, _ = predict_logits(bundle['model'], loader)
    intent_probs = torch.softmax(logits.double(), dim=1)      # softmax only here, for routing (not before the loss)
    queue_probs = intent_probs @ bundle['queue_matrix']
    top_prob, top_idx = intent_probs.max(dim=1)
    out = pd.DataFrame(queue_probs.numpy(), columns=bundle['queues'], index=index)
    out['top_intent'] = [bundle['intents'][i] for i in top_idx.tolist()]
    out['top_intent_prob'] = top_prob.numpy()
    for col in ['n_tokens', 'n_unknown', 'all_unknown']:
        out[col] = flags[col].values
    return out


def route(probs, threshold, fraud_rule, fraud_rule_p):
    # Same rule as baseline.route (tested equal). There is deliberately NO all_unknown guard here (amendment A2):
    # an empty or all-unknown message gets the bias-only probabilities and is routed by the same rule as any
    # other message (HUMAN only if those fall below the threshold). The conformal gate adds the guard.
    #   top queue probability below threshold -> HUMAN
    #   to_fraud: FRAUD probability >= fraud_rule_p -> FRAUD
    #   to_human: FRAUD probability >= fraud_rule_p while the top queue is not FRAUD -> HUMAN
    top_queue = probs[QUEUES].astype(float).idxmax(axis=1)
    confidence = probs[QUEUES].max(axis=1)
    pred = np.where(confidence >= threshold, top_queue, 'HUMAN')
    if fraud_rule == 'to_fraud':
        pred = np.where(probs['FRAUD'] >= fraud_rule_p, 'FRAUD', pred)
    if fraud_rule == 'to_human':
        pred = np.where((probs['FRAUD'] >= fraud_rule_p) & (top_queue != 'FRAUD'), 'HUMAN', pred)
    return pd.Series(pred, index=probs.index)


def routed_confidence(probs, routed):
    # Probability of the queue the message was sent to; for HUMAN, the top queue probability
    top = probs[QUEUES].max(axis=1).values
    own = [probs.iloc[k][q] if q != 'HUMAN' else top[k] for k, q in enumerate(routed)]
    return np.array(own, dtype=float)


# ---------------------------------------------------------------------------------------------------------
# 11. Operating-point sweep on the cached validation probabilities (no retraining)
# ---------------------------------------------------------------------------------------------------------

TERM_COLUMNS = ['term_fraud_missed', 'term_oos_auto', 'term_misroute', 'term_auto_share', 'term_cost']


def sweep_points(probs, gold):
    assert set(probs['id']) == set(gold), 'probabilities and gold labels cover different ids'
    rows = []
    for order, (threshold, (rule, rule_p)) in enumerate(itertools.product(SWEEP_THRESHOLDS, FRAUD_RULES)):
        pred = route(probs, threshold, rule, rule_p)
        m = metrics(gold, dict(zip(probs['id'], pred)))
        terms = [ok for _, _, _, ok in verdicts(m)]          # the client's own pass/fail per term
        row = {'grid_order': order, 'threshold': float(threshold), 'fraud_rule': rule, 'fraud_rule_p': rule_p,
               **m, 'auto_pct': 100 * m['auto'] / m['n'],
               'mis_pct': 100 * m['mis'] / m['auto'] if m['auto'] else 0.0}
        row.update(dict(zip(TERM_COLUMNS, terms)))
        row['is_pass'] = summary(m)['all_terms_pass']         # the client's verdict; None terms are skipped
        rows.append(row)
    return pd.DataFrame(rows)


def rank_points(sweep):
    # Tie-break: cost (unrounded), then fewer fraud missed, then fewer OOS auto-routed, then grid order
    return sweep.sort_values(['cost', 'fraud_missed', 'oos_auto', 'grid_order'])


def print_sweep(sweep):
    show = ['threshold', 'fraud_rule', 'fraud_rule_p', 'auto', 'auto_pct', 'mis', 'mis_pct', 'fraud_missed',
            'oos_auto', 'humans', 'cost']
    passing = rank_points(sweep[sweep['is_pass']])
    print(f"Passing operating points: {len(passing)} of {len(sweep)}")
    if len(passing):
        print('Cheapest passing point:')
        print(passing.head(1)[show].round(2).to_string(index=False))
        print('Next passing points (alternatives):')
        print(passing.iloc[1:6][show].round(2).to_string(index=False))
        print('Cheapest passing point for each fraud rule:')
        per_rule = passing.groupby(['fraud_rule', 'fraud_rule_p'], sort=False).head(1)
        print(per_rule[show].round(2).to_string(index=False))
    else:
        print('No operating point passes every client term. Cheapest points and the terms they fail:')
        for _, row in rank_points(sweep).head(8).iterrows():
            failed = [t for t in TERM_COLUMNS if row[t] is False or row[t] == False]   # noqa: E712
            print(f"  threshold {row['threshold']:.2f} {row['fraud_rule']} {row['fraud_rule_p']}: "
                  f"cost Rs {row['cost']:,.0f}, fails {', '.join(failed)}")
    at70 = sweep[sweep['auto'] >= 0.70 * sweep['n']]
    if len(at70):
        print(f"Lowest OOS auto-routed among points with >= 70% automation: {int(at70['oos_auto'].min())} "
              f"of {int(sweep['oos'].iloc[0])}")


# ---------------------------------------------------------------------------------------------------------
# 12. Probabilities, predictions and scoring with the client's scorer
# ---------------------------------------------------------------------------------------------------------

SPLITS = {
    'val': {'data': settings.VAL, 'probs': VAL_PROBS, 'pred': Path(settings.VAL_RESULTS) / 'neural.csv',
            'json': Path(settings.VAL_RESULTS) / 'neural.json'},
    'field_a': {'data': settings.FIELD_A, 'probs': Path(settings.FIELD_RESULTS) / 'a_neural_probs.csv',
                'pred': Path(settings.FIELD_RESULTS) / 'a_neural.csv',
                'json': Path(settings.FIELD_RESULTS) / 'a_neural.json'},
}


def split_probabilities(bundle, split):
    df = read_messages(SPLITS[split]['data'])
    probs = queue_probabilities(bundle, df['text'])
    probs.insert(0, 'id', df['id'].values)
    return probs


def repo_relative(path):
    # 'results/val/neural.csv' rather than '/Users/.../results/val/neural.csv' (the scorer copies paths into its JSON)
    full = project_path(path).resolve()
    return str(full.relative_to(ROOT)) if full.is_relative_to(ROOT) else str(full)


def score(gold_path, pred_path, out_path):
    # The client's script, unchanged, produces the numbers. It runs from the repository root with relative paths.
    subprocess.run([sys.executable, 'client/accept.py', 'score', '--gold', repo_relative(gold_path),
                    '--pred', repo_relative(pred_path), '--out', repo_relative(out_path)], check=True, cwd=ROOT)


# ---------------------------------------------------------------------------------------------------------
# 13. Loss curve
# ---------------------------------------------------------------------------------------------------------

def plot_loss(loss_csv=LOSS_CSV, out_png=LOSS_PNG, title='Mean-embedding classifier: loss per epoch'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    log = pd.read_csv(project_path(loss_csv))
    best_epoch = int(log['best_epoch'].iloc[-1])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(log['epoch'], log['train_loss'], marker='o', ms=3, label='train loss (fit rows, dropout on)')
    ax.plot(log['epoch'], log['val_loss'], marker='o', ms=3, label='validation loss (2,000 Banking77 rows)')
    ax.axvline(best_epoch, color='grey', linestyle='--', label=f'best epoch {best_epoch} (weights kept)')
    ax.set_xlabel('epoch')
    ax.set_ylabel('cross-entropy loss')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(project_path(out_png), dpi=120)
    plt.close(fig)
    print('Saved', out_png)


# ---------------------------------------------------------------------------------------------------------
# 14. Commands
# ---------------------------------------------------------------------------------------------------------

def cmd_partition(args):
    train = load_train()
    part = make_partition(train)
    out = project_path(settings.NEURAL_PARTITION)
    part.to_csv(out, index=False, lineterminator='\n')
    summary = partition_summary(train, part)
    summary['partition_sha256'] = sha256_file(out)
    print('Saved', settings.NEURAL_PARTITION)
    for name in ['fit', 'calib']:
        s = summary[name]
        print(f"{name:5s}: {s['rows']} rows, {s['groups']} groups, {s['intents']} intents, "
              f"intent counts {s['min_intent_count']}..{s['max_intent_count']} (min: {s['min_intent']})")
        print('       per queue:', s['per_queue'])
    print('calib ids sha256:', summary['calib_ids_sha256'])
    print('partition sha256:', summary['partition_sha256'])
    write_json(PARTITION_SUMMARY, summary)


def prepare_data():
    # Everything training needs, with the vocabulary built from the fitting rows before anything else is encoded
    train = load_train()
    fit, calib_ids = load_partition(train)
    val = load_val()
    assert not set(fit['id']) & set(val['id']), 'a validation id is among the fitting rows'
    intent_to_queue = load_intent_map()
    intents = sorted(fit['category'].unique())
    assert intents == sorted(intent_to_queue), 'fitting intents differ from the client map'
    assert len(intents) == 77
    vocab = build_vocab([tokenize(t) for t in fit['text']])
    val_b77 = val[val['category'] != OOS_CATEGORY].reset_index(drop=True)
    val_oos = val[val['category'] == OOS_CATEGORY].reset_index(drop=True)
    return {'train': train, 'fit': fit, 'calib_ids': calib_ids, 'val_b77': val_b77, 'val_oos': val_oos,
            'intents': intents, 'intent_to_queue': intent_to_queue, 'vocab': vocab}


def sanity_rows(fit):
    return fit.sample(n=settings.NEURAL_SANITY_N, random_state=settings.NEURAL_SEED).reset_index(drop=True)


def cmd_sanity(args):
    # Diagnostic only: with dropout and weight decay switched off, the model should memorise 100 messages.
    # If it cannot, something in the pipeline (labels, offsets, loss, optimiser) is broken.
    start = time.perf_counter()
    set_seeds()
    data = prepare_data()
    rows = sanity_rows(data['fit'])
    encoded, _ = encode_texts(rows['text'], data['vocab'])
    labels = encode_labels(rows['category'], data['intents'])
    loader = make_loader(encoded, labels, shuffle=True)
    eval_loader = make_loader(encoded, labels, shuffle=False)
    model = MeanEmbeddingClassifier(**model_config(len(data['vocab']), len(data['intents']), dropout=0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.NEURAL_SANITY_LR, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    print(f"Sanity check: {len(rows)} fitting rows, {rows['category'].nunique()} intents, vocab {len(data['vocab'])}, "
          f"lr {settings.NEURAL_SANITY_LR}, dropout 0, weight decay 0, up to {settings.NEURAL_SANITY_EPOCHS} epochs")
    first_reached, history = None, []
    for epoch in range(1, settings.NEURAL_SANITY_EPOCHS + 1):
        loss = train_one_epoch(model, loader, optimizer, loss_fn)
        logits, y = predict_logits(model, eval_loader)
        acc = float((logits.argmax(dim=1) == y).float().mean())
        history.append({'epoch': epoch, 'train_loss': round(loss, 6), 'train_acc': round(acc, 4)})
        if first_reached is None and acc >= settings.NEURAL_SANITY_TARGET:
            first_reached = epoch
            print(f"  epoch {epoch:3d}: train loss {loss:.4f}, train acc {acc:.3f}  <- first epoch at target")
        elif epoch in (1, 5) or epoch % 10 == 0:
            print(f"  epoch {epoch:3d}: train loss {loss:.4f}, train acc {acc:.3f}")
    final = history[-1]
    result = {'n': len(rows), 'ids_sha256': ids_hash(rows['id']), 'intents_present': int(rows['category'].nunique()),
              'sample': f"fit rows .sample(n={settings.NEURAL_SANITY_N}, random_state={settings.NEURAL_SEED})",
              'settings': {'lr': settings.NEURAL_SANITY_LR, 'dropout': 0.0, 'weight_decay': 0.0,
                           'batch_size': settings.NEURAL_BATCH_SIZE, 'epochs': settings.NEURAL_SANITY_EPOCHS,
                           'embed_dim': settings.NEURAL_EMBED_DIM, 'vocab_size': len(data['vocab']),
                           'vocab_source': 'all fitting rows', 'seed': settings.NEURAL_SEED,
                           'target': settings.NEURAL_SANITY_TARGET},
              'final_train_acc': final['train_acc'], 'final_train_loss': final['train_loss'],
              'first_epoch_at_target': first_reached, 'passed': final['train_acc'] >= settings.NEURAL_SANITY_TARGET,
              'acc_by_epoch': {h['epoch']: h['train_acc'] for h in history if h['epoch'] in (1, 5, 10, 20, 50, 100, 150, 200)},
              'seconds': round(time.perf_counter() - start, 2)}
    print(f"Final train accuracy {final['train_acc']:.3f}; first epoch at >= {settings.NEURAL_SANITY_TARGET}: "
          f"{first_reached}; passed: {result['passed']}")
    write_json(SANITY_JSON, result)


def train_paths(out_dir=None):
    # Official run: models/ and results/neural/. With --out-dir (reproducibility checks) every file goes there instead.
    if out_dir is None:
        return {'model': settings.NEURAL_MODEL, 'vocab': settings.NEURAL_VOCAB, 'loss_csv': LOSS_CSV,
                'loss_png': LOSS_PNG, 'metadata': RUN_METADATA}
    out = Path(out_dir).resolve()
    return {'model': out / 'neural.pt', 'vocab': out / 'neural_vocab.json', 'loss_csv': out / 'loss.csv',
            'loss_png': out / 'loss.png', 'metadata': out / 'run_metadata.json'}


def diagnostic_label(max_epochs):
    # None for the official setting; otherwise a label that goes into the plot title, metadata and checkpoint
    if max_epochs == settings.NEURAL_MAX_EPOCHS:
        return None
    return f"DIAGNOSTIC (max_epochs={max_epochs}) — not the official model"


def check_train_target(paths, label):
    # A run with a non-official max_epochs must never land on the official model or loss files
    if label is None:
        return
    official = {project_path(train_paths(None)[k]).resolve() for k in ('model', 'vocab', 'loss_csv', 'loss_png', 'metadata')}
    targets = {project_path(paths[k]).resolve() for k in ('model', 'vocab', 'loss_csv', 'loss_png', 'metadata')}
    if targets & official:
        sys.exit(f"STOP: --max-epochs differs from settings.NEURAL_MAX_EPOCHS ({settings.NEURAL_MAX_EPOCHS}); "
                 'pass --out-dir to a separate folder (official files are not overwritten by diagnostic runs)')


def cmd_train(args):
    paths = train_paths(args.out_dir)
    max_epochs = args.max_epochs
    label = diagnostic_label(max_epochs)
    check_train_target(paths, label)
    if label:
        print(label)
    start = time.perf_counter()
    set_seeds()                                    # fresh seeds: model and optimiser are built from scratch
    data = prepare_data()
    fit, vocab, intents = data['fit'], data['vocab'], data['intents']
    vocab_sha = save_vocab(vocab, paths['vocab'], len(fit))
    print(f"Fitting rows {len(fit)} | calibration rows {len(data['calib_ids'])} (ids only; texts not read) | "
          f"validation B77 {len(data['val_b77'])} + OOS {len(data['val_oos'])} | vocab {len(vocab)} | intents {len(intents)}")

    # Encode with the frozen vocabulary. No statistic is computed on calibration texts (design amendment A5).
    fit_ids, fit_flags = encode_texts(fit['text'], vocab)
    val_ids, val_flags = encode_texts(data['val_b77']['text'], vocab)
    oos_ids, oos_flags = encode_texts(data['val_oos']['text'], vocab)

    train_loader = make_loader(fit_ids, encode_labels(fit['category'], intents), shuffle=True)
    val_loader = make_loader(val_ids, encode_labels(data['val_b77']['category'], intents))
    oos_loader = make_loader(oos_ids, [-1] * len(oos_ids))
    token_ids, offsets, labels = next(iter(make_loader(fit_ids, encode_labels(fit['category'], intents))))
    print(f"First batch: token_ids {tuple(token_ids.shape)}, offsets {tuple(offsets.shape)}, labels {tuple(labels.shape)}")

    queue_matrix = build_queue_matrix(intents, QUEUES, data['intent_to_queue'])
    config = model_config(len(vocab), len(intents))
    model = MeanEmbeddingClassifier(**config)
    model.eval()                                   # shape check only: eval + no_grad, so no dropout random numbers are drawn
    with torch.no_grad():
        print(f"Model: {model}  | logits for first batch {tuple(model(token_ids, offsets).shape)}")
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.NEURAL_LR, weight_decay=settings.NEURAL_WEIGHT_DECAY)

    result = fit_model(model, optimizer, train_loader, val_loader, oos_loader, queue_matrix, max_epochs=max_epochs)
    print(f"Stopped at epoch {result['stop_epoch']} ({result['stop_reason']}); best epoch {result['best_epoch']} "
          f"with validation loss {result['best_val_loss']:.4f}")

    hashes = {'train_sha256': sha256_file(settings.TRAIN), 'val_sha256': sha256_file(settings.VAL),
              'partition_sha256': sha256_file(settings.NEURAL_PARTITION),
              'calib_ids_sha256': ids_hash(data['calib_ids']), 'vocab_sha256': vocab_sha,
              'map_sha256': sha256_file(settings.INTENT_MAP)}
    outcome = {'best_epoch': result['best_epoch'], 'stop_epoch': result['stop_epoch'],
               'stop_reason': result['stop_reason'], 'best_val_loss': round(result['best_val_loss'], 6)}
    extra = {**hashes, **outcome}
    if label:                                      # the official checkpoint stays exactly as pre-registered
        extra.update({'label': label, 'max_epochs': max_epochs})
    model_sha = save_model(paths['model'], model, config, intents, data['intent_to_queue'], vocab_sha, extra)
    print('Saved', paths['model'], 'and', paths['vocab'])

    project_path(paths['loss_csv']).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result['log']).to_csv(project_path(paths['loss_csv']), index=False, lineterminator='\n')
    print('Saved', paths['loss_csv'])
    if label:
        plot_loss(paths['loss_csv'], paths['loss_png'], title=f"{label}\nloss per epoch")
    else:
        plot_loss(paths['loss_csv'], paths['loss_png'])
    epoch_seconds = [row['seconds'] for row in result['log']]
    metadata = {
        'sizes': {'fit': len(fit), 'calib': len(data['calib_ids']), 'val_b77': len(data['val_b77']),
                  'val_oos': len(data['val_oos']), 'vocab': len(vocab), 'intents': len(intents)},
        'text_stats': {'fit': text_stats(fit_flags), 'val_b77': text_stats(val_flags),
                       'val_oos': text_stats(oos_flags)},
        'text_stats_note': 'validation statistics use the frozen vocabulary (reporting only); none on calibration texts',
        'model_config': config, 'tokenizer': TOKENIZER_NAME,
        'training': {'lr': settings.NEURAL_LR, 'weight_decay': settings.NEURAL_WEIGHT_DECAY,
                     'batch_size': settings.NEURAL_BATCH_SIZE, 'max_epochs': max_epochs,
                     'patience': settings.NEURAL_PATIENCE, 'min_delta': settings.NEURAL_MIN_DELTA,
                     'seed': settings.NEURAL_SEED, 'val_loss_rows': len(data['val_b77'])},
        'outcome': outcome, 'val_ids_in_fit': 0,
        'runtime_seconds': {'total': round(time.perf_counter() - start, 2), 'per_epoch': epoch_seconds,
                            'mean_epoch': round(float(np.mean(epoch_seconds)), 3)},
        'device': 'cpu', 'threads': torch.get_num_threads(), 'versions': versions(),
        'hashes': {**hashes, 'model_sha256': model_sha},
    }
    if label:
        metadata = {'label': label, **metadata}
    write_json(paths['metadata'], metadata)


def same_path(a, b):
    return project_path(a).resolve() == project_path(b).resolve()


def official_outputs():
    # Frozen files that only the official model and official probabilities may produce
    return [SPLITS[s]['probs'] for s in SPLITS] + [SWEEP_CSV]


def refuse_official_target(out, what):
    # A non-official input must write to its own --out, never over a frozen official file. Runs before any work.
    if out is None:
        sys.exit(f"STOP: {what} is not the official input, so --out is required (official files are not overwritten)")
    if any(same_path(out, official) for official in official_outputs()):
        sys.exit(f"STOP: --out {out} is an official file; {what} must write somewhere else")


def check_probs_target(args):
    if args.model_dir and not same_path(args.model_dir, Path(settings.NEURAL_MODEL).parent):
        refuse_official_target(args.out, f"--model-dir {args.model_dir}")


def check_sweep_target(args):
    if args.probs and not same_path(args.probs, VAL_PROBS):
        refuse_official_target(args.out, f"--probs {args.probs}")


def cmd_probs(args):
    # Default: the official model and output file. --model-dir / --out serve diagnostic runs (train --out-dir).
    check_probs_target(args)
    if args.model_dir:
        bundle = load_saved_model(Path(args.model_dir).resolve() / 'neural.pt',
                                  Path(args.model_dir).resolve() / 'neural_vocab.json')
    else:
        bundle = load_saved_model()
    probs = split_probabilities(bundle, args.split)
    out_name = args.out or SPLITS[args.split]['probs']
    out = project_path(out_name)
    out.parent.mkdir(parents=True, exist_ok=True)
    probs.to_csv(out, index=False, lineterminator='\n', float_format='%.17g')   # full precision: exact re-read
    print(f"Saved {out_name}: {len(probs)} rows | model sha256 {bundle['model_sha256'][:12]}...")
    print(probs.head().round(3).to_string(index=False))
    print(f"Mean top-queue probability {probs[QUEUES].max(axis=1).mean():.3f} | "
          f"all-unknown messages {int(probs['all_unknown'].sum())}")


def cmd_sweep(args):
    check_sweep_target(args)
    probs_path, out_path = args.probs or VAL_PROBS, args.out or SWEEP_CSV
    probs = pd.read_csv(project_path(probs_path), keep_default_na=False)
    gold = load_gold(project_path(settings.VAL))
    sweep = sweep_points(probs, gold)
    sweep.to_csv(project_path(out_path), index=False, lineterminator='\n', float_format='%.17g')
    print(f"Saved {out_path}: {len(sweep)} operating points (read from {probs_path}; nothing retrained)")
    print_sweep(sweep)


def frozen_point():
    point = (settings.NEURAL_THRESHOLD, settings.NEURAL_FRAUD_RULE, settings.NEURAL_FRAUD_RULE_P)
    if any(v is None for v in point):
        sys.exit('STOP: the neural operating point is not frozen yet (settings.NEURAL_THRESHOLD / NEURAL_FRAUD_RULE / '
                 'NEURAL_FRAUD_RULE_P are None). Run the sweep and record the choice in DEC-009 first.')
    return point


def predict_split(split):
    point = frozen_point()
    bundle = load_saved_model()
    probs = split_probabilities(bundle, split)
    routed = route(probs, *point)
    pred = pd.DataFrame({'id': probs['id'], 'queue': routed.values,
                         'confidence': np.round(routed_confidence(probs, routed), 4)})
    paths = SPLITS[split]
    project_path(paths['pred']).parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(project_path(paths['pred']), index=False, lineterminator='\n')
    print(f"Operating point {point} | saved {paths['pred']}")
    print(pred['queue'].value_counts().to_string())
    if split == 'val':
        check_against_sweep(pred, point)
    score(project_path(paths['data']), project_path(paths['pred']), project_path(paths['json']))
    # accept.py exits 0 even when a term fails, so the verdict is read from its JSON, never from the exit code
    scored = json.loads(project_path(paths['json']).read_text(encoding='utf-8'))
    print(f"Client terms all pass (from {paths['json']}): {scored['all_terms_pass']}")


COUNT_COLUMNS = ['auto', 'mis', 'fraud_missed', 'oos_auto', 'humans']


def check_against_sweep(pred, point):
    # The predictions must reproduce the sweep row of the frozen point exactly (same probabilities, same rule)
    sweep = pd.read_csv(project_path(SWEEP_CSV), keep_default_na=False)
    threshold, rule, rule_p = point
    row = sweep[np.isclose(sweep['threshold'], threshold) & (sweep['fraud_rule'] == rule)
                & np.isclose(sweep['fraud_rule_p'], rule_p)]
    assert len(row) == 1, f"the frozen point {point} is not one row of {SWEEP_CSV}"
    m = metrics(load_gold(project_path(settings.VAL)), dict(zip(pred['id'], pred['queue'])))
    expected = {c: int(row[c].iloc[0]) for c in COUNT_COLUMNS}
    got = {c: int(m[c]) for c in COUNT_COLUMNS}
    assert got == expected, f"predictions {got} differ from the sweep row {expected}"
    print(f"Counts match the sweep row exactly: {got}")


def predict_text(text, threshold, fraud_rule, fraud_rule_p):
    if not project_path(settings.NEURAL_MODEL).exists():
        sys.exit(f"STOP: no saved model at {settings.NEURAL_MODEL}. Run  python src/neural.py train  first.")
    bundle = load_saved_model()
    tokens = tokenize(text)
    ids = encode(tokens, bundle['vocab'])
    print('Text      :', repr(text))
    print('Tokens    :', tokens)
    if tokens:
        print('Ids       :', ids, f"({sum(1 for t in tokens if t not in bundle['vocab'])} unknown)")
    else:
        print('Ids       :', ids, '(empty → [UNK])')
    probs = queue_probabilities(bundle, [text])
    print('Queues    :', {q: round(float(probs[q].iloc[0]), 4) for q in QUEUES})
    print('Top intent:', probs['top_intent'].iloc[0], round(float(probs['top_intent_prob'].iloc[0]), 4),
          '| all unknown:', bool(probs['all_unknown'].iloc[0]))
    threshold = settings.NEURAL_THRESHOLD if threshold is None else threshold
    fraud_rule = settings.NEURAL_FRAUD_RULE if fraud_rule is None else fraud_rule
    fraud_rule_p = settings.NEURAL_FRAUD_RULE_P if fraud_rule_p is None else fraud_rule_p
    if threshold is None:
        print('Decision  : no operating point frozen; pass --threshold (and --fraud-rule/--fraud-rule-p) to see one')
        return
    fraud_rule = fraud_rule or 'none'
    fraud_rule_p = 0.0 if fraud_rule_p is None else fraud_rule_p
    routed = route(probs, threshold, fraud_rule, fraud_rule_p)
    print(f"Decision  : {routed.iloc[0]} (threshold {threshold}, {fraud_rule} {fraud_rule_p}; "
          f"confidence {routed_confidence(probs, routed)[0]:.4f})")


def cmd_predict(args):
    if args.text is not None:
        predict_text(args.text, args.threshold, args.fraud_rule, args.fraud_rule_p)
    else:
        predict_split(args.split)


def cmd_plot(args):
    plot_loss()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Mean-embedding neural classifier (DEC-009)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('partition', help='write the fit / calib partition of train.csv')
    sub.add_parser('sanity', help='overfit 100 fitting rows (diagnostic)')
    train = sub.add_parser('train', help='train, stop on validation loss, save the best model')
    train.add_argument('--out-dir', help='write model, vocabulary, loss log and metadata here instead '
                                         '(for reproducibility checks; the official run uses the settings paths)')
    train.add_argument('--max-epochs', type=int, default=settings.NEURAL_MAX_EPOCHS,
                       help='DIAGNOSTIC only when it differs from settings.NEURAL_MAX_EPOCHS; needs --out-dir')
    probs = sub.add_parser('probs', help='queue probabilities from the saved model')
    probs.add_argument('--split', choices=sorted(SPLITS), required=True)
    probs.add_argument('--model-dir', help='folder with neural.pt + neural_vocab.json (diagnostic runs)')
    probs.add_argument('--out', help='output CSV instead of the official probabilities file')
    sweep = sub.add_parser('sweep', help='126 operating points on cached validation probabilities')
    sweep.add_argument('--probs', help='validation probabilities CSV instead of the official one')
    sweep.add_argument('--out', help='output CSV instead of the official sweep file')
    predict = sub.add_parser('predict', help='route a split at the frozen point, or one --text')
    which = predict.add_mutually_exclusive_group(required=True)
    which.add_argument('--split', choices=sorted(SPLITS))
    which.add_argument('--text')
    predict.add_argument('--threshold', type=float, help='--text only: diagnostic operating point')
    predict.add_argument('--fraud-rule', choices=['none', 'to_fraud', 'to_human'], help='--text only')
    predict.add_argument('--fraud-rule-p', type=float, help='--text only')
    sub.add_parser('plot', help='redraw loss.png from loss.csv')
    args = parser.parse_args(argv)
    if args.command == 'predict' and args.split and any(
            v is not None for v in (args.threshold, args.fraud_rule, args.fraud_rule_p)):
        parser.error('--threshold/--fraud-rule/--fraud-rule-p apply to --text only; splits use the frozen point')
    return args


COMMANDS = {'partition': cmd_partition, 'sanity': cmd_sanity, 'train': cmd_train, 'probs': cmd_probs,
            'sweep': cmd_sweep, 'predict': cmd_predict, 'plot': cmd_plot}

if __name__ == '__main__':
    arguments = parse_args()
    COMMANDS[arguments.command](arguments)
