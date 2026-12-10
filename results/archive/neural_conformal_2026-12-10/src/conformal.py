# Split conformal prediction on top of the saved neural model (src/neural.py). Decision entry: DEC-009.
#
# Idea in one paragraph: on calibration rows the model never saw while fitting, the score of a message is
# 1 - p(true queue). With alpha = settings.CONFORMAL_ALPHA we take the k-th smallest score, k = ceil((n+1)(1-alpha)),
# as qhat. For a new message the prediction set is every queue q with 1 - p(q) <= qhat. If calibration and new
# messages are exchangeable, the true queue is in the set for at least 1 - alpha of in-scope messages (on average).
# The gate auto-routes a message only when its set is exactly one queue AND the ordinary neural route picks that
# same queue AND the message has at least one known word; everything else goes to a person (HUMAN).
#
# Run from the repository root (only after the ordinary operating point is frozen in settings.py):
#   python src/conformal.py calibrate                 writes models/conformal.json and a calibration summary
#   python src/conformal.py predict --split val       results/val/neural_conformal.{csv,json} + sets + diagnostics
#   python src/conformal.py predict --split field_a   results/field/a_neural_conformal.{csv,json} + sets + diagnostics
#
# Sections 1-5 are pure functions on arrays (no torch, no files), tested in tests/test_conformal.py.
# Sections 6-8 read the saved model and the data; src/neural.py is imported only there.

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import settings   # noqa: E402

QUEUES = list(settings.QUEUES)
HUMAN = 'HUMAN'
SCORE_DEFINITION = "1 - p(true queue); queue prob = sum of softmax intent probs over the official map; " \
                   "set = {q : 1 - p(q) <= qhat}"
ARTIFACT_VERSION = 1


# 1. Nonconformity scores
#    The SAME float expression (1.0 - p, in float64) is used for calibration scores and for building sets,
#    so a calibration message whose score equals qhat is always inside its own set.

def score_matrix(queue_probs):
    # [n, 7] probabilities -> [n, 7] scores, one per (message, queue)
    probs = np.asarray(queue_probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError(f"queue_probs must be 2-D [n, queues], got shape {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("queue_probs contains NaN or infinite values")
    return 1.0 - probs


def nonconformity_scores(queue_probs, true_queue_idx):
    # Score of each calibration message = 1 - probability the model gave to its true queue
    scores = score_matrix(queue_probs)
    idx = np.asarray(true_queue_idx, dtype=int)
    if idx.shape != (scores.shape[0],):
        raise ValueError(f"true_queue_idx must have shape ({scores.shape[0]},), got {idx.shape}")
    if len(idx) and (idx.min() < 0 or idx.max() >= scores.shape[1]):
        raise ValueError("true_queue_idx out of range")
    return scores[np.arange(len(idx)), idx]


# 2. The conformal quantile
#    k = ceil((n+1)(1-alpha)) computed with exact fractions. Floats can land just above an integer: for n = 999,
#    alpha = 0.059, (999+1)*(1-0.059) is 941.0000000000001 in floats, so a float ceiling gives k = 942, while the
#    exact k is 941. (For alpha = 0.05 the float product 1000*0.95 happens to be exactly 950.0; we do not rely
#    on luck.) alpha is read through str() so 0.05 means exactly 5/100.

def conformal_k(n, alpha):
    a = Fraction(str(alpha))
    if not (0 < a < 1):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha}")
    return math.ceil((n + 1) * (1 - a))


def conformal_quantile(scores, alpha):
    # Returns (qhat, k, n). qhat is the k-th smallest score (no interpolation), or inf when k > n
    # (too few calibration rows for this alpha: every queue then goes into every set).
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n = len(scores)
    k = conformal_k(n, alpha)
    if n == 0 or k > n:
        return math.inf, k, n
    qhat = float(np.sort(scores)[k - 1])
    return qhat, k, n


# 3. Prediction sets: boolean [n, 7], True where the queue is in the set (inclusive at qhat)

def prediction_sets(queue_probs, qhat):
    scores = score_matrix(queue_probs)
    if qhat is None or (isinstance(qhat, float) and math.isnan(qhat)):
        raise ValueError(f"qhat must be a number or inf, got {qhat}")
    return scores <= qhat          # qhat = inf -> every queue


def set_labels(sets, queues=QUEUES):
    # "CARDS|CHARGES" for each row ('' for an empty set), queue order as in settings.QUEUES
    sets = np.asarray(sets, dtype=bool)
    return ['|'.join(q for q, keep in zip(queues, row) if keep) for row in sets]


# 4. The gate: auto-route only singleton sets that agree with the ordinary route

def gate(sets, ordinary_route, all_unknown, queues=QUEUES):
    sets = np.asarray(sets, dtype=bool)
    ordinary = np.asarray(ordinary_route, dtype=object)
    unknown = np.asarray(all_unknown, dtype=bool)
    if not (sets.shape[0] == len(ordinary) == len(unknown)) or sets.shape[1] != len(queues):
        raise ValueError("gate inputs do not line up")
    final = np.full(sets.shape[0], HUMAN, dtype=object)
    sizes = sets.sum(axis=1)
    for i in range(sets.shape[0]):
        if sizes[i] != 1 or unknown[i]:
            continue                                   # empty set, several queues, or no known word -> person
        only_queue = queues[int(np.argmax(sets[i]))]
        if ordinary[i] == only_queue:
            final[i] = only_queue                      # e.g. a fraud override to FRAUD outside the set -> person
    return final


# 5. Diagnostics (JSON-safe: plain ints, floats and None)

def _rate(count, total):
    return None if total == 0 else round(float(count) / total, 6)


def diagnostics(sets, gold_queues, final, queues=QUEUES):
    sets = np.asarray(sets, dtype=bool)
    gold = np.asarray(gold_queues, dtype=object)
    final = np.asarray(final, dtype=object)
    sizes = sets.sum(axis=1)
    n = len(gold)
    in_scope = np.array([g in queues for g in gold], dtype=bool)
    covered = np.zeros(n, dtype=bool)
    for i in np.where(in_scope)[0]:
        covered[i] = bool(sets[i, queues.index(gold[i])])

    per_queue = {}
    for j, q in enumerate(queues):
        rows = gold == q
        per_queue[q] = {'n': int(rows.sum()), 'covered': int(covered[rows].sum()),
                        'coverage': _rate(covered[rows].sum(), rows.sum()),
                        'avg_set_size': None if rows.sum() == 0 else round(float(sizes[rows].mean()), 6),
                        'auto_routed': int((final[rows] != HUMAN).sum()),
                        'auto_correct': int((final[rows] == q).sum())}

    oos = ~in_scope
    auto = final != HUMAN
    misrouted_in_scope = int((auto & in_scope & (final != gold)).sum())
    return {
        'n_rows': int(n), 'n_in_scope': int(in_scope.sum()), 'n_out_of_scope': int(oos.sum()),
        'coverage_in_scope': _rate(covered.sum(), in_scope.sum()),
        'n_covered_in_scope': int(covered.sum()),
        'per_queue': per_queue,
        'avg_set_size_in_scope': None if in_scope.sum() == 0 else round(float(sizes[in_scope].mean()), 6),
        'avg_set_size_all': None if n == 0 else round(float(sizes.mean()), 6),
        'singleton_rate': _rate((sizes == 1).sum(), n),
        'empty_rate': _rate((sizes == 0).sum(), n),
        'multi_rate': _rate((sizes > 1).sum(), n),
        'set_size_distribution_all': {str(s): int((sizes == s).sum()) for s in range(len(queues) + 1)},
        'oos_set_size_distribution': {str(s): int((sizes[oos] == s).sum()) for s in range(len(queues) + 1)},
        'n_auto_routed': int(auto.sum()),
        'automation_rate': _rate(auto.sum(), n),
        'n_human': int((~auto).sum()),
        'misrouted_in_scope': misrouted_in_scope,
        'oos_auto_routed': int((auto & oos).sum()),
        'fraud_missed': int(((gold == 'FRAUD') & auto & (final != 'FRAUD')).sum()),
    }


def gate_changes(sets, ordinary_route, final, all_unknown):
    # How many decisions the gate changed relative to the ordinary route.
    # By construction the gate only ever turns a queue into HUMAN, so 'other' should be 0 (kept as a check).
    sets = np.asarray(sets, dtype=bool)
    ordinary = np.asarray(ordinary_route, dtype=object)
    final = np.asarray(final, dtype=object)
    unknown = np.asarray(all_unknown, dtype=bool)
    sizes = sets.sum(axis=1)
    changed = ordinary != final
    to_human = changed & (ordinary != HUMAN) & (final == HUMAN)
    # Reason for each queue -> HUMAN change, checked in this order
    by_unknown = to_human & unknown
    by_empty = to_human & ~unknown & (sizes == 0)
    by_multi = to_human & ~unknown & (sizes > 1)
    by_disagree = to_human & ~unknown & (sizes == 1)
    return {'n_changed': int(changed.sum()), 'queue_to_human': int(to_human.sum()),
            'other': int((changed & ~to_human).sum()),
            'queue_to_human_reasons': {'all_unknown': int(by_unknown.sum()), 'empty_set': int(by_empty.sum()),
                                       'multi_set': int(by_multi.sum()),
                                       'singleton_disagrees': int(by_disagree.sum())},
            'ordinary_auto_routed': int((ordinary != HUMAN).sum()), 'final_auto_routed': int((final != HUMAN).sum())}


def text_stats(n_tokens, n_unknown, all_unknown):
    # Reporting only (message lengths and unknown words); never used to compute qhat or sets
    tokens = np.asarray(n_tokens, dtype=np.float64)
    unknown = np.asarray(n_unknown, dtype=np.float64)
    flags = np.asarray(all_unknown, dtype=bool)
    if len(tokens) == 0:
        return {'n': 0}
    return {'n': int(len(tokens)),
            'tokens_mean': round(float(tokens.mean()), 4), 'tokens_median': float(np.median(tokens)),
            'tokens_p95': float(np.quantile(tokens, 0.95)), 'tokens_max': int(tokens.max()),
            'unknown_token_rate': None if tokens.sum() == 0 else round(float(unknown.sum() / tokens.sum()), 6),
            'messages_with_unknown': int((unknown > 0).sum()),
            'all_unknown_count': int(flags.sum())}


# 6. The artifact models/conformal.json and its compatibility check

def write_artifact(path, artifact):
    out = dict(artifact)
    qhat = out.get('qhat')
    is_inf = qhat is None or (isinstance(qhat, float) and math.isinf(qhat))
    out['qhat'] = None if is_inf else float(qhat)
    out['qhat_is_infinite'] = bool(is_inf)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out


def read_artifact(path):
    artifact = json.loads(Path(path).read_text())
    if artifact.get('qhat_is_infinite'):
        if artifact.get('qhat') is not None:
            raise ValueError(f"{path}: qhat_is_infinite is true but qhat is {artifact['qhat']}")
        artifact['qhat'] = math.inf
    elif not isinstance(artifact.get('qhat'), (int, float)):
        raise ValueError(f"{path}: qhat must be a number unless qhat_is_infinite is true")
    else:
        artifact['qhat'] = float(artifact['qhat'])
    return artifact


def policy_from_settings():
    # status: 'qualifying' or 'diagnostic_fallback' (settings.NEURAL_POLICY_STATUS), recorded with every result
    return {'threshold': settings.NEURAL_THRESHOLD, 'fraud_rule': settings.NEURAL_FRAUD_RULE,
            'fraud_rule_p': settings.NEURAL_FRAUD_RULE_P,
            'status': getattr(settings, 'NEURAL_POLICY_STATUS', None)}


def check_compatibility(artifact, bundle, policy, alpha=None, queues=None):
    # The artifact must belong to exactly this model, vocabulary, map, queue order, alpha and ordinary policy
    alpha = settings.CONFORMAL_ALPHA if alpha is None else alpha
    queues = QUEUES if queues is None else list(queues)
    problems = []
    for key in ('model_sha256', 'vocab_sha256', 'map_sha256', 'partition_sha256', 'calib_ids_sha256'):
        if key in bundle and artifact.get(key) != bundle[key]:
            problems.append(f"{key}: artifact {artifact.get(key)} != saved model {bundle[key]}")
    for key in ('model_sha256', 'vocab_sha256', 'map_sha256'):
        if key not in bundle:
            problems.append(f"{key}: missing from the saved-model bundle")
    if list(artifact.get('queues', [])) != queues:
        problems.append(f"queues: artifact {artifact.get('queues')} != settings {queues}")
    if 'queues' in bundle and list(bundle['queues']) != queues:
        problems.append(f"queues: saved model {list(bundle['queues'])} != settings {queues}")
    if artifact.get('alpha') != alpha:
        problems.append(f"alpha: artifact {artifact.get('alpha')} != settings {alpha}")
    saved_policy = artifact.get('policy', {})
    for key in ('threshold', 'fraud_rule', 'fraud_rule_p', 'status'):
        if saved_policy.get(key) != policy.get(key):
            problems.append(f"policy {key}: artifact {saved_policy.get(key)} != settings {policy.get(key)}")
    if problems:
        raise ValueError("models/conformal.json does not match the current model/settings; "
                         "re-run `python src/conformal.py calibrate` only if the change is intended:\n  "
                         + "\n  ".join(problems))
    return True


# 7. Integration: calibrate on the 'calib' rows of train.csv (run only after the policy is frozen)

def path(p):
    return ROOT / p


def show(p):
    # A path for printing: relative to the repository when it is inside it
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def require_frozen_policy():
    policy = policy_from_settings()
    missing = [k for k in ('threshold', 'fraud_rule', 'fraud_rule_p') if policy[k] is None]
    if missing:
        sys.exit(f"STOP: settings.NEURAL_{'/'.join(m.upper() for m in missing)} not set. "
                 "Freeze the ordinary operating point (DEC-009) before conformal calibration or prediction.")
    if not path(settings.NEURAL_MODEL).exists():
        sys.exit(f"STOP: {settings.NEURAL_MODEL} does not exist. Train the neural model first.")
    return policy


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_calibration_rows():
    # ONLY the calibration rows: ids from the partition file, text and queue from train.csv
    partition = pd.read_csv(path(settings.NEURAL_PARTITION), keep_default_na=False)
    calib_ids = partition.loc[partition['partition'] == 'calib', 'id'].tolist()
    if len(calib_ids) == 0 or len(set(calib_ids)) != len(calib_ids):
        sys.exit("STOP: calibration ids are empty or duplicated in the partition file")
    train = pd.read_csv(path(settings.TRAIN), usecols=['id', 'text', 'queue'], keep_default_na=False)
    calib = train[train['id'].isin(set(calib_ids))].reset_index(drop=True)
    if len(calib) != len(calib_ids):
        sys.exit(f"STOP: {len(calib_ids)} calibration ids but {len(calib)} matching train rows")
    bad = sorted(set(calib['queue']) - set(QUEUES))
    if bad:
        sys.exit(f"STOP: calibration rows with queues outside settings.QUEUES: {bad}")
    calib_hash = sha256_text("\n".join(sorted(calib_ids)))
    return calib, calib_hash


def calibrate():
    import neural   # imported here so the pure functions above never need torch

    policy = require_frozen_policy()
    alpha = settings.CONFORMAL_ALPHA        # declared before calibration, never searched
    bundle = neural.load_saved_model(model_path=str(path(settings.NEURAL_MODEL)),
                                     vocab_path=str(path(settings.NEURAL_VOCAB)))
    if list(bundle['queues']) != QUEUES:
        sys.exit(f"STOP: saved model queue order {bundle['queues']} != settings.QUEUES {QUEUES}")

    calib, calib_hash = load_calibration_rows()
    partition_hash = neural.sha256_file(str(path(settings.NEURAL_PARTITION)))
    for name, ours, theirs in (('partition_sha256', partition_hash, bundle.get('partition_sha256')),
                               ('calib_ids_sha256', calib_hash, bundle.get('calib_ids_sha256'))):
        if theirs is not None and ours != theirs:
            sys.exit(f"STOP: {name} of the files now ({ours}) differs from the one the model was trained with ({theirs})")

    probs = neural.queue_probabilities(bundle, calib['text'].tolist())
    true_idx = np.array([QUEUES.index(q) for q in calib['queue']])
    scores = nonconformity_scores(probs[QUEUES].to_numpy(), true_idx)
    qhat, k, n = conformal_quantile(scores, alpha)
    print(f"Calibration rows: {n} | alpha: {alpha} | k = ceil((n+1)(1-alpha)) = {k} | qhat = {qhat}")

    artifact = {
        'version': ARTIFACT_VERSION, 'alpha': alpha, 'qhat': qhat, 'n': n, 'k': k,
        'score_definition': SCORE_DEFINITION, 'queues': QUEUES, 'policy': policy,
        'policy_status': policy['status'],
        'model_sha256': bundle['model_sha256'], 'vocab_sha256': bundle['vocab_sha256'],
        'map_sha256': bundle['map_sha256'], 'partition_sha256': partition_hash, 'calib_ids_sha256': calib_hash,
        'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    art_path = path(settings.CONFORMAL_ARTIFACT)
    if art_path.exists():
        # Never silent: an existing artifact is replaced, so show what changes
        try:
            old = read_artifact(art_path)
            old_desc = f"qhat {old['qhat']} (n {old.get('n')}, k {old.get('k')}, created {old.get('created')})"
        except (ValueError, json.JSONDecodeError) as err:
            old_desc = f"unreadable ({err})"
        print(f"NOTICE: overwriting existing {show(art_path)}: old {old_desc} -> new qhat {qhat} (n {n}, k {k})")
    saved = write_artifact(art_path, artifact)
    print('Saved', show(art_path))

    # Summary of the calibration scores (for the report; nothing here is used to choose anything)
    sets = prediction_sets(probs[QUEUES].to_numpy(), qhat)
    calib_diag = diagnostics(sets, calib['queue'].to_numpy(), np.full(n, HUMAN, dtype=object))
    quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    summary = {
        'n': n, 'k': k, 'alpha': alpha, 'policy_status': policy['status'], 'qhat': saved['qhat'], 'qhat_is_infinite': saved['qhat_is_infinite'],
        'score_definition': SCORE_DEFINITION,
        'score_mean': round(float(scores.mean()), 6),
        'score_quantiles': {str(q): round(float(np.quantile(scores, q)), 6) for q in quantiles},
        'per_queue_counts': {q: int((calib['queue'] == q).sum()) for q in QUEUES},
        'calibration_self_coverage': calib_diag['coverage_in_scope'],
        'calibration_avg_set_size': calib_diag['avg_set_size_all'],
        'calibration_set_size_distribution': calib_diag['set_size_distribution_all'],
        # Reporting only, computed after qhat is fixed (DESIGN A5): lengths and unknown words of calib rows
        'calibration_text_stats': text_stats(probs['n_tokens'], probs['n_unknown'], probs['all_unknown']),
        'model_sha256': bundle['model_sha256'], 'calib_ids_sha256': calib_hash,
    }
    out = path(settings.NEURAL_RESULTS) / 'conformal_calibration.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print('Saved', show(out))
    return artifact


# 8. Integration: predict on validation or field sample A (never calibrates, never trains)

SPLITS = {
    'val': {'gold': settings.VAL, 'dir': settings.VAL_RESULTS, 'name': 'neural_conformal'},
    'field_a': {'gold': settings.FIELD_A, 'dir': settings.FIELD_RESULTS, 'name': 'a_neural_conformal'},
}


def output_paths(split):
    spec = SPLITS[split]
    d = path(spec['dir'])
    return {'pred': d / f"{spec['name']}.csv", 'json': d / f"{spec['name']}.json",
            'sets': d / f"{spec['name']}_sets.csv", 'diag': d / f"{spec['name']}_diagnostics.json"}


def check_predictions(pred, expected_ids):
    # Exactly the expected ids, in order, no duplicates, only legal queue values
    ids = pred['id'].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in predictions")
    if ids != list(expected_ids):
        raise ValueError("prediction ids do not match the gold file's ids")
    bad = sorted(set(pred['queue']) - set(QUEUES + [HUMAN]))
    if bad:
        raise ValueError(f"illegal queue values: {bad}")


def confidences(queue_probs, final, queues=QUEUES):
    # Probability of the routed queue; for HUMAN, the top queue probability
    probs = np.asarray(queue_probs, dtype=np.float64)
    conf = probs.max(axis=1)
    for i, q in enumerate(final):
        if q != HUMAN:
            conf[i] = probs[i, queues.index(q)]
    return conf


def predict(split):
    import neural   # imported here so the pure functions above never need torch

    policy = require_frozen_policy()
    art_path = path(settings.CONFORMAL_ARTIFACT)
    if not art_path.exists():
        sys.exit(f"STOP: {settings.CONFORMAL_ARTIFACT} does not exist. Run `python src/conformal.py calibrate` first.")
    artifact = read_artifact(art_path)
    bundle = neural.load_saved_model(model_path=str(path(settings.NEURAL_MODEL)),
                                     vocab_path=str(path(settings.NEURAL_VOCAB)))
    try:
        check_compatibility(artifact, bundle, policy)
    except ValueError as err:
        sys.exit(f"STOP: {err}")

    spec = SPLITS[split]
    gold = pd.read_csv(path(spec['gold']), keep_default_na=False)
    probs = neural.queue_probabilities(bundle, gold['text'].tolist())
    P = probs[QUEUES].to_numpy(dtype=np.float64)
    ordinary = np.asarray(neural.route(probs, policy['threshold'], policy['fraud_rule'], policy['fraud_rule_p']),
                          dtype=object)
    all_unknown = np.asarray(probs['all_unknown'], dtype=bool)
    sets = prediction_sets(P, artifact['qhat'])
    final = gate(sets, ordinary, all_unknown)

    pred = pd.DataFrame({'id': gold['id'].values, 'queue': final, 'confidence': confidences(P, final)})
    check_predictions(pred, gold['id'].tolist())
    detail = pd.DataFrame({'id': gold['id'].values, 'gold_queue': gold['queue'].values,
                           'set': set_labels(sets), 'set_size': sets.sum(axis=1),
                           'ordinary_queue': ordinary, 'final_queue': final, 'all_unknown': all_unknown})
    diag = diagnostics(sets, gold['queue'].to_numpy(), final)
    diag['gate_changes'] = gate_changes(sets, ordinary, final, all_unknown)
    diag['text_stats'] = text_stats(probs['n_tokens'], probs['n_unknown'], probs['all_unknown'])
    diag.update({'split': split, 'alpha': artifact['alpha'], 'qhat': None if math.isinf(artifact['qhat'])
                 else artifact['qhat'], 'qhat_is_infinite': math.isinf(artifact['qhat']),
                 'policy': policy, 'policy_status': policy['status'], 'model_sha256': artifact['model_sha256']})

    paths = output_paths(split)
    paths['pred'].parent.mkdir(parents=True, exist_ok=True)
    pred.round({'confidence': 4}).to_csv(paths['pred'], index=False)
    detail.to_csv(paths['sets'], index=False)
    paths['diag'].write_text(json.dumps(diag, indent=2, allow_nan=False) + "\n")
    print(f"{split}: coverage (in scope) {diag['coverage_in_scope']} | avg set size {diag['avg_set_size_all']} "
          f"| automation {diag['automation_rate']}")

    # The client's scorer, unchanged, produces the money numbers
    subprocess.run([sys.executable, "client/accept.py", "score", "--gold", str(show(path(spec['gold']))),
                    "--pred", str(show(paths['pred'])), "--out", str(show(paths['json']))],
                   check=True, cwd=ROOT)
    for p in paths.values():
        print('Saved', show(p))
    return paths


# 9. Command line

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Split conformal prediction on the saved neural model")
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('calibrate', help='compute qhat on the calibration rows and save models/conformal.json')
    p = sub.add_parser('predict', help='prediction sets + gate on a split, scored with client/accept.py')
    p.add_argument('--split', choices=sorted(SPLITS), required=True)
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()
    if args.command == 'calibrate':
        calibrate()
    else:
        predict(args.split)
