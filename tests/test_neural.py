"""Focused checks for mean embeddings and minibatch training; no saved artifacts are changed."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import neural

torch.set_num_threads(1)


def model():
    torch.manual_seed(42)
    return neural.InboxNetwork(12, 8, 6, 3, 0.0)


def test_tokenizer_vocabulary_and_unknowns():
    vocab = neural.build_vocab(["I don't recognise this card", 'my card'])
    assert neural.tokenize("Don't") == ['do', "n't"]
    assert 'zebra' not in vocab and vocab['<UNK>'] == 1
    x, lengths, usable = neural.encode_texts(['card zebra', '', '?'], vocab, 5)
    assert x[0, :2].tolist() == [vocab['card'], 1]
    assert lengths.tolist() == [2, 1, 1]
    assert usable.tolist() == [True, False, False]


def test_shapes_gradients_and_padding_invariance():
    net = model()
    x = torch.tensor([[2, 3, 0], [4, 0, 0]])
    lengths = torch.tensor([2, 1])
    logits = net(x, lengths)
    assert logits.shape == (2, 3)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    assert torch.isfinite(loss) and net.output.weight.grad.abs().sum() > 0
    assert net.embedding.weight.grad[0].abs().sum() == 0
    net.eval()
    with torch.no_grad():
        padded = torch.cat([x, torch.zeros(2, 4, dtype=torch.long)], dim=1)
        assert torch.allclose(net(x, lengths), net(padded, lengths), atol=1e-6)
        # Batch order does not change the prediction for each message.
        assert torch.allclose(net(x, lengths).flip(0), net(x.flip(0), lengths.flip(0)), atol=1e-6)


def test_mean_keeps_unknown_in_denominator():
    net = model()
    with torch.no_grad():
        net.encoder.bias.zero_()
        net.encoder.weight.fill_(1)
        net.embedding.weight[2].fill_(1)
        a = net.encoder(net.embedding(torch.tensor([[2]])).mean(dim=1))
        b = net.encoder(net.embedding(torch.tensor([[2, 1]])).mean(dim=1))
        assert torch.allclose(a, 2 * b)


def test_actual_data_boundaries():
    data = neural.prepare_data(use_oos=False)
    assert len(data['train_loader'].dataset) == 8003
    assert len(data['val_loader'].dataset) == 2000
    assert len(data['x_val']) == 2100
    assert set(data['vocab']) == {t for text in data['train'].text for t in neural.tokenize(text)} | {'<PAD>', '<UNK>'}


def test_route_and_sweep_use_client_metrics():
    p = np.zeros((3, 7))
    p[0, 1], p[0, 0] = 0.8, 0.2
    p[1, 0], p[1, 1] = 0.8, 0.2
    p[2, 1] = 1
    usable = np.array([True, True, False])
    assert neural.route(p, usable, 0.5, 'to_human', 0.1).tolist() == ['HUMAN', 'FRAUD', 'HUMAN']
    gold = {'a': 'CARDS', 'b': 'FRAUD', 'c': 'OUT_OF_SCOPE'}
    policy, sweep = neural.choose_policy(p, usable, gold)
    assert len(sweep) == 126
    pred = neural.route(p, usable, policy['threshold'], policy['fraud_rule'], policy['fraud_rule_p'])
    official = neural.summary(neural.metrics(gold, dict(zip(gold, pred))))
    assert bool(sweep.iloc[0].all_terms_pass) == official['all_terms_pass']


def test_checkpoint_roundtrip(tmp_path):
    net = model()
    net.eval()
    x, lengths = torch.tensor([[2, 3]]), torch.tensor([2])
    torch.save(net.state_dict(), tmp_path / 'weights.pt')
    loaded = model()
    loaded.load_state_dict(torch.load(tmp_path / 'weights.pt', weights_only=True))
    loaded.eval()
    with torch.no_grad():
        assert torch.equal(net(x, lengths), loaded(x, lengths))


def test_best_checkpoint_is_restored(monkeypatch):
    net = model()
    values = iter([(1.0, 0.1), (0.5, 0.2), (0.8, 0.1)])
    def fake_train(model, loader, optimizer, gradient_log=None):
        with torch.no_grad():
            model.output.bias.add_(1)
        return 1.0
    monkeypatch.setattr(neural, 'train_one_epoch', fake_train)
    monkeypatch.setattr(neural, 'evaluate', lambda model, loader: next(values))
    original = net.output.bias.detach().clone()
    history, epoch = neural.fit(net, None, None, 0.001, 0, 3, 1)
    assert epoch == 2 and len(history) == 3
    assert torch.allclose(net.output.bias, original + 2)


def test_minibatches_update_weights_and_record_gradients():
    net = model()
    x = torch.tensor([[2, 3, 0], [4, 0, 0], [5, 6, 7]])
    loader = neural.make_loader(x, torch.tensor([2, 1, 3]), torch.tensor([0, 1, 2]), 2)
    before = net.encoder.weight.detach().clone()
    gradients = {}
    loss = neural.train_one_epoch(net, loader, torch.optim.Adam(net.parameters(), lr=0.001), gradients)
    assert np.isfinite(loss) and not torch.equal(before, net.encoder.weight)
    assert len(loader) == 2
    assert set(gradients) == {'grad_embedding', 'grad_hidden', 'grad_output'}
    assert all(np.isfinite(value) and value > 0 for value in gradients.values())


def test_oos_training_is_separate_from_validation():
    data = neural.prepare_data(use_oos=True)
    assert len(data['train_loader'].dataset) == 8103
    assert len(data['val_loader'].dataset) == 2100
    assert data['intents'][-1] == neural.OOS_LABEL and len(data['intents']) == 78
    x, lengths, labels = data['train_loader'].dataset.tensors
    assert (labels == neural.OOS_ID).sum().item() == 100
    assert set(data['vocab']) == {t for text in data['train'].text for t in neural.tokenize(text)} | {'<PAD>', '<UNK>'}


def test_oos_defers_even_when_a_fraud_override_would_route():
    p = np.array([[0.25, 0.20, 0.05, 0, 0, 0, 0, 0.50],
                  [0, 0.90, 0, 0, 0, 0, 0, 0.10]])
    assert neural.route(p, np.array([True, True]), 0.7, 'to_fraud', 0.2).tolist() == ['HUMAN', 'CARDS']


def test_oos_probability_mass_is_not_renormalised_away():
    net = neural.InboxNetwork(12, 8, 6, 78, 0.0)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    intents = [f'intent_{i}' for i in range(77)] + [neural.OOS_LABEL]
    mapping = {intent: neural.QUEUES[i % 7] for i, intent in enumerate(intents[:77])}
    mapping[neural.OOS_LABEL] = 'OUT_OF_SCOPE'
    probs = neural.queue_probabilities(net, torch.tensor([[2]]), torch.tensor([1]), intents, mapping)
    assert probs.shape == (1, 8)
    assert np.isclose(probs[0, -1], 1 / 78)
    assert np.isclose(probs[0, :7].sum(), 77 / 78)
    assert np.isclose(probs.sum(), 1)


def test_oos_validation_loss_includes_oos_but_intent_accuracy_does_not():
    net = neural.InboxNetwork(12, 8, 6, 78, 0.0)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    loader = neural.make_loader(torch.tensor([[2], [3]]), torch.tensor([1, 1]), torch.tensor([0, 77]), 2)
    loss, accuracy = neural.evaluate(net, loader)
    assert np.isclose(loss, np.log(78))
    assert accuracy == 1.0  # banking row correctly predicts 0; the OOS row does not enter this metric


def test_targeted_policy_can_pay_for_fewer_oos_mistakes_within_budget():
    p = np.zeros((110, 8))
    p[:90, 1], p[:90, -1] = 0.99, 0.01
    p[90:101, 1], p[90:101, -1] = 0.55, 0.45
    p[101:, -1] = 1.0
    gold = {f'b{i}': 'CARDS' for i in range(100)}
    gold.update({f'o{i}': 'OUT_OF_SCOPE' for i in range(10)})
    usable = np.array([True] * 101 + [False] * 9)
    cheap, _ = neural.choose_policy(p, usable, gold)
    targeted, _ = neural.choose_policy(p, usable, gold, {'oos_auto': 1, 'fraud_missed': 0, 'cost': 3000})
    cheap_pred = neural.route(p, usable, cheap['threshold'], cheap['fraud_rule'], cheap['fraud_rule_p'])
    target_pred = neural.route(p, usable, targeted['threshold'], targeted['fraud_rule'], targeted['fraud_rule_p'])
    a = neural.metrics(gold, dict(zip(gold, cheap_pred)))
    b = neural.metrics(gold, dict(zip(gold, target_pred)))
    assert a['oos_auto'] == 1 and b['oos_auto'] == 0
    assert a['cost'] < b['cost'] <= 3000
    assert targeted['selection'] == 'oos_improvement_within_reference_cost'
