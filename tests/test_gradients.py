"""Backprop must match numerical (finite-difference) gradients for both network types."""

import numpy as np
import pytest

from learn_neural_networks.cnn import CNN
from learn_neural_networks.network import MLP


def _check(net, params, grads, x, y, rng, n_probe=8):
    worst = 0.0
    for p, g in zip(params, grads, strict=True):
        for _ in range(n_probe):
            idx = tuple(rng.integers(s) for s in p.shape)
            old, eps = p[idx], 1e-5
            p[idx] = old + eps
            lp = net.backward(x, y).loss
            p[idx] = old - eps
            lm = net.backward(x, y).loss
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx])))
    return worst


@pytest.mark.parametrize("activation", ["sigmoid", "tanh", "relu", "leaky_relu"])
def test_mlp_gradients(activation):
    rng = np.random.default_rng(0)
    net = MLP([9, 5, 4, 3], activation=activation, seed=1)
    x, y = rng.random((6, 9)), np.array([0, 1, 2, 1, 0, 2])
    tr = net.backward(x, y)
    assert tr.grad_w is not None and tr.grad_b is not None
    assert _check(net, [*net.W, *net.b], [*tr.grad_w, *tr.grad_b], x, y, rng) < 1e-6


@pytest.mark.parametrize("kernel", [3, 5])
def test_cnn_gradients(kernel):
    rng = np.random.default_rng(1)
    net = CNN(8, [3, 4], [5], 3, kernel=kernel, seed=2)
    x, y = rng.random((4, 64)), np.array([0, 2, 1, 2])
    tr = net.backward(x, y)
    assert tr.grad_k is not None and tr.grad_kb is not None
    assert tr.grad_w is not None and tr.grad_b is not None
    grads = [*tr.grad_k, *tr.grad_kb, *tr.grad_w, *tr.grad_b]
    assert _check(net, net.params(), grads, x, y, rng) < 1e-6


@pytest.mark.parametrize(("d", "heads", "layers"), [(8, 2, 1), (12, 3, 2)])
def test_transformer_gradients(d, heads, layers):
    from learn_neural_networks.transformer import TinyGPT

    rng = np.random.default_rng(3)
    net = TinyGPT(vocab=7, context=6, d=d, heads=heads, layers=layers, seed=4)
    for k in net.p:  # perturb LayerNorm gains/biases so they are tested too
        net.p[k] = net.p[k] + rng.normal(0, 0.1, net.p[k].shape)
    idx = rng.integers(7, size=(3, 6))
    tgt = rng.integers(7, size=(3, 6))
    tgt[0, 4:] = -1  # padding positions must be ignored
    tr = net.backward(idx, tgt)
    assert tr.grads is not None
    keys = list(net.p)
    assert _check(net, [net.p[k] for k in keys], [tr.grads[k] for k in keys], idx, tgt, rng, n_probe=4) < 1e-5


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_drawing_rnn_gradients(cell):
    from learn_neural_networks.rnn import DrawingRNN

    rng = np.random.default_rng(5)
    net = DrawingRNN(cell=cell, hidden=6, mixtures=3, seed=6, lift_weight=3.0)
    for k in net.p:  # larger output weights so rho / sigma are far from their initial values
        net.p[k] = net.p[k] + rng.normal(0, 0.3, net.p[k].shape)
    x = rng.normal(0, 1, (3, 7, 5))
    y = np.concatenate([rng.normal(0, 1.5, (3, 7, 2)), rng.integers(0, 2, (3, 7, 1))], axis=-1)
    mask = np.ones((3, 7))
    mask[1, 5:] = 0  # padding must be ignored

    class Wrapped:  # _check calls net.backward(x, y)
        def backward(self, xx, yy):
            return net.backward(xx, yy, mask)

    tr = net.backward(x, y, mask)
    assert tr.grads is not None
    keys = list(net.p)
    assert _check(Wrapped(), [net.p[k] for k in keys], [tr.grads[k] for k in keys], x, y, rng, n_probe=6) < 1e-5


def test_memory_reach_matches_single_step_loss():
    from learn_neural_networks.rnn import DrawingRNN

    rng = np.random.default_rng(7)
    net = DrawingRNN(cell="lstm", hidden=5, mixtures=2, seed=8)
    x = rng.normal(0, 1, (1, 6, 5))
    y = np.concatenate([rng.normal(0, 1, (1, 6, 2)), rng.integers(0, 2, (1, 6, 1))], axis=-1)
    tr = net.forward(x)
    reach = net.memory_reach(tr, y, 4)
    mask = np.zeros((1, 6))
    mask[0, 4] = 1
    full = net.backward(x, y, mask)
    assert full.g_h is not None
    np.testing.assert_allclose(reach, np.linalg.norm(full.g_h[0, :5], axis=-1), rtol=1e-10)
    assert reach.shape == (5,)
