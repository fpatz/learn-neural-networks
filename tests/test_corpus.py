"""Corpus cleaning rules and the MLX model helpers."""

import numpy as np
import pytest

from learn_neural_networks.corpus.prepare import clean, is_english

PROSE = (
    "The scheduler assigns each runnable thread a time slice and preempts it when the slice "
    "is used up, so that every process in the system can make progress over time."
)


def test_clean_reflows_dehyphenates_and_drops_debris():
    header = "Journal of Systems 12 (2020)"
    page = f"{header}\nThe sched-\nuler assigns each runnable thread a time slice and preempts it when the\n"
    text = "\n\n".join([
        page + "slice is used up, so that every process in the system can make progress [12].",
        "3.14 2.71 1.41 0.57 | 12 | 13 | 14",  # table debris
        f"{header}\n" + PROSE, f"{header}\n" + PROSE.replace("thread", "task"), f"{header}\n" + PROSE,
        "42",  # page number
        "References",
        "[1] A. Author. Some paper. 2001.",
    ])  # fmt: skip
    paras = clean(text)
    assert paras[0].startswith("The scheduler assigns each runnable thread")  # de-hyphenated + reflowed
    assert "[12]" not in paras[0]  # citation markers removed
    assert all(header not in p for p in paras)  # repeated page header removed
    assert all("3.14" not in p for p in paras)  # table debris rejected
    assert all("Author" not in p for p in paras)  # reference list cut


def test_language_filter():
    assert is_english(PROSE * 5)
    assert not is_english("Der Kunde möchte die Schnittstelle bis Ende des Quartals migrieren, und es ist nicht klar. " * 5)


def test_mlx_model_helpers():
    pytest.importorskip("mlx.core")
    from learn_neural_networks.corpus import model as M

    net = M.GPT(M.GPTConfig(vocab=50, context=16, d=32, layers=2, heads=4))
    ids = list(range(1, 12))
    loss, top = M.score(net, ids)
    assert loss.shape == (10,) and top.shape == (10,)
    assert np.all(loss > 0)
    order, probs, entropy = M.top_next(net, ids, k=5)
    assert len(order) == 5 and probs[0] >= probs[-1] and 0 < entropy <= np.log(50) + 1e-6
    gen = M.sample(net, ids, 30, temperature=0.8, rng=np.random.default_rng(0))  # longer than the context
    assert len(gen) == 30 and all(0 <= g["id"] < 50 and len(g["alts"]) == 5 for g in gen)
