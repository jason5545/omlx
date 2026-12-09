# SPDX-License-Identifier: Apache-2.0
"""A Qwen4 request that shared a batch gets its singleton QSA caches back.

A late join turns the host's ``QSAKVCache`` layers into ``BatchQSAKVCache``
layers, and they stay batch caches after the other row finishes. A one-row
batch cache takes none of the gathered QSA arms, so the survivor attends
through the full-width masked path until it finishes. At 238k cached tokens
one attention layer then takes 1.6 ms per decode step against 0.8 ms, and the
bank keeps the finished row's capacity.
"""

from __future__ import annotations

import collections
import importlib
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat

compat.apply_mlx_vlm_qwen4_exp_compat_patch()
language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

from omlx import scheduler  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

H, D, DI = 1, 8, 4


def _bits(a):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return np.array(a)


def _rnd(shape, key):
    return mx.random.normal(shape, key=mx.random.key(key)).astype(mx.bfloat16)


def _row(length, key):
    cache = language.QSAKVCache()
    cache.update_and_fetch(
        _rnd((1, H, length, D), key), _rnd((1, H, length, D), key + 1)
    )
    cache.update_indexer(
        _rnd((1, length, DI), key + 2), mx.arange(length, dtype=mx.int32)[None]
    )
    return cache


def _joined(host, other):
    """The cache list after ``other`` late-joins a lone ``host`` request."""
    return scheduler._patched_extend_cache(
        scheduler._patched_merge_caches([[host]]),
        scheduler._patched_merge_caches([[other]]),
    )


def _gen_batch(caches, wait=0, uids=(7,), **state):
    return SimpleNamespace(
        uids=list(uids),
        prompt_cache=caches,
        _omlx_singleton_collapse_wait=wait,
        **state,
    )


def _assert_same_state(cache, reference):
    for got, want in zip(cache.state, reference.state):
        assert got.shape == want.shape
        np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("keep", [0, 1])
def test_last_row_gets_its_singleton_cache_back(keep):
    lengths = (9000, 700)
    caches = _joined(_row(lengths[0], 1), _row(lengths[1], 11))
    assert type(caches[0]) is language.BatchQSAKVCache
    caches[0].filter(mx.array([keep]))
    assert type(caches[0]) is language.BatchQSAKVCache  # one row, still a batch
    gen_batch = _gen_batch(caches)

    bg._maybe_collapse_singleton_batch(gen_batch)

    cache = gen_batch.prompt_cache[0]
    assert type(cache) is language.QSAKVCache
    assert gen_batch._omlx_singleton_collapse_wait is None
    assert cache.offset == lengths[keep]
    _assert_same_state(cache, _row(lengths[keep], 1 + 10 * keep))
    # Its own one-row buffers, sized like a restored prompt: the next tokens
    # append in place and the batch bank is no longer referenced.
    assert cache.keys.shape[0] == 1
    assert cache.keys.shape[2] == cache._reserved_capacity(lengths[keep])
    assert cache._index_reserved_tokens == lengths[keep]


def test_collapsed_cache_keeps_decoding_like_a_lone_request():
    caches = _joined(_row(9000, 1), _row(700, 11))
    caches[0].filter(mx.array([0]))
    gen_batch = _gen_batch(caches)
    bg._maybe_collapse_singleton_batch(gen_batch)
    cache, reference = gen_batch.prompt_cache[0], _row(9000, 1)

    for step in range(3):
        keys, values = _rnd((1, H, 1, D), 50 + step), _rnd((1, H, 1, D), 60 + step)
        index = _rnd((1, 1, DI), 70 + step)
        position = mx.array([[9000 + step]], dtype=mx.int32)
        for target in (cache, reference):
            target.update_and_fetch(keys, values)
            target.update_indexer(index, position)

    assert cache.offset == 9003
    _assert_same_state(cache, reference)


def test_collapse_waits_out_a_quick_rejoin():
    caches = _joined(_row(3000, 1), _row(300, 11))
    caches[0].filter(mx.array([0]))
    gen_batch = _gen_batch(caches, wait=2)

    for remaining in (1, 0):
        bg._maybe_collapse_singleton_batch(gen_batch)
        assert gen_batch._omlx_singleton_collapse_wait == remaining
        assert type(gen_batch.prompt_cache[0]) is language.BatchQSAKVCache
    bg._maybe_collapse_singleton_batch(gen_batch)
    assert type(gen_batch.prompt_cache[0]) is language.QSAKVCache


def test_no_collapse_without_a_shrink_or_with_two_rows():
    caches = _joined(_row(3000, 1), _row(300, 11))
    two_rows = _gen_batch(caches, uids=(7, 8))
    bg._maybe_collapse_singleton_batch(two_rows)
    assert type(caches[0]) is language.BatchQSAKVCache
    assert two_rows._omlx_singleton_collapse_wait == 0

    caches[0].filter(mx.array([0]))
    rejoined = _gen_batch(caches, wait=None)  # extend() cleared the wait
    bg._maybe_collapse_singleton_batch(rejoined)
    assert type(caches[0]) is language.BatchQSAKVCache


def test_collapse_hands_an_active_mtp_state_to_the_standard_step(monkeypatch):
    caches = _joined(_row(3000, 1), _row(300, 11))
    caches[0].filter(mx.array([0]))
    state = SimpleNamespace(uid=7)
    gen_batch = _gen_batch(caches, _omlx_mtp_state=state)
    calls = []
    drained = False

    def handoff(batch, mtp_state, reason):
        calls.append((mtp_state, reason))
        if drained:
            batch._omlx_mtp_state = None
        return drained

    monkeypatch.setattr(bg, "_mtp_state_valid_for_batch", lambda *_: True)
    monkeypatch.setattr(bg, "_handoff_mtp_for_late_join", handoff)

    # Drafted tokens are still queued: the caches wait for the boundary.
    bg._maybe_collapse_singleton_batch(gen_batch)
    assert type(gen_batch.prompt_cache[0]) is language.BatchQSAKVCache
    assert gen_batch._omlx_singleton_collapse_wait == 0

    drained = True
    bg._maybe_collapse_singleton_batch(gen_batch)
    assert type(gen_batch.prompt_cache[0]) is language.QSAKVCache
    assert calls == [(state, "singleton-collapse")] * 2


def test_collapse_leaves_a_batch_mtp_state_alone():
    caches = _joined(_row(3000, 1), _row(300, 11))
    caches[0].filter(mx.array([0]))
    gen_batch = _gen_batch(caches, _omlx_mtp_batch_state=object())
    bg._maybe_collapse_singleton_batch(gen_batch)
    assert type(gen_batch.prompt_cache[0]) is language.BatchQSAKVCache
    assert gen_batch._omlx_singleton_collapse_wait == 0


# --- attention level: which arm a decode step takes ---------------------------

_ARMS = (
    "_gathered_text_decode",
    "_gathered_text_prefill",
    "_gathered_batch",
    "_row_exact_gathered_verify",
    "_row_exact_masked_verify",
    "_masked_decode",
)


@pytest.fixture()
def arms(monkeypatch):
    counts = collections.Counter()
    for name in _ARMS:
        original = getattr(language.Qwen4ExpAttention, name)

        def spy(self, *args, _original=original, _name=name, **kwargs):
            counts[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(language.Qwen4ExpAttention, name, spy)
    return counts


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_collapsed_cache_decodes_on_the_gathered_arm_again(arms):
    from tests.test_qwen4_verify_attention_rows import _CONFIG, _attention, _prefill

    attn = _attention(3)
    tokens = 3 * _CONFIG.indexer_budget  # past the gathered-decode crossover

    def step(cache):
        arms.clear()
        mx.random.seed(99)
        x = mx.random.normal((1, 1, _CONFIG.hidden_size)).astype(mx.bfloat16)
        out = attn(x, mask=None, cache=cache)
        mx.eval(out)
        return out

    lone = _prefill(attn, tokens, seed=5)
    caches = _joined(_prefill(attn, tokens, seed=5), _prefill(attn, 300, seed=6))
    caches[0].filter(mx.array([0]))

    # Why the collapse exists: the one-row batch cache takes no gathered arm.
    probe = _joined(_prefill(attn, tokens, seed=5), _prefill(attn, 300, seed=6))
    probe[0].filter(mx.array([0]))
    step(probe[0])
    assert not arms

    gen_batch = _gen_batch(caches)
    bg._maybe_collapse_singleton_batch(gen_batch)
    collapsed = step(gen_batch.prompt_cache[0])
    assert arms == {"_gathered_text_decode": 1}
    expected = step(lone)
    assert arms == {"_gathered_text_decode": 1}
    np.testing.assert_array_equal(_bits(collapsed), _bits(expected))


# --- model level: a whole cache list through join, finish and collapse --------


def _tiny_model():
    from tests.test_mlx_vlm_qwen4_exp_compat import _tiny_config

    config = _tiny_config()
    mx.random.seed(1)
    model = language.LanguageModel(config.text_config, config)
    mx.eval(model.parameters())
    return model


def _feed(model, cache, rows):
    out = model(mx.array(rows, dtype=mx.int32), cache=cache)
    mx.eval(out.logits)
    return out.logits[:, -1]


def test_model_decodes_on_collapsed_caches_like_a_request_that_never_joined():
    model = _tiny_model()
    host_prompt = [2 + i % 50 for i in range(40)]
    guest_prompt = [5 + i % 40 for i in range(12)]
    shared = [7, 9, 11]  # host tokens decoded while the guest shares the batch
    alone = [13, 15, 17, 19, 21, 23]  # and after the guest has finished

    reference = model.make_cache()
    _feed(model, reference, [host_prompt])
    for token in shared:
        _feed(model, reference, [[token]])

    host, guest = model.make_cache(), model.make_cache()
    _feed(model, host, [host_prompt])
    _feed(model, guest, [guest_prompt])
    caches = scheduler._patched_extend_cache(
        scheduler._patched_merge_caches([host]),
        scheduler._patched_merge_caches([guest]),
    )
    for token in shared:
        _feed(model, caches, [[token], [token + 1]])
    for cache in caches:
        cache.filter(mx.array([0]))
    gen_batch = _gen_batch(caches)

    bg._maybe_collapse_singleton_batch(gen_batch)

    kinds = [type(cache) for cache in gen_batch.prompt_cache]
    assert kinds == [type(cache) for cache in reference]
    assert language.QSAKVCache in kinds
    for token in alone:
        got = _feed(model, gen_batch.prompt_cache, [[token]])
        want = _feed(model, reference, [[token]])
        np.testing.assert_allclose(
            np.array(got.astype(mx.float32)),
            np.array(want.astype(mx.float32)),
            rtol=1e-4,
            atol=1e-4,
        )
    qsa = kinds.index(language.QSAKVCache)
    assert gen_batch.prompt_cache[qsa].offset == reference[qsa].offset


# --- wiring: GenerationBatch.filter arms it, .next runs it, .extend disarms ---


def _generation_batch(caches):
    return SimpleNamespace(
        model=SimpleNamespace(),
        uids=[7, 8],
        prompt_cache=caches,
        tokens=[[1], [2]],
        samplers=[None, None],
        logits_processors=[[], []],
        max_tokens=[9, 9],
        stop_sequences=[[], []],
        _current_tokens=None,
        _current_logprobs=[],
        _next_tokens=mx.array([1, 2]),
        _next_logprobs=[None, None],
        _token_context=[None, None],
        _num_tokens=[1, 1],
        _matchers=[None, None],
    )


def test_generation_batch_arms_runs_and_disarms_the_collapse(monkeypatch):
    from mlx_lm.generate import GenerationBatch

    bg.apply()
    batch = _generation_batch(_joined(_row(3000, 1), _row(300, 11)))

    GenerationBatch.filter(batch, [0, 1])
    assert getattr(batch, "_omlx_singleton_collapse_wait", None) is None
    GenerationBatch.filter(batch, [0])
    assert batch.uids == [7]
    assert batch._omlx_singleton_collapse_wait == bg._SINGLETON_COLLAPSE_WAIT_STEPS

    seen = []
    monkeypatch.setattr(bg, "_maybe_collapse_singleton_batch", seen.append)
    monkeypatch.setattr(bg, "_is_mtp_batch_eligible", lambda _: False)
    monkeypatch.setattr(bg, "_is_mtp_eligible", lambda _: False)
    monkeypatch.setattr(bg, "_drop_mtp_state", lambda *_, **__: None)
    monkeypatch.setattr(GenerationBatch, "_step", lambda self: ([], []), raising=False)
    kept = batch.uids
    batch.uids = []  # mlx-lm's next() returns before stepping an empty batch
    assert GenerationBatch.next(batch) == []
    assert seen == [batch]
    batch.uids = kept

    donor = _generation_batch(scheduler._patched_merge_caches([[_row(200, 21)]]))
    donor.uids, donor._next_tokens = [9], mx.array([3])
    for name in ("tokens", "samplers", "logits_processors", "max_tokens"):
        setattr(donor, name, getattr(donor, name)[:1])
    for name in ("stop_sequences", "_next_logprobs", "_token_context"):
        setattr(donor, name, getattr(donor, name)[:1])
    donor._num_tokens, donor._matchers = [1], [None]
    monkeypatch.setattr(bg, "_reconcile_mtp_batch_to_standard", lambda _: True)
    GenerationBatch.extend(batch, donor)
    assert batch.uids == [7, 9]
    assert batch._omlx_singleton_collapse_wait is None
