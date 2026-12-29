# SPDX-License-Identifier: Apache-2.0
"""Tests for the DEBUG-only prefix-cache divergence probe (issue #1003)."""

import logging
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from omlx.cache.paged_cache import compute_block_hash
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, _CacheKeys, _InflightStoreInfo

_TEXT_ONLY = _CacheKeys(None, None, None)


class _FakeTokenizer:
    def decode(self, ids):
        return "".join(chr(ord("a") + (i % 26)) for i in ids)


def _make_scheduler(block_size=2048):
    sched = object.__new__(Scheduler)
    sched._cache_probe_seqs = deque(maxlen=4)
    sched.tokenizer = _FakeTokenizer()
    sched.config = MagicMock(spec=[])
    sched.config.paged_cache_block_size = block_size
    return sched


def _request(prompt_ids, cached_tokens=0, request_id="req-new", keys=_TEXT_ONLY):
    return SimpleNamespace(
        request_id=request_id,
        prompt_token_ids=prompt_ids,
        cached_tokens=cached_tokens,
        vlm_extra_keys_for_cache=keys.extra_keys,
        vlm_extra_key_token_start_for_cache=keys.extra_key_token_start,
        vlm_extra_key_ranges_for_cache=keys.extra_key_ranges,
    )


_HEADER = (
    "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"
)
_END = "<｜hy_end:opensource｜>"


@pytest.fixture
def hy_replay(tmp_path):
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab[".Ċ"] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab, [(".", "Ċ")]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_tokens(
        [
            "<｜hy_start:opensource｜>",
            "<｜hy_middle:opensource｜>",
            _END,
            "<think:opensource>",
        ]
    )

    def encode(text, **kwargs):
        return tokenizer.encode(text, add_special_tokens=False).ids

    sched = _make_scheduler(32)
    sched.model = SimpleNamespace(
        model_type="hy_v4_flash", args=SimpleNamespace(max_position_embeddings=8192)
    )
    sched.tokenizer = SimpleNamespace(backend_tokenizer=tokenizer, encode=encode)
    sched.config.max_num_seqs = 1
    sched.config.model_name = "hy"
    sched.paged_cache_manager = SimpleNamespace(cache_revision="rev")
    sched.block_aware_cache = object()
    sched.paged_ssd_cache_manager = PagedSSDCacheManager(
        tmp_path, 1024**3, expected_block_size=32
    )
    sched._detect_boundary_snapshot_need = lambda: True
    sched.moe_offload_stats = None
    sched._inflight_store_info = {}
    sched._inflight_store_futures = {}
    sched.waiting = deque()
    sched.requests = {}
    sched._hy4_replay = None
    try:
        yield sched, encode
    finally:
        sched.paged_ssd_cache_manager.close()


def _save_history(sched, ids, extra_keys=None):
    parent = None
    for start in range(0, len(ids), 32):
        part = ids[start : start + 32]
        key = compute_block_hash(
            parent, part, extra_keys, model_name="hy", cache_revision="rev"
        )
        manager = sched.paged_ssd_cache_manager
        state = mx.array(part, dtype=mx.int32).reshape(1, 1, -1, 1)
        assert manager.save_block(
            key,
            [("__cache_list__", [(state, state)] * 3)],
            len(part),
            model_name="hy",
            layer_cache_types=["CacheList"],
            parent_hash=parent,
            tail_terminal=len(part) < 32,
        )
        parent = key
    return key


def _admit(sched, ids, limit=4096, **kwargs):
    request = Request("hy", ids, SamplingParams(), prompt_token_limit=limit, **kwargs)
    sched.add_request(request)
    assert request.num_prompt_tokens == len(request.prompt_token_ids)
    sched.requests.clear()
    sched.waiting.clear()
    return request.prompt_token_ids


def test_hy4_replays_longest_matching_history_after_reload(hy_replay, tmp_path):
    sched, encode = hy_replay
    split = (encode(".") + encode("\n")) * 100
    first = encode(_HEADER) + split + encode(_END)
    second = first + encode("next" + _HEADER) + split + encode(_END)
    _save_history(sched, first)
    _save_history(sched, second)
    prompt = encode((_HEADER + ".\n" * 100 + _END + "next") * 2 + _HEADER)
    expected = second + encode("next" + _HEADER)
    assert _admit(sched, prompt) == expected
    sched.paged_ssd_cache_manager.close()
    sched.paged_ssd_cache_manager = PagedSSDCacheManager(
        tmp_path, 1024**3, expected_block_size=32
    )
    sched._hy4_replay = None
    assert _admit(sched, prompt) == expected
    sched.paged_cache_manager.cache_revision = "other"
    assert _admit(sched, prompt) == prompt


def test_hy4_replays_only_at_shared_token_boundaries(hy_replay):
    sched, encode = hy_replay
    start = encode(_HEADER)
    padding = encode("x") * (31 - len(start))
    first = start + padding + encode(".")
    prompt = start + padding + encode(".\n" + _END + "next")
    _save_history(sched, first)
    assert _admit(sched, prompt) == prompt
    _save_history(sched, first + encode("\n" + _END))
    assert _admit(sched, prompt) == first + encode("\n" + _END + "next")


def test_hy4_pending_reply_precedes_cache_freshness_lookup(hy_replay):
    sched, encode = hy_replay
    prefix = encode(_HEADER) + encode(".") + encode("\n")
    sched._inflight_store_info["unknown"] = _InflightStoreInfo(tokens=[999999])
    sched._inflight_store_futures["unknown"] = Future()
    sched._inflight_store_info["previous"] = _InflightStoreInfo(tokens=prefix)
    sched._inflight_store_futures["previous"] = Future()
    prompt = encode(_HEADER + ".\n" + _END + _HEADER)
    assert _admit(sched, prompt) == prefix + encode(_END + _HEADER)
    assert _admit(sched, prompt, limit=len(prompt)) == prompt
    assert _admit(sched, prompt, bypass_prefix_cache=True) == prompt
    assert _admit(sched, prompt, adapter="other") == prompt
    assert _admit(sched, prompt, vlm_cache_key_ranges=[(1, "image")]) == prompt
    assert _admit(sched, prompt, vlm_inputs_embeds=object()) == prompt
    assert _admit(sched, prompt, vlm_extra_kwargs={"position_ids": [0]}) == prompt
    sched.model.model_type = "qwen4_exp"
    assert _admit(sched, prompt) == prompt
    sched.model.model_type = "hy_v4_flash"
    sched._inflight_store_futures["previous"].cancel()
    assert _admit(sched, prompt) == prompt


def test_hy4_replay_keeps_exact_branch_and_generation_room(hy_replay):
    sched, encode = hy_replay
    split = encode(_HEADER) + encode(".") + encode("\n" + _END)
    rendered = encode(_HEADER + ".\n" + _END)
    prompt = rendered + encode(_HEADER)
    _save_history(sched, split)
    sched.model.args.max_position_embeddings = len(prompt) + SamplingParams().max_tokens
    assert _admit(sched, prompt) == prompt
    sched.model.args.max_position_embeddings += 1
    assert _admit(sched, prompt) == split + encode(_HEADER)
    _save_history(sched, rendered)
    assert _admit(sched, prompt) == prompt


def test_hy4_replay_checks_text_roles_and_control_tokens(hy_replay):
    sched, encode = hy_replay
    split = encode(".") + encode("\n")
    prompt = encode(_HEADER + ".\n" + _END + _HEADER)
    _save_history(sched, encode(_HEADER) + split + encode(_END), ("image",))
    assert _admit(sched, prompt) == prompt
    _save_history(sched, encode(_HEADER) + split + encode(_END))
    edited = encode(_HEADER + ". " + _END + _HEADER)
    assert _admit(sched, edited) == edited
    other = encode(".\n" + _HEADER + "same" + _END + _HEADER)
    _save_history(sched, split + encode(_HEADER + "same" + _END))
    assert _admit(sched, other) == other
    literal = [token for char in "<think:opensource>" for token in encode(char)]
    control = encode("<think:opensource>")
    _save_history(sched, encode(_HEADER) + literal + encode(_END))
    tagged = encode(_HEADER) + control + encode(_END + _HEADER)
    assert _admit(sched, tagged) == tagged
    nested = encode(_HEADER + "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>")
    _save_history(sched, nested + split + encode(_END))
    malformed = nested + encode(".\n" + _END + _HEADER)
    assert _admit(sched, malformed) == malformed


def test_hy4_replay_forgets_evicted_branches(hy_replay):
    sched, encode = hy_replay
    split = encode(_HEADER) + encode(".") + encode("\n" + _END)
    key = _save_history(sched, split)
    prompt = encode(_HEADER + ".\n" + _END + _HEADER)
    assert _admit(sched, prompt) == split + encode(_HEADER)
    sched.paged_ssd_cache_manager.delete_block(key)
    assert _admit(sched, prompt) == prompt


class TestCommonPrefixLen:
    def test_identical(self):
        assert Scheduler._common_prefix_len([1, 2, 3], [1, 2, 3]) == 3

    def test_divergent(self):
        assert Scheduler._common_prefix_len([1, 2, 3, 4], [1, 2, 9, 4]) == 2

    def test_length_mismatch(self):
        assert Scheduler._common_prefix_len([1, 2], [1, 2, 3, 4]) == 2

    def test_empty(self):
        assert Scheduler._common_prefix_len([], [1]) == 0


class TestDivergenceProbe:
    def test_logs_divergence_offset_and_context(self, caplog):
        sched = _make_scheduler()
        stored = list(range(100))
        sched._cache_probe_seqs.append(("req-old", stored, _TEXT_ONLY))
        prompt = list(range(50)) + [999] + list(range(51, 80))

        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt))

        text = caplog.text
        assert "prefix probe vs stored req-old" in text
        assert "common_prefix=50/80" in text
        assert "first divergence at token 50" in text

    def test_full_match_logs_no_divergence_line(self, caplog):
        sched = _make_scheduler()
        stored = list(range(100))
        sched._cache_probe_seqs.append(("req-old", stored, _TEXT_ONLY))
        # Prompt extends the stored sequence — common prefix covers all
        # reusable tokens, so only the summary line should be emitted.
        prompt = stored + [200, 201]

        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt, cached_tokens=100))

        assert "prefix probe" in caplog.text
        assert "first divergence" not in caplog.text

    def test_picks_best_matching_stored_sequence(self, caplog):
        sched = _make_scheduler()
        sched._cache_probe_seqs.append(("req-a", [9, 9, 9], _TEXT_ONLY))
        sched._cache_probe_seqs.append(("req-b", [1, 2, 3, 4, 5], _TEXT_ONLY))
        prompt = [1, 2, 3, 7, 7]

        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt))

        assert "vs stored req-b" in caplog.text
        assert "common_prefix=3/5" in caplog.text

    def test_large_reprefill_logs_one_info_line(self, caplog):
        """A big re-prefill that shared at least one block with a stored
        sequence gets a single INFO line naming the divergence position
        (#2333/#2349 triage), with no decoded prompt content at INFO."""
        sched = _make_scheduler()
        stored = list(range(10000))
        sched._cache_probe_seqs.append(("req-old", stored, _TEXT_ONLY))
        # Diverges at 8000: reused 6144 (3 blocks), re-prefills 6000.
        prompt = list(range(8000)) + [999999] * 4143

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt, cached_tokens=6144))

        infos = [r for r in caplog.records if r.levelno == logging.INFO]
        assert len(infos) == 1
        msg = infos[0].getMessage()
        assert "re-prefills 5999 of 12143 tokens" in msg
        assert "(reused 6144)" in msg
        assert "req-old" in msg
        assert "shares the first 8000 of 10000 comparable tokens" in msg
        # Prompt content must not leak into INFO (decoded context is DEBUG).
        assert "stored=..." not in msg

    def test_small_reprefill_stays_silent_at_info(self, caplog):
        sched = _make_scheduler()
        stored = list(range(9000))
        sched._cache_probe_seqs.append(("req-old", stored, _TEXT_ONLY))
        # Only ~1900 tokens re-prefilled: below the INFO threshold.
        prompt = list(range(9000)) + [7] * 100

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt, cached_tokens=7200))

        assert caplog.text == ""

    def test_unrelated_prompt_stays_silent_at_info(self, caplog):
        """Shared prefix below one block means the stored cache was never
        relevant to this prompt: a plain cold prefill logs nothing."""
        sched = _make_scheduler()
        sched._cache_probe_seqs.append(("req-old", list(range(9000)), _TEXT_ONLY))
        prompt = [500000 + i for i in range(9000)]

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt, cached_tokens=0))

        assert caplog.text == ""

    def test_cache_loss_signature_logged(self, caplog):
        """Stored sequence covers the whole prompt but nothing was served:
        the INFO line must expose the reused=0 vs shared=full mismatch."""
        sched = _make_scheduler()
        stored = list(range(12000))
        sched._cache_probe_seqs.append(("req-old", stored, _TEXT_ONLY))
        prompt = list(range(12000))

        with caplog.at_level(logging.INFO, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request(prompt, cached_tokens=0))

        msg = caplog.text
        assert "re-prefills 12000 of 12000 tokens (reused 0)" in msg
        assert "shares the first 12000 of 12000 comparable tokens" in msg

    def test_noop_without_stored_sequences(self, caplog):
        sched = _make_scheduler()
        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request([1, 2, 3]))
        assert caplog.text == ""

    def test_noop_with_empty_prompt(self, caplog):
        sched = _make_scheduler()
        sched._cache_probe_seqs.append(("req-old", [1, 2], _TEXT_ONLY))
        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request([]))
        assert caplog.text == ""

    def test_decode_failure_is_tolerated(self, caplog):
        sched = _make_scheduler()
        sched.tokenizer = MagicMock()
        sched.tokenizer.decode.side_effect = RuntimeError("boom")
        sched._cache_probe_seqs.append(("req-old", [1, 2, 3, 4], _TEXT_ONLY))

        with caplog.at_level(logging.DEBUG, logger="omlx.scheduler"):
            sched._log_prefix_divergence(_request([1, 9, 9, 9]))

        assert "first divergence at token 1" in caplog.text
        assert "<decode failed>" in caplog.text


class TestJunctionEnd:
    """A prompt that leaves a recent sequence off the grid plans a shared tail there."""

    @staticmethod
    def _plan(
        stored,
        prompt,
        cached,
        *,
        gen_start=0,
        stateful=True,
        skip_cache_store=False,
        stored_keys=_TEXT_ONLY,
        keys=_TEXT_ONLY,
        prefill_ms=None,
        layers=(),
    ):
        sched = _make_scheduler()
        sched.model = SimpleNamespace(make_cache=lambda: layers)
        sched._boundary_snapshot_required = stateful
        if prefill_ms:
            sched._note_prefill_speed(320, prefill_ms)
        if stored is not None:
            sched._cache_probe_seqs.append(("req-old", stored, stored_keys))
        request = _request(prompt, cached_tokens=cached, keys=keys)
        request.generation_prompt_start = gen_start
        request.skip_cache_store = skip_cache_store
        sched._log_prefix_divergence(request)
        sched._resolve_junction_end(request)
        return getattr(request, "junction_end", 0)

    def test_plans_the_branch_point_the_lookup_could_not_reuse(self):
        stored = list(range(6000))
        prompt = list(range(5000)) + [-1] * 200
        # 5000 shared tokens, 4096 restorable: 904 tokens the tail saves.
        assert self._plan(stored, prompt, 4096, gen_start=5190) == 5000
        assert (
            self._plan(stored, prompt, 4096, gen_start=5190, skip_cache_store=True) == 0
        )

    @pytest.mark.parametrize(
        "prefill_ms,cached,recurrent,expected",
        [
            (None, 0, False, 0),
            (100.0, 0, False, 0),
            (700.0, 0, False, 149),
            (700.0, 80, False, 0),
            (700.0, 0, True, 0),
        ],
    )
    def test_slow_prefill_keeps_a_short_shared_head_of_keys(
        self, prefill_ms, cached, recurrent, expected
    ):
        prompt = list(range(149)) + [-1] * 171
        layers = [KVCache(), ArraysCache(2) if recurrent else RotatingKVCache(8)]
        planned = self._plan(
            list(range(164)), prompt, cached, prefill_ms=prefill_ms, layers=layers
        )
        assert planned == expected

    @pytest.mark.parametrize(
        "second_image,expected",
        [
            ("img-a+b", 5000),
            ("img-a+c", 3000),
        ],
    )
    def test_branch_ends_where_the_image_keys_differ(self, second_image, expected):
        stored = list(range(6000))
        prompt = list(range(5000)) + [-1] * 200
        keys = _CacheKeys(
            ("img-a+b",), 1000, [(1000, ("img-a",)), (3000, ("img-a+b",))]
        )
        stored_keys = _CacheKeys(
            (second_image,), 1000, [(1000, ("img-a",)), (3000, (second_image,))]
        )
        assert (
            self._plan(
                stored,
                prompt,
                0,
                gen_start=5190,
                stored_keys=stored_keys,
                keys=keys,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "name,stored,prompt,cached,gen_start,stateful",
        [
            # 392 saved tokens do not pay for a snapshot and its files.
            (
                "small gain",
                list(range(6000)),
                list(range(5000)) + [-1] * 200,
                4608,
                5190,
                True,
            ),
            # The prompt runs into the generation prompt: a tail replay covers it.
            (
                "at the marker",
                list(range(6000)),
                list(range(5000)) + [-1] * 200,
                4096,
                4990,
                True,
            ),
            # Attention-only models resume anywhere a block ends.
            (
                "stateless model",
                list(range(6000)),
                list(range(5000)) + [-1] * 200,
                4096,
                5190,
                False,
            ),
        ],
    )
    def test_plans_nothing(self, name, stored, prompt, cached, gen_start, stateful):
        assert (
            self._plan(stored, prompt, cached, gen_start=gen_start, stateful=stateful)
            == 0
        ), name
