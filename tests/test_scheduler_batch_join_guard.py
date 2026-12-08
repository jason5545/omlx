# SPDX-License-Identifier: Apache-2.0
"""Batch-join memory guard.

A request admitted while other rows are running is merged into one batch
cache, and ``BatchKVCache.merge`` pads every row to the longest one. On
2026-12-08 a 2,096-token request joined a 429,819-token one on a 128 GB Mac:
footprint went from 62.6 GB to 118.5 GB in 15 s and the machine went down.
Admission had priced only the new request's own KV (86 MB).

The cases below use that day's three joins (154k, 285k and 430k tokens) with
the memory the server log reported just before each.
"""

from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from omlx import scheduler as scheduler_module
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig

GB = 1024**3
# Qwen4-35B-A3B with the loop sidecar: 18 QSA caches of
# 2 * kv_heads(2) * head_dim(256) * bf16 + indexer(128) * bf16 + 24 bytes.
QWEN4_KV_BYTES_PER_TOKEN = 18 * (2 * 2 * 256 * 2 + 128 * 2 + 24)


def _request(request_id: str, prompt_tokens: int, output_tokens: int = 0) -> Request:
    req = Request(
        request_id=request_id,
        prompt="",
        sampling_params=SamplingParams(max_tokens=8),
    )
    req.num_prompt_tokens = prompt_tokens
    req.output_token_ids = [0] * output_tokens
    return req


def _stub(
    *,
    running=(),
    prefilling=(),
    current_gb: float = 62.6,
    limit_gb: float = 115.9,
):
    stub = SimpleNamespace(
        memory_monitor=SimpleNamespace(
            estimate_resident_kv_bytes=lambda tokens, **_: (
                int(tokens) * QWEN4_KV_BYTES_PER_TOKEN
            )
        ),
        running={r.request_id: r for r in running},
        prefilling=deque(prefilling),
        _BATCH_JOIN_MIN_CHARGE_BYTES=Scheduler._BATCH_JOIN_MIN_CHARGE_BYTES,
        _BATCH_JOIN_RESERVE_BYTES=Scheduler._BATCH_JOIN_RESERVE_BYTES,
        _BATCH_JOIN_RECHECK_S=Scheduler._BATCH_JOIN_RECHECK_S,
        _admission_limit_bytes=lambda: int(limit_gb * GB),
        _current_usage_bytes=lambda: int(current_gb * GB),
    )
    stub._batch_join_charge = lambda request: Scheduler._batch_join_charge(
        stub, request
    )
    return stub


@pytest.fixture
def mac_memory(monkeypatch):
    """Set what the Mac reports as available and what MLX holds pooled."""
    calls = {"vm_stats": 0}

    def set_memory(available_gb: float | None, pool_gb: float = 0.0):
        def vm_stats():
            calls["vm_stats"] += 1
            if available_gb is None:
                return None
            return {"free": int(available_gb * GB), "inactive": 0, "speculative": 0}

        monkeypatch.setattr(
            scheduler_module.psutil_compat, "get_macos_vm_stats", vm_stats
        )
        monkeypatch.setattr(
            scheduler_module.mx, "get_cache_memory", lambda: int(pool_gb * GB)
        )
        return calls

    return set_memory


def test_charge_is_padded_merge_plus_the_copy_when_a_row_leaves():
    stub = _stub(running=[_request("long", 429_819, 283)])
    charge, rows, longest = Scheduler._batch_join_charge(stub, _request("new", 2_096))
    assert (rows, longest) == (2, 430_102)
    # Two padded rows for the merge, one more copy when the short row leaves.
    assert charge == 3 * 430_102 * QWEN4_KV_BYTES_PER_TOKEN
    assert 50 * GB < charge < 51 * GB


def test_charge_counts_prefilling_rows_and_the_new_request_when_it_is_longest():
    stub = _stub(
        running=[_request("a", 3_000)], prefilling=[_request("b", 5_000)]
    )
    charge, rows, longest = Scheduler._batch_join_charge(stub, _request("new", 300_000))
    assert (rows, longest) == (3, 300_000)
    assert charge == 5 * 300_000 * QWEN4_KV_BYTES_PER_TOKEN


def test_no_charge_when_nothing_is_admitted_or_nothing_can_be_estimated():
    assert Scheduler._batch_join_charge(_stub(), _request("new", 2_096)) == (0, 0, 0)
    stub = _stub(running=[_request("long", 430_000)])
    stub.memory_monitor = None
    assert Scheduler._batch_join_charge(stub, _request("new", 2_096)) == (0, 0, 0)


def test_430k_join_that_took_the_mac_down_is_deferred(mac_memory, caplog):
    mac_memory(available_gb=28.2, pool_gb=1.7)
    stub = _stub(running=[_request("long", 429_819, 283)], current_gb=62.6)
    with caplog.at_level("INFO", logger="omlx.scheduler"):
        assert Scheduler._batch_join_deferred(stub, _request("new", 2_096)) is True
    assert "Batch join deferred for new" in caplog.text
    assert "padded to 430102 tokens" in caplog.text


def test_285k_join_that_left_6gb_available_is_deferred(mac_memory):
    mac_memory(available_gb=24.2, pool_gb=4.9)
    stub = _stub(running=[_request("long", 285_314, 4_955)], current_gb=72.5)
    assert Scheduler._batch_join_deferred(stub, _request("new", 3_273)) is True


def test_154k_join_that_fit_is_still_allowed(mac_memory):
    mac_memory(available_gb=37.3, pool_gb=2.0)
    stub = _stub(running=[_request("long", 154_487, 3_216)], current_gb=58.7)
    assert Scheduler._batch_join_deferred(stub, _request("new", 2_802)) is False


def test_short_rows_join_without_reading_the_mac_memory(mac_memory):
    calls = mac_memory(available_gb=0.5)
    stub = _stub(running=[_request("a", 3_000)], current_gb=110.0)
    assert Scheduler._batch_join_deferred(stub, _request("new", 2_000)) is False
    assert calls["vm_stats"] == 0


def test_long_request_joining_a_short_running_row_is_deferred(mac_memory):
    mac_memory(available_gb=28.2, pool_gb=1.7)
    stub = _stub(running=[_request("short", 2_096)], current_gb=46.0)
    assert Scheduler._batch_join_deferred(stub, _request("long", 430_000)) is True


def test_admission_line_defers_even_with_memory_available(mac_memory):
    calls = mac_memory(available_gb=200.0)
    stub = _stub(
        running=[_request("long", 430_000)], current_gb=80.0, limit_gb=115.9
    )
    assert Scheduler._batch_join_deferred(stub, _request("new", 2_096)) is True
    assert calls["vm_stats"] == 0


def test_no_limit_and_no_vm_stats_does_not_defer(mac_memory):
    mac_memory(available_gb=None)
    stub = _stub(running=[_request("long", 430_000)], limit_gb=0.0)
    assert Scheduler._batch_join_deferred(stub, _request("new", 2_096)) is False


def test_decision_is_reused_within_the_recheck_window_and_logged_once(
    mac_memory, caplog
):
    calls = mac_memory(available_gb=28.2, pool_gb=1.7)
    stub = _stub(running=[_request("long", 430_000)])
    new = _request("new", 2_096)
    with caplog.at_level("INFO", logger="omlx.scheduler"):
        assert Scheduler._batch_join_deferred(stub, new) is True
        assert Scheduler._batch_join_deferred(stub, new) is True
        assert calls["vm_stats"] == 1
        # Past the window the Mac is read again, but the line is not repeated.
        stub._batch_join_check = (new.request_id, 0.0, True)
        assert Scheduler._batch_join_deferred(stub, new) is True
        assert calls["vm_stats"] == 2
    assert caplog.text.count("Batch join deferred") == 1


def test_deferred_request_is_admitted_once_the_long_row_finishes(mac_memory):
    mac_memory(available_gb=28.2, pool_gb=1.7)
    stub = _stub(running=[_request("long", 430_000)])
    new = _request("new", 2_096)
    assert Scheduler._batch_join_deferred(stub, new) is True
    stub.running.clear()
    stub._batch_join_check = (new.request_id, 0.0, True)
    assert Scheduler._batch_join_deferred(stub, new) is False


def _real_scheduler() -> Scheduler:
    model = MagicMock()
    model.layers = []
    model.config = SimpleNamespace(
        num_hidden_layers=32,
        num_key_value_heads=8,
        num_attention_heads=32,
        head_dim=192,
    )
    del model.make_cache
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    config = SchedulerConfig(
        max_num_seqs=8, prefill_step_size=2048, paged_cache_block_size=0
    )
    return Scheduler(model=model, tokenizer=tokenizer, config=config)


def test_schedule_waiting_keeps_the_request_queued_without_failing_it(mac_memory):
    """Wiring: the scheduler's own admission loop leaves the request at the
    head of the queue and returns no error for it."""
    mac_memory(available_gb=28.2, pool_gb=1.7)
    scheduler = _real_scheduler()
    scheduler.memory_monitor = SimpleNamespace(
        estimate_resident_kv_bytes=lambda tokens, **_: (
            int(tokens) * QWEN4_KV_BYTES_PER_TOKEN
        )
    )
    scheduler._ensure_batch_generator = MagicMock()
    long_row = _request("long", 429_819, 283)
    scheduler.running[long_row.request_id] = long_row
    new = _request("new", 2_096)
    scheduler.waiting.append(new)

    scheduled, rejected = scheduler._schedule_waiting()

    assert (scheduled, rejected) == ([], [])
    assert list(scheduler.waiting) == [new]
    scheduler._ensure_batch_generator.assert_not_called()
    assert scheduler._memory_admission_blocked_request_id is None

    # The long row finishes: nothing is admitted, so the request goes through.
    scheduler.running.clear()
    scheduler._batch_join_check = None
    scheduler.batch_generator = None
    scheduler._schedule_waiting()
    scheduler._ensure_batch_generator.assert_called_once()
