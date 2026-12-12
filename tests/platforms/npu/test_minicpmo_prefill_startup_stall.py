# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthetic prefill warmup must fail on a stall, not on total wall clock.

A cold NPU node runs graph capture inside the first synthetic request, so the
old per-request deadline (30 s) aborted warmups that were still progressing
(nightly #13986: "captured 16 frames" at the abort, same request ~4 s warm).
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("vllm_ascend")

from vllm_omni.platforms.npu.worker import prefill_startup

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


async def _slow_stream(count: int, gap_s: float):
    await asyncio.sleep(gap_s)
    for index in range(count):
        yield {"output": index}
        if index + 1 < count:
            await asyncio.sleep(gap_s)


async def _stalled_stream():
    await asyncio.Event().wait()
    yield {"output": 0}  # pragma: no cover - the wait above never returns


def test_drain_prefill_tolerates_a_request_that_outlives_its_budget():
    """Three outputs 0.15 s apart exceed a 0.3 s stall budget but keep moving."""
    loop = asyncio.new_event_loop()
    try:
        started = loop.time()
        loop.run_until_complete(prefill_startup._drain_prefill(_slow_stream(3, 0.15), stall_timeout=0.3))
        elapsed = loop.time() - started
    finally:
        loop.close()
    # The request's total wall clock (~0.45 s) outlasts the budget it was
    # allowed to stall for, which the old total-deadline form would have cut.
    assert elapsed > 0.3


def test_drain_prefill_fails_when_no_output_arrives():
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(prefill_startup._drain_prefill(_stalled_stream(), stall_timeout=0.2))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, prefill_startup._DEFAULT_FIRST_REQUEST_TIMEOUT_S),
        ("45", 45.0),
        (" 90 ", 90.0),
        ("zero", prefill_startup._DEFAULT_FIRST_REQUEST_TIMEOUT_S),
        ("-1", prefill_startup._DEFAULT_FIRST_REQUEST_TIMEOUT_S),
    ],
)
def test_first_request_timeout_reads_the_override(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv(prefill_startup.PREFILL_STARTUP_TIMEOUT_ENV, raising=False)
    else:
        monkeypatch.setenv(prefill_startup.PREFILL_STARTUP_TIMEOUT_ENV, raw)
    assert prefill_startup._first_request_timeout() == expected


def test_first_request_budget_covers_a_cold_capture():
    """The default must leave room for capture on a cold node (#11941)."""
    assert prefill_startup._DEFAULT_FIRST_REQUEST_TIMEOUT_S >= 120
    assert prefill_startup._DEFAULT_FOLLOWUP_TIMEOUT_S >= 30
