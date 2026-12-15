import asyncio
import pytest
from tests.engine.duplex.test_deadline_pacing_scheduler import (
    FakeClock, _active_response_harness, _continuation_kwargs, _install_fake_clock,
    append_audio, close_harness,
)


@pytest.mark.asyncio
async def test_late_input(monkeypatch):
    clock = FakeClock(start=100.0)
    real_sleep = asyncio.sleep
    _install_fake_clock(monkeypatch, clock=clock, real_sleep=real_sleep)
    h = await _active_response_harness()
    try:
        runner = h.runner
        assert not h.session.config.extra_body.get("basic_dual_span", False)
        runner.model_state.last_native_submit_monotonic = 100.0
        if hasattr(runner, "_committed_audio_anchor"):
            runner._committed_audio_anchor = 100.0
        h.session.clear_playback_cursor()
        h.session.mark_audio_sent(40)
        clock.value = 100.4
        baseline = len(h.port.submissions)
        gate = asyncio.Event()
        async def pause(delay):
            if delay > 0.05:
                await gate.wait()
            await real_sleep(0)
        monkeypatch.setattr(asyncio, "sleep", pause)
        work = asyncio.create_task(runner._schedule_silence_continuation(
            runner.model.silence_unit_payload(), **_continuation_kwargs(h)
        ))
        for _ in range(15):
            await real_sleep(0)
        before = len(h.port.submissions) - baseline
        clock.value = 100.8
        h.submit(append_audio(value=0.1, is_speech=True))
        for _ in range(100):
            await real_sleep(0)
        after = len(h.port.submissions) - baseline
        clock.value = 101.25
        gate.set()
        await work
        for _ in range(15):
            await real_sleep(0)
        final = len(h.port.submissions) - baseline
        print("Stage submissions before input, after input, after deadline:", before, after, final)
        assert (before, after, final) == (0, 1, 1)
    finally:
        monkeypatch.setattr(asyncio, "sleep", real_sleep)
        await close_harness(h)

