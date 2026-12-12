# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import os
import random
from contextlib import aclosing
from pathlib import Path

import torch
from filelock import AsyncFileLock
from vllm import SamplingParams
from vllm.logger import init_logger

from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor
from vllm_omni.platforms.npu.worker.prefill_graph import (
    TALKER_STARTUP_LENGTHS,
    TALKER_STARTUP_PREFIX,
    THINKER_STARTUP_LENGTHS,
    THINKER_STARTUP_PREFIX,
)

logger = init_logger(__name__)

#: Budget for one output of the first synthetic request per prefix, in seconds.
PREFILL_STARTUP_TIMEOUT_ENV = "MINICPMO_NPU_PREFILL_STARTUP_TIMEOUT"
# A cold node runs graph capture inside the first synthetic request, so this
# budget covers *one output arriving*, not the whole request: nightly #13986
# aborted a talker precapture that was still progressing ("captured 16
# frames") while the same request finished in ~4 s on a warm run. Keep it
# bounded so a request that genuinely stops producing output still fails fast.
_DEFAULT_FIRST_REQUEST_TIMEOUT_S = 180.0
#: Budget for one output of the remaining synthetic requests.
_DEFAULT_FOLLOWUP_TIMEOUT_S = 60.0


def _first_request_timeout() -> float:
    """First synthetic-request budget, overridable for slow or cold nodes."""
    raw = os.getenv(PREFILL_STARTUP_TIMEOUT_ENV, "").strip()
    if not raw:
        return _DEFAULT_FIRST_REQUEST_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number", PREFILL_STARTUP_TIMEOUT_ENV, raw)
        return _DEFAULT_FIRST_REQUEST_TIMEOUT_S
    if value <= 0:
        logger.warning("Ignoring %s=%r: must be positive", PREFILL_STARTUP_TIMEOUT_ENV, raw)
        return _DEFAULT_FIRST_REQUEST_TIMEOUT_S
    return value


async def precapture_prefill(engine, *, shared_dir: str | None = None):
    if shared_dir is None:
        await _run_prefill_precapture(engine)
        return

    directory = Path(shared_dir)
    done = directory / "minicpmo-prefill.done"
    async with AsyncFileLock(directory / "minicpmo-prefill.lock"):
        if not done.exists():
            await _run_prefill_precapture(engine)
            done.touch()


async def _run_prefill_precapture(engine):
    if "MiniCPMO45" not in str(engine.model_config.architectures):
        raise ValueError("Prefill precapture requires MiniCPM-o 4.5")
    if marker := os.getenv("MINICPMO_NPU_THINKER_PREFILL_STARTUP"):
        await _precapture_thinker_prefill(engine, Path(marker))
    if marker := os.getenv("MINICPMO_NPU_TALKER_PREFILL_STARTUP"):
        await _precapture_talker_prefill(engine, Path(marker))


async def _drain_prefill(stream, *, stall_timeout: float):
    """Drain one synthetic request, failing only when it stops progressing.

    ``stall_timeout`` bounds the wait for each individual output rather than
    the request's total wall clock: a cold node may spend well over the total
    budget on capture while still making progress, and cutting it there fails
    a warmup that would have completed.
    """
    async with aclosing(stream) as outputs:
        while True:
            try:
                await asyncio.wait_for(anext(outputs), timeout=stall_timeout)
            except StopAsyncIteration:
                return


async def _precapture_thinker_prefill(engine, marker):
    """Capture and verify bounded single-row prompt lengths before HTTP serving."""
    tokenizer = await engine.get_tokenizer()
    tokens = tokenizer.encode(
        "A harbor pilot watches the wind turn while crews check the channel markers and write their notes.",
        add_special_tokens=False,
    )
    randomizer = random.Random(19)
    marker.touch(exist_ok=False)
    try:
        lengths = list(THINKER_STARTUP_LENGTHS) + [128, 144, 160]
        for index, length in enumerate(lengths):
            prompt = {"prompt_token_ids": randomizer.choices(tokens, k=length)}
            request_id = f"{THINKER_STARTUP_PREFIX}{index}"
            stream = engine.generate(
                prompt=prompt,
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                request_id=request_id,
                output_modalities=["text"],
            )
            await _drain_prefill(
                stream,
                stall_timeout=_first_request_timeout() if index == 0 else _DEFAULT_FOLLOWUP_TIMEOUT_S,
            )
    finally:
        marker.unlink()
    logger.info("[thinker-prefill-startup] finished synthetic prefill requests")


async def _precapture_talker_prefill(engine, marker):
    """Qualify both Talker replicas on synthetic handoffs before HTTP serving."""
    tts_config = engine.model_config.hf_config.tts_config
    llm_dim = int(tts_config["llm_dim"] if isinstance(tts_config, dict) else tts_config.llm_dim)
    tokenizer = await engine.get_tokenizer()
    token_pool = tokenizer.encode(
        "The station reports a quiet afternoon as the boats return with their crew and supplies.",
        add_special_tokens=False,
    )
    rnd = random.Random(23)
    generator = torch.Generator(device="cpu").manual_seed(23)
    params = list(engine.default_sampling_params_list)
    params[1] = SamplingParams(temperature=0.0, min_tokens=0, max_tokens=16, detokenize=False)
    marker.touch(exist_ok=False)
    try:
        lengths = list(TALKER_STARTUP_LENGTHS) + list(reversed(TALKER_STARTUP_LENGTHS))
        for index, length in enumerate(lengths):
            # Allow both replicas extra time for their first end-to-end audio request.
            stall_timeout = _first_request_timeout() if index == 0 else _DEFAULT_FOLLOWUP_TIMEOUT_S
            for copy in range(2):
                prompt = {
                    "prompt_token_ids": [0] * length,
                    "model_intermediate_buffer": {
                        "ids": {"tts": rnd.choices(token_pool, k=length - 2)},
                        "hidden_states": {
                            "tts": pack_handoff_tensor(
                                torch.randn(length - 2, llm_dim, generator=generator).mul_(0.125)
                            )
                        },
                    },
                }
                request_id = f"{TALKER_STARTUP_PREFIX}{index}-{copy}"
                stream = engine.generate(
                    prompt=prompt,
                    sampling_params_list=params,
                    request_id=request_id,
                    output_modalities=["audio"],
                    entry_stage_id=1,
                )
                await _drain_prefill(stream, stall_timeout=stall_timeout)
    finally:
        marker.unlink()
    logger.info("[talker-prefill-startup] finished synthetic handoffs")
