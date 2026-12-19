import asyncio

import pytest

from app.providers.base import GenerationParams
from app.providers.simulation import SimulationProvider


async def collect(provider, prompt: str, cancel_after: int | None = None, max_tokens: int = 400):
    cancel = asyncio.Event()
    parts: list[str] = []
    usage = None
    finish = None
    count = 0
    async for chunk in provider.stream(
        model="sim-small",
        messages=[{"role": "user", "content": prompt}],
        params=GenerationParams(temperature=0.7, max_tokens=max_tokens),
        cancel_event=cancel,
    ):
        if chunk.type == "delta":
            count += 1
            parts.append(chunk.text)
            if cancel_after is not None and count >= cancel_after:
                cancel.set()
        elif chunk.type == "usage":
            usage = chunk.usage
        elif chunk.type == "done":
            finish = chunk.finish_reason
    return "".join(parts), usage, finish


@pytest.mark.asyncio
async def test_simulation_is_deterministic():
    provider = SimulationProvider(token_delay_seconds=0.0)
    first, _, _ = await collect(provider, "What is caching?")
    second, _, _ = await collect(provider, "What is caching?")
    third, _, _ = await collect(provider, "Something else entirely")
    assert first == second
    assert first != third


@pytest.mark.asyncio
async def test_simulation_output_is_labelled():
    provider = SimulationProvider(token_delay_seconds=0.0)
    text, usage, finish = await collect(provider, "hello")
    assert text.startswith("[Simulation Mode]")
    assert provider.simulated is True
    assert usage is not None and usage.estimated is True
    assert finish == "stop"


@pytest.mark.asyncio
async def test_simulation_respects_cancellation():
    provider = SimulationProvider(token_delay_seconds=0.001)
    text, _, finish = await collect(provider, "a long question", cancel_after=5)
    assert finish == "cancelled"
    assert len(text.split(" ")) <= 12


@pytest.mark.asyncio
async def test_simulation_respects_max_tokens():
    provider = SimulationProvider(token_delay_seconds=0.0)
    text, usage, _ = await collect(provider, "hello", max_tokens=5)
    assert len(text.split(" ")) <= 6
