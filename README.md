# tapestry-py

Build Python agents using the [Tapestry Rust core](https://github.com/TapestryWorks/tapestry).
The distribution is named `tapestry-py` and you import it as `tapestry`.
It supports CPython 3.10 and later.

## Install

Install a wheel matching your platform with pip or uv. The wheel includes
the native extension and needs no Rust toolchain at runtime.
The Linux x86-64 wheel produced by CI targets `manylinux_2_28` (glibc 2.28 or newer).

```sh
pip install path/to/tapestry_py-0.1.0-cp310-abi3-PLATFORM.whl
# Or, inside a uv project:
uv add path/to/tapestry_py-0.1.0-cp310-abi3-PLATFORM.whl
```

To build from a Git checkout, install [uv](https://docs.astral.sh/uv/) and
a current stable Rust toolchain with a platform C compiler and linker.

```sh
uv sync --locked
uv run --locked pytest
uv build
```

`uv build` writes the wheel and source distribution to `dist/`.
`uv.lock` tracks Python development dependencies, and `Cargo.lock` tracks Rust
dependencies including the pinned Tapestry core revision.

## Run an agent

```python
import asyncio

from tapestry import Agent


async def main():
    with Agent("mock-model") as agent:
        result = await agent.run("Hello, Tapestry")
        print(result.content)  # Echo: Hello, Tapestry

        async for event in agent.stream("A follow-up question"):
            if event["msg"]["type"] == "assistant_message_delta":
                print(event["msg"]["delta"], end="", flush=True)
        print()

        events = await agent.history()
        print(f"Recorded {len(events)} events in {agent.thread_id}")


asyncio.run(main())
```

For a provider-backed agent, set the provider's API key in the environment
and use a model such as `openai::gpt-4o-mini`. The provider reads
`OPENAI_API_KEY` for that example. You can also pass `api_key_env`, `api_key`,
or a provider-compatible `endpoint` to `Agent`.

Each `Agent` has a separate Rust thread and in-memory event log. Use the
same instance for follow-up turns and a separate instance for concurrent
conversations. For long conversations, pass
`MemoryCompression("truncate", trigger_bytes=100_000, target_bytes=50_000)`
as `memory_compression`. Use mode `"llm"` for model-generated summaries.

`run()` collects a turn's events and raises `TapestryError` on failure.
`stream()` yields protocol event dictionaries, including `error` or
`turn_aborted` when the core emits them. Call `history(after=position)`
to read recorded events after a given log position.

Use `contextlib.aclosing(agent.stream(...))` if you may exit a stream early.
Closing the iterator releases its consumer while an already submitted turn
continues in the background. Closing the agent stops its Rust worker. A
synchronous Python callback that has already started can continue until it returns.

## Register a Python tool

Tools take a dictionary of JSON arguments and return a string or a
JSON-serializable value. The core records a raised callback exception as
a failed tool result and can pass that result to the model.

```python
from tapestry import Agent, Tool

agent = Agent(
    "mock-model",
    tools=[
        Tool(
            name="uppercase",
            description="Convert the input to uppercase.",
            parameters={
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
            },
            callback=lambda arguments: arguments["input"].upper(),
        ),
    ],
)
# In an async function, await agent.run("tool:uppercase") to test the tool.
# Use the agent as a context manager or call agent.close() when done.
```
