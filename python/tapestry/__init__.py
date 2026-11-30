"""Asynchronous Python SDK backed by the Tapestry Rust agent core."""

from __future__ import annotations

import inspect
import json
from collections.abc import AsyncGenerator, Callable, Iterable
from contextlib import aclosing
from dataclasses import asdict, dataclass
from types import TracebackType
from typing import Any, Literal, TypedDict
from weakref import ref

from ._native import NativeSession, TapestryError

__all__ = ["Agent", "Event", "MemoryCompression", "TapestryError", "Tool", "TurnResult"]


class _EventFields(TypedDict):
    id: str
    log_position: int
    thread_id: str
    timestamp_ms: int
    msg: dict[str, Any]


class Event(_EventFields, total=False):
    """A Tapestry protocol event. The payload tag is `event["msg"]["type"]`."""

    turn_id: str


@dataclass(frozen=True, slots=True)
class MemoryCompression:
    """Settings for the core's previous-turn history window, measured in bytes."""

    mode: Literal["truncate", "llm"]
    trigger_bytes: int
    target_bytes: int


@dataclass(frozen=True, slots=True)
class Tool:
    """A named Python callback taking a dict and returning text or JSON data."""

    name: str
    description: str
    parameters: dict[str, Any]
    callback: Callable[[dict[str, Any]], Any]

    def _native_spec(self) -> tuple[str, str, str, Callable[[str], str]]:
        if not self.name.strip():
            raise ValueError("tool name must not be empty")
        if self.parameters.get("type") != "object":
            raise ValueError(f"tool {self.name!r} requires an object JSON schema")
        callback = self.callback
        if not callable(callback) or inspect.iscoroutinefunction(callback):
            raise TypeError(f"tool {self.name!r} requires a synchronous callable")

        def invoke(arguments: str) -> str:
            decoded = json.loads(arguments)
            if not isinstance(decoded, dict):
                raise TypeError("tool arguments must be an object")
            value = callback(decoded)
            if inspect.isawaitable(value):
                if inspect.iscoroutine(value):
                    value.close()
                raise TypeError("tool callbacks must return text or JSON data")
            if isinstance(value, str):
                return value
            return json.dumps(value, ensure_ascii=False, allow_nan=False)

        return self.name, self.description, json.dumps(self.parameters, allow_nan=False), invoke


def _weak_tool_callback(callback: Callable[[str], str]) -> Callable[[str], str]:
    # The Rust worker must not keep an Agent alive through a tool callback.
    callback_ref = ref(callback)

    def invoke(arguments: str) -> str:
        active_callback = callback_ref()
        if active_callback is None:
            raise TapestryError("agent session is closed")
        return active_callback(arguments)

    return invoke


@dataclass(frozen=True, slots=True)
class TurnResult:
    """The final assistant response and ordered events for a completed turn."""

    content: str | None
    turn_id: str
    finish_reason: str
    events: tuple[Event, ...]


class Agent:
    """A stateful Tapestry agent session with an in-memory event log."""

    def __init__(
        self,
        model: str,
        *,
        system_prompt: str | None = None,
        agent_name: str | None = None,
        tools: Iterable[Tool] = (),
        max_tool_iterations: int = 8,
        include_time_context: bool = True,
        memory_compression: MemoryCompression | None = None,
        api_key: str | None = None,
        api_key_env: str | None = None,
        endpoint: str | None = None,
    ) -> None:
        model = model.strip()
        if not model:
            raise ValueError("model must not be empty")
        self._tool_callbacks = []
        native_tools = []
        for tool in tools:
            name, description, schema, callback = tool._native_spec()
            self._tool_callbacks.append(callback)
            native_tools.append((name, description, schema, _weak_tool_callback(callback)))

        self._session = NativeSession(
            model,
            json.dumps(
                {
                    "system_prompt": system_prompt,
                    "agent_name": agent_name,
                    "max_tool_iterations": max_tool_iterations,
                    "include_time_context": include_time_context,
                    "memory_compression": (
                        asdict(memory_compression) if memory_compression is not None else None
                    ),
                }
            ),
            native_tools,
            api_key=api_key,
            api_key_env=api_key_env,
            endpoint=endpoint,
        )
        self._thread_id: str = self._session.thread_id

    @property
    def thread_id(self) -> str:
        return self._thread_id

    async def stream(self, content: str, *, name: str | None = None) -> AsyncGenerator[Event, None]:
        """Yield core events for one turn, including any terminal error event."""
        turn = self._session.start_turn(content, name)
        try:
            while (event := await turn.next()) is not None:
                yield json.loads(event)
        finally:
            del turn

    async def run(self, content: str, *, name: str | None = None) -> TurnResult:
        """Run a turn to completion or raise `TapestryError`."""
        events: list[Event] = []
        async with aclosing(self.stream(content, name=name)) as stream:
            async for event in stream:
                events.append(event)
                message = event["msg"]
                match message["type"]:
                    case "turn_complete":
                        return TurnResult(
                            content=message.get("last_agent_message"),
                            turn_id=event["turn_id"],
                            finish_reason=message["finish_reason"],
                            events=tuple(events),
                        )
                    case "error" | "turn_aborted":
                        raise TapestryError(message.get("message") or message["type"])
        raise TapestryError("turn ended without a terminal event")

    async def history(self, *, after: int = 0) -> list[Event]:
        """Read the session's event log after an exclusive log position."""
        return json.loads(await self._session.history(after))

    def close(self) -> None:
        """Close the session and stop its Rust worker."""
        self._session.close()
        self._tool_callbacks.clear()

    def __enter__(self) -> Agent:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
