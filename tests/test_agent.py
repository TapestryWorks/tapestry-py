import asyncio
import gc
import json
import pickle
import threading
import weakref
from contextlib import aclosing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tapestry import Agent, MemoryCompression, TapestryError, Tool

INPUT_SCHEMA = {
    "type": "object",
    "properties": {"input": {"type": "string"}},
    "required": ["input"],
}


def test_stream_run_and_history_share_a_thread():
    async def exercise():
        with Agent("mock-model", include_time_context=False) as agent:
            first = await agent.run("你好，Tapestry", name="Max")
            assert first.content == "Echo: Max: 你好，Tapestry"
            assert first.finish_reason == "completed"
            assert all(event["thread_id"] == agent.thread_id for event in first.events)

            events = [event async for event in agent.stream("second turn")]
            deltas = "".join(
                event["msg"]["delta"]
                for event in events
                if event["msg"]["type"] == "assistant_message_delta"
            )
            assert deltas == "Echo: second turn"
            assert events[-1]["msg"]["type"] == "turn_complete"
            assert events[-1]["turn_id"] != first.turn_id
            assert await agent.history(after=first.events[-1]["log_position"]) == events
            assert (await agent.history())[0]["msg"]["type"] == "session_configured"

        with pytest.raises(TapestryError, match="closed"):
            await agent.run("third turn")

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))


def test_python_tool_results_and_exceptions_reach_core():
    def uppercase(arguments):
        return {"text": arguments["input"].upper()}

    def broken(_arguments):
        raise ValueError("tool failed")

    async def exercise():
        with Agent(
            "mock-model",
            tools=[
                Tool("uppercase", "Uppercase the input", INPUT_SCHEMA, uppercase),
                Tool("broken", "Report a failure", INPUT_SCHEMA, broken),
            ],
        ) as agent:
            for name, status, output in [
                ("uppercase", "completed", '{"text": "TOOL:UPPERCASE"}'),
                ("broken", "failed", "ValueError: tool failed"),
            ]:
                result = await agent.run(f"tool:{name}")
                [tool_result] = [
                    event["msg"]["result"]
                    for event in result.events
                    if event["msg"]["type"] == "tool_call_end"
                ]
                assert tool_result["tool_name"] == name
                assert tool_result["status"] == status
                assert tool_result["output"] == output
                assert output in result.content

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))


def test_bound_tool_callback_does_not_keep_agent_alive():
    class Owner:
        def __init__(self):
            self.agent = Agent(
                "mock-model",
                tools=[Tool("echo", "Echo the input", INPUT_SCHEMA, self.echo)],
            )

        def echo(self, arguments):
            return arguments["input"]

    async def exercise():
        owner = Owner()
        result = await owner.agent.run("tool:echo")
        [tool_result] = [
            event["msg"]["result"]
            for event in result.events
            if event["msg"]["type"] == "tool_call_end"
        ]
        assert tool_result["status"] == "completed"
        assert tool_result["output"] == "tool:echo"
        return weakref.ref(owner), weakref.ref(owner.agent)

    owner_ref, agent_ref = asyncio.run(asyncio.wait_for(exercise(), timeout=10))
    gc.collect()
    assert owner_ref() is None
    assert agent_ref() is None


def test_tapestry_error_can_be_pickled():
    async def exercise():
        with Agent("mock-model") as agent:
            with pytest.raises(TapestryError, match="name must not be empty") as error:
                await agent.run("bad name", name="")
            return error.value

    original = asyncio.run(asyncio.wait_for(exercise(), timeout=10))
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is TapestryError
    assert restored.args == original.args


def test_turn_validation_does_not_close_session():
    with pytest.raises(ValueError, match="target_bytes"):
        Agent("mock-model", memory_compression=MemoryCompression("truncate", 4, 5))

    async def exercise():
        with Agent("mock-model") as agent:
            with pytest.raises(TapestryError, match="name must not be empty"):
                await agent.run("bad name", name="")
            assert (await agent.run("retry")).content == "Echo: retry"

    asyncio.run(asyncio.wait_for(exercise(), timeout=10))


def test_active_turn_and_session_shutdown():
    entered, release = threading.Event(), threading.Event()

    def slow(_arguments):
        entered.set()
        release.wait(timeout=10)
        return "finished"

    async def exercise():
        with Agent("mock-model", tools=[Tool("slow", "Wait", INPUT_SCHEMA, slow)]) as agent:
            async with aclosing(agent.stream("tool:slow")) as events:
                assert (await anext(events))["msg"]["type"] == "turn_started"
                assert await asyncio.to_thread(entered.wait, 5)
                with pytest.raises(TapestryError, match="already running"):
                    await agent.run("concurrent turn")
                agent.close()
                with pytest.raises(TapestryError, match="closed"):
                    async for _ in events:
                        pass

    try:
        asyncio.run(asyncio.wait_for(exercise(), timeout=10))
    finally:
        release.set()


def test_configured_provider_receives_prompt_and_conversation():
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            body = (
                'data: {"choices":[{"index":0,"delta":{"content":"local provider"},'
                '"finish_reason":null}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    async def exercise(endpoint):
        with Agent(
            "openai::test-model",
            endpoint=endpoint,
            api_key="local-key",
            system_prompt="Respond briefly.",
            include_time_context=False,
        ) as agent:
            assert (await agent.run("first")).content == "local provider"
            assert (await agent.run("second")).content == "local provider"

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1"
            asyncio.run(asyncio.wait_for(exercise(endpoint), timeout=10))
        finally:
            server.shutdown()
            thread.join()

    assert len(requests) == 2
    path, authorization, payload = requests[-1]
    assert path == "/v1/chat/completions"
    assert authorization == "Bearer local-key"
    assert payload["model"] == "test-model"
    assert [(message["role"], message["content"]) for message in payload["messages"]] == [
        ("system", "Respond briefly."),
        ("user", "first"),
        ("assistant", "local provider"),
        ("user", "second"),
    ]
