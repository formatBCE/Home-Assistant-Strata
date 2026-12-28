"""The stream parsing on its own: no server and no Home Assistant objects."""

import json

import pytest

from custom_components.strata.stream import (
    SSEDecoder,
    StreamError,
    ThinkSplitter,
    ToolCallAssembler,
    assistant_deltas,
)


def _chunk(delta: dict, finish: str | None = None) -> dict:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


async def _run(*chunks: dict) -> list[dict]:
    async def source():
        for chunk in chunks:
            yield chunk

    return [delta async for delta in assistant_deltas(source())]


def _text(deltas: list[dict], key: str = "content") -> str:
    return "".join(d[key] for d in deltas if key in d)


def test_sse_events_cut_anywhere() -> None:
    wire = ': keep-alive\n\ndata: {"a": "é"}\r\n\r\ndata: one\ndata: two\n\ndata: [DONE]\n\n'.encode()
    expected = ['{"a": "é"}', "one\ntwo", "[DONE]"]
    assert SSEDecoder().feed(wire) == expected
    for size in (1, 2, 3, 7):
        decoder = SSEDecoder()
        events = [e for i in range(0, len(wire), size) for e in decoder.feed(wire[i : i + size])]
        assert events == expected


@pytest.mark.parametrize(
    ("text", "content", "thinking"),
    [
        ("<think>hm</think>Hello!", "Hello!", "hm"),
        ("  Hello there.  \n", "Hello there.", ""),
        ("Hi <think>x</think> there", "Hi  there", "x"),
        ("a < b and c <thin", "a < b and c <thin", ""),
        ("Answer<think>never closed", "Answer", "never closed"),
        ("<think>a</think>\n\n<think>b</think>\nDone", "Done", "ab"),
    ],
)
def test_think_splitter_any_cut(text: str, content: str, thinking: str) -> None:
    for size in range(1, len(text) + 1):
        splitter = ThinkSplitter()
        pieces = [p for i in range(0, len(text), size) for p in splitter.feed(text[i : i + size])]
        pieces += splitter.flush()
        assert "".join(t for k, t in pieces if k == "content") == content, size
        assert "".join(t for k, t in pieces if k == "thinking_content") == thinking, size


def test_tool_calls_in_fragments() -> None:
    calls = ToolCallAssembler()
    calls.add([{"index": 0, "id": "c1", "type": "function", "function": {"name": "HassTurnOn", "arguments": ""}}])
    calls.add([{"index": 0, "function": {"arguments": '{"name": "kit'}}])
    calls.add([{"index": 0, "function": {"arguments": 'chen"}'}}])
    calls.add([{"index": 1, "id": "c2", "type": "function", "function": {"name": "GetLiveContext", "arguments": "{}"}}])
    assert calls.finish("tool_calls") == [
        {"id": "c1", "name": "HassTurnOn", "args": {"name": "kitchen"}},
        {"id": "c2", "name": "GetLiveContext", "args": {}},
    ]


def test_tool_call_cut_off_is_left_out() -> None:
    calls = ToolCallAssembler()
    calls.add([{"index": 0, "id": "c1", "function": {"name": "HassTurnOn", "arguments": '{"name": "kit'}}])
    assert calls.finish("length") == []


async def test_deltas_text_reasoning_and_tools() -> None:
    deltas = await _run(
        {"choices": [], "usage": {}},
        _chunk({"role": "assistant", "content": ""}),
        _chunk({"reasoning_content": "The user wants light."}),
        _chunk({"content": "On it"}),
        _chunk({"content": ". "}),
        _chunk({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "HassTurnOn", "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": json.dumps({"name": "kitchen"})}}]}),
        _chunk({}, "tool_calls"),
    )
    assert deltas[0] == {"role": "assistant"}
    assert [d for d in deltas if "role" in d] == [{"role": "assistant"}]
    assert _text(deltas) == "On it."
    assert _text(deltas, "thinking_content") == "The user wants light."
    assert deltas[-1] == {"tool_calls": [{"id": "c1", "name": "HassTurnOn", "args": {"name": "kitchen"}}]}


@pytest.mark.parametrize("arguments", ['{"name": "kit', '["kitchen"]'])
def test_invalid_tool_arguments_raise(arguments: str) -> None:
    calls = ToolCallAssembler()
    calls.add([{"index": 0, "id": "c1", "function": {"name": "GetLiveContext", "arguments": ""}}])
    calls.add([{"index": 1, "id": "c2", "function": {"name": "HassTurnOn", "arguments": arguments}}])
    with pytest.raises(StreamError):
        calls.finish("tool_calls")


@pytest.mark.parametrize(
    "delta",
    [
        None,
        {"content": "The door is"},
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "HassTurnOn", "arguments": "{}"}}]},
    ],
)
async def test_deltas_stream_without_finish_reason_raises(delta: dict | None) -> None:
    with pytest.raises(StreamError):
        await _run({"choices": [], "usage": {}} if delta is None else _chunk(delta))
