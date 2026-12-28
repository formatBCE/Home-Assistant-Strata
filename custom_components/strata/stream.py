"""Turn Strata's streamed chat completion into assistant deltas.

Nothing in here imports Home Assistant or aiohttp, so it can be tested on its own.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable
import json
from typing import Any

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class StreamError(Exception):
    """The streamed answer is cut off or malformed."""


class SSEDecoder:
    """Split a server-sent event stream into the data of its events."""

    def __init__(self) -> None:
        self._buffer = b""
        self._data: list[str] = []

    def feed(self, data: bytes) -> list[str]:
        """Add bytes as they arrive; returns the events they completed."""
        self._buffer += data
        # "\n" never occurs inside a multi-byte UTF-8 character, so the lines can be cut
        # before they are decoded.
        *lines, self._buffer = self._buffer.split(b"\n")
        events: list[str] = []
        for raw in lines:
            line = raw.rstrip(b"\r").decode("utf-8", errors="replace")
            if not line:
                if self._data:
                    events.append("\n".join(self._data))
                    self._data = []
            elif line.startswith("data:"):
                value = line[5:]
                self._data.append(value[1:] if value.startswith(" ") else value)
            # Comments (": keep-alive") and other fields carry nothing we use.
        return events


class ThinkSplitter:
    """Separate <think>...</think> from the answer while the text arrives in pieces.

    A tag can be cut anywhere between two pieces, so the end of a piece that could be
    the start of a tag is held back until the next piece settles it. The answer is
    trimmed like str.strip(): whitespace before its first character is dropped, and
    whitespace at its end is held until more text follows.
    """

    def __init__(self) -> None:
        self._thinking = False
        self._pending = ""
        self._started = False
        self._held_space = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Returns ("content" | "thinking_content", text) pieces that are settled."""
        out: list[tuple[str, str]] = []
        self._pending += text
        while self._pending:
            tag = _THINK_CLOSE if self._thinking else _THINK_OPEN
            at = self._pending.find(tag)
            if at != -1:
                self._emit(out, self._pending[:at])
                self._pending = self._pending[at + len(tag) :]
                self._thinking = not self._thinking
                continue
            keep = _partial_tag_length(self._pending, tag)
            self._emit(out, self._pending[: len(self._pending) - keep])
            self._pending = self._pending[len(self._pending) - keep :]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        """The stream ended: what was held back is text after all."""
        out: list[tuple[str, str]] = []
        self._emit(out, self._pending)
        self._pending = ""
        return out

    def _emit(self, out: list[tuple[str, str]], text: str) -> None:
        if not text:
            return
        if self._thinking:
            out.append(("thinking_content", text))
            return
        if not self._started:
            text = text.lstrip()
            if not text:
                return
            self._started = True
        body = text.rstrip()
        if body:
            out.append(("content", self._held_space + body))
            self._held_space = text[len(body) :]
        else:
            self._held_space += text


def _partial_tag_length(text: str, tag: str) -> int:
    """How many characters at the end of `text` could be the start of `tag`."""
    for size in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


class ToolCallAssembler:
    """Put together tool calls that arrive in fragments, keyed by their index."""

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, str]] = {}

    def add(self, fragments: Any) -> None:
        if not isinstance(fragments, list):
            return
        for fragment in fragments:
            if not isinstance(fragment, dict):
                continue
            index = fragment.get("index")
            if not isinstance(index, int):
                index = len(self._calls)
            call = self._calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if isinstance(fragment.get("id"), str):
                call["id"] = fragment["id"] or call["id"]
            function = fragment.get("function")
            if not isinstance(function, dict):
                continue
            if isinstance(function.get("name"), str):
                call["name"] += function["name"]
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                call["arguments"] += arguments
            elif isinstance(arguments, dict):
                call["arguments"] = json.dumps(arguments)

    def finish(self, finish_reason: str | None) -> list[dict[str, Any]]:
        """The calls that are whole, as {"id", "name", "args"}, in the model's order.

        Unless the turn ended with "tool_calls", the output may have stopped inside a
        call (for example at the token limit). Such a call has arguments that are not
        JSON, and it is left out instead of being run with half of them. In a turn that
        did end with "tool_calls", such arguments raise StreamError and no call is run.
        """
        complete = finish_reason == "tool_calls"
        calls: list[dict[str, Any]] = []
        for index in sorted(self._calls):
            call = self._calls[index]
            if not call["name"]:
                continue
            try:
                args = json.loads(call["arguments"] or ("{}" if complete else ""))
            except ValueError:
                args = None
            if not isinstance(args, dict):
                if complete:
                    raise StreamError(f"invalid arguments for tool {call['name']}")
                continue
            calls.append({"id": call["id"] or None, "name": call["name"], "args": args})
        self._calls = {}
        return calls


async def assistant_deltas(
    chunks: AsyncIterable[dict[str, Any]],
) -> AsyncGenerator[dict[str, Any]]:
    """Turn chat completion chunks into the deltas of one assistant message.

    Yields {"role": "assistant"} once, then {"content": str} and
    {"thinking_content": str} as the text arrives, and at the end at most one
    {"tool_calls": [{"id", "name", "args"}, ...]}.
    """
    splitter = ThinkSplitter()
    calls = ToolCallAssembler()
    finish_reason: str | None = None
    opened = False

    async for chunk in chunks:
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            continue  # for example a chunk that only carries the usage
        if not opened:
            opened = True
            yield {"role": "assistant"}
        choice = choices[0]
        delta = choice.get("delta")
        if isinstance(delta, dict):
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                yield {"thinking_content": reasoning}
            content = delta.get("content")
            if isinstance(content, str) and content:
                for key, text in splitter.feed(content):
                    yield {key: text}
            calls.add(delta.get("tool_calls"))
        if isinstance(choice.get("finish_reason"), str):
            finish_reason = choice["finish_reason"]

    if finish_reason is None:
        # Strata ends every answer with a finish reason, so the connection was lost.
        raise StreamError("the answer was cut off")
    for key, text in splitter.flush():
        yield {key: text}
    if tool_calls := calls.finish(finish_reason):
        yield {"tool_calls": tool_calls}
