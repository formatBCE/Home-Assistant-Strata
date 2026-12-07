"""Base entities."""

from __future__ import annotations

import base64
from collections.abc import AsyncGenerator, AsyncIterable
import json
from typing import Any

import probatio

from homeassistant.components import conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.update_coordinator import CoordinatorEntity
from homeassistant.util import slugify

from . import StrataConfigEntry, StrataCoordinator
from .api import StrataError
from .const import (
    CONF_MAX_TOKENS,
    CONF_MAX_TOOL_ITERATIONS,
    CONF_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MAX_TOOL_ITERATIONS,
    DEFAULT_TEMPERATURE,
    DOMAIN,
    NAME,
)
from .stream import EmptyStreamError, assistant_deltas


class StrataEntity(CoordinatorEntity[StrataCoordinator]):
    """An entity that belongs to the Strata device."""

    _attr_has_entity_name = True

    def __init__(self, entry: StrataConfigEntry, key: str) -> None:
        super().__init__(entry.runtime_data.coordinator)
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        status = self.coordinator.data.get("status", {}) if self.coordinator.data else {}
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer=NAME,
            model=status.get("model"),
            sw_version=status.get("engine"),
            configuration_url=entry.runtime_data.client.base_url,
        )


def _format_tool(tool: llm.Tool, custom_serializer: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {"name": tool.name}
    if tool.description:
        spec["description"] = tool.description
    spec["parameters"] = probatio.to_openapi(
        tool.parameters, custom_serializer=custom_serializer
    )
    return {"type": "function", "function": spec}


def _format_structure(
    name: str | None, structure: Any, llm_api: llm.APIInstance | None
) -> dict[str, Any]:
    """The answer has to be one JSON object that fits `structure`; Strata checks it."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": slugify(name or "")[:64] or "response",
            "schema": probatio.to_openapi(
                structure,
                custom_serializer=(
                    llm_api.custom_serializer if llm_api else llm.selector_serializer
                ),
                openapi_version="3.1.0",
            ),
        },
    }


async def _attachment_part(hass: HomeAssistant, attachment: Any) -> dict[str, Any]:
    mime_type = attachment.mime_type or ""
    if not mime_type.startswith("image/"):
        raise HomeAssistantError(
            f"Strata takes only images as attachments, not {mime_type or 'this file'}"
        )
    try:
        data = await hass.async_add_executor_job(attachment.path.read_bytes)
    except OSError as err:
        raise HomeAssistantError(f"Cannot read the attachment: {err}") from err
    url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
    return {"type": "image_url", "image_url": {"url": url}}


async def _messages(
    hass: HomeAssistant, chat_log: conversation.ChatLog
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in chat_log.content:
        if item.role == "system":
            out.append({"role": "system", "content": item.content})
        elif item.role == "user":
            content: Any = item.content
            if attachments := getattr(item, "attachments", None):
                content = [
                    {"type": "text", "text": item.content},
                    *[await _attachment_part(hass, a) for a in attachments],
                ]
            out.append({"role": "user", "content": content})
        elif item.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": item.content or ""}
            if item.tool_calls:
                msg["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.tool_name,
                            "arguments": json.dumps(call.tool_args),
                        },
                    }
                    for call in item.tool_calls
                ]
            out.append(msg)
        elif item.role == "tool_result":
            # Newer Home Assistant keeps the data in `result`; `tool_result` is the old name.
            result = getattr(item, "result", None)
            data = result.data if result is not None else item.tool_result
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": item.tool_call_id,
                    "content": json.dumps(data),
                }
            )
    return out


async def _transform_stream(
    chunks: AsyncIterable[dict[str, Any]],
) -> AsyncGenerator[conversation.AssistantContentDeltaDict]:
    """Turn Strata's chunks into the deltas the chat log takes."""
    async for delta in assistant_deltas(chunks):
        if "tool_calls" not in delta:
            yield delta  # type: ignore[misc]
            continue
        yield {
            "tool_calls": [
                llm.ToolInput(
                    tool_name=call["name"],
                    tool_args=call["args"],
                    # Without an id from the model, ToolInput makes a unique one.
                    **({"id": call["id"]} if call["id"] else {}),
                )
                for call in delta["tool_calls"]
            ]
        }


class StrataLLMEntity(StrataEntity):
    """An entity that has the model answer a chat log (conversation, AI task)."""

    def __init__(self, entry: StrataConfigEntry, key: str) -> None:
        super().__init__(entry, key)
        self.entry = entry

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        structure_name: str | None = None,
        structure: Any = None,
    ) -> None:
        """Have the model answer the chat log, running its tool calls until it is done."""
        options = self.entry.options
        client = self.entry.runtime_data.client
        payload: dict[str, Any] = {
            "model": self.coordinator.data["status"].get("model") or "strata",
            "max_tokens": int(options.get(CONF_MAX_TOKENS, DEFAULT_MAX_TOKENS)),
            "temperature": float(options.get(CONF_TEMPERATURE, DEFAULT_TEMPERATURE)),
        }
        if chat_log.llm_api:
            payload["tools"] = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
        if structure is not None:
            payload["response_format"] = _format_structure(
                structure_name, structure, chat_log.llm_api
            )

        max_iterations = int(
            options.get(CONF_MAX_TOOL_ITERATIONS, DEFAULT_MAX_TOOL_ITERATIONS)
        )
        for _ in range(max_iterations):
            messages = await _messages(self.hass, chat_log)
            stream = client.chat_stream({**payload, "messages": messages})
            try:
                # Adds the answer to the chat log while it arrives, runs the tool calls
                # (if any) and appends their results.
                async for _content in chat_log.async_add_delta_content_stream(
                    self.entity_id, _transform_stream(stream)
                ):
                    pass
            except StrataError as err:
                raise HomeAssistantError(f"Error talking to Strata: {err}") from err
            except EmptyStreamError as err:
                raise HomeAssistantError("Unexpected response from Strata") from err
            finally:
                # Closes the connection if the answer was not read to its end, so
                # Strata stops writing it.
                await stream.aclose()

            if not chat_log.unresponded_tool_results:
                break
