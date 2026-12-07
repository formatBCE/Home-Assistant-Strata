"""AI Task entity: have the Strata model generate data for automations and scripts."""

from __future__ import annotations

import json

from homeassistant.components import ai_task, conversation
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import StrataConfigEntry
from .entity import StrataLLMEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: StrataConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([StrataAITaskEntity(entry)])


class StrataAITaskEntity(ai_task.AITaskEntity, StrataLLMEntity):
    """Generate text or structured data with the local Strata model."""

    _attr_name = None

    def __init__(self, entry: StrataConfigEntry) -> None:
        super().__init__(entry, "ai_task")

    @property
    def supported_features(self) -> ai_task.AITaskEntityFeature:
        features = ai_task.AITaskEntityFeature.GENERATE_DATA
        # Pictures can be attached only while the loaded model can read them.
        status = (self.coordinator.data or {}).get("status") or {}
        if (status.get("vision") or {}).get("enabled"):
            features |= ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        return features

    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        await self._async_handle_chat_log(chat_log, task.name, task.structure)

        last = chat_log.content[-1]
        if not isinstance(last, conversation.AssistantContent):
            raise HomeAssistantError("Strata did not finish the task with an answer")
        text = last.content or ""

        if not task.structure:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id, data=text
            )
        try:
            data = json.loads(text)
        except ValueError as err:
            raise HomeAssistantError(
                "Strata's answer is not the JSON the task asked for"
            ) from err
        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id, data=data
        )
