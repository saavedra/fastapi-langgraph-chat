from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from pydantic import TypeAdapter

from langgraph_chat.conversations import checkpoint_id, graph_config
from langgraph_chat.schemas import (
    StreamDoneEvent,
    StreamErrorEvent,
    StreamEvent,
    StreamTokenEvent,
)

logger = logging.getLogger(__name__)
event_adapter = TypeAdapter(StreamEvent)


def ndjson_event(event: StreamEvent) -> str:
    return event_adapter.dump_json(event).decode("utf-8") + "\n"


async def stream_graph_run(
    agent: Any,
    thread_id: str,
    inputs: dict[str, Any] | None,
    config: dict[str, Any],
    timeout_seconds: float,
) -> AsyncIterator[str]:
    try:
        async with asyncio.timeout(timeout_seconds):
            async for token in agent.astream(
                inputs,
                config=config,
                stream_mode="custom",
            ):
                yield ndjson_event(StreamTokenEvent(content=str(token)))

            final_state = await agent.aget_state(graph_config(thread_id))
            result_checkpoint = checkpoint_id(final_state.config)
            if result_checkpoint is None:
                raise RuntimeError("The completed graph state has no checkpoint ID.")
            yield ndjson_event(StreamDoneEvent(checkpoint_id=result_checkpoint))
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        logger.warning("Chat generation timed out for thread %s", thread_id)
        yield ndjson_event(
            StreamErrorEvent(
                code="generation_timeout",
                message="The agent took too long to respond.",
            )
        )
    except Exception:
        logger.exception("Chat generation failed for thread %s", thread_id)
        yield ndjson_event(
            StreamErrorEvent(
                code="generation_failed",
                message="The agent could not complete the response.",
            )
        )
