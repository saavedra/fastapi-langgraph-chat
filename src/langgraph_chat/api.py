from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, Response, status
from langchain_core.messages import AIMessage, HumanMessage
from starlette.responses import StreamingResponse

from langgraph_chat.conversations import (
    checkpoint_before_message,
    checkpoint_id,
    conversation_history,
    graph_config,
    is_message_checkpoint,
    latest_completed_checkpoint_id,
    list_thread_ids,
)
from langgraph_chat.runtime import Runtime
from langgraph_chat.schemas import (
    ChatRequest,
    ConversationHistory,
    EditRequest,
    HealthResponse,
    RegenerateRequest,
    StreamDoneEvent,
    StreamErrorEvent,
    ThreadList,
)
from langgraph_chat.streaming import ndjson_event, stream_graph_run

router = APIRouter()
logger = logging.getLogger(__name__)


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def streaming_response(events: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        events,
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@router.get("/threads", response_model=ThreadList)
async def threads(request: Request) -> ThreadList:
    runtime = get_runtime(request)
    return ThreadList(threads=await list_thread_ids(runtime.saver))


@router.post("/chat", response_class=StreamingResponse)
async def chat(chat_request: ChatRequest, request: Request) -> StreamingResponse:
    """Stream a new turn as versioned newline-delimited JSON events."""
    runtime = get_runtime(request)

    async def stream_completion() -> AsyncIterator[str]:
        async with runtime.thread_locks.hold(chat_request.thread_id):
            config = graph_config(
                chat_request.thread_id,
                chat_request.parent_checkpoint_id,
            )
            async for event in stream_graph_run(
                runtime.agent,
                chat_request.thread_id,
                {"messages": [HumanMessage(content=chat_request.message)]},
                config,
                runtime.settings.request_timeout_seconds,
            ):
                yield event

    return streaming_response(stream_completion())


@router.post("/messages/edit", response_class=StreamingResponse)
async def edit_message(edit: EditRequest, request: Request) -> StreamingResponse:
    """Create an immutable branch containing an edited user or AI message."""
    runtime = get_runtime(request)
    async with runtime.thread_locks.hold(edit.thread_id):
        target = await runtime.agent.aget_state(
            graph_config(edit.thread_id, edit.checkpoint_id)
        )
        messages = target.values.get("messages", [])
        if not messages or not is_message_checkpoint(target):
            raise HTTPException(status_code=404, detail="Message checkpoint not found.")

        target_message = messages[-1]
        parent_config = await checkpoint_before_message(runtime.agent, target)
        if not parent_config:
            raise HTTPException(
                status_code=409,
                detail="This message cannot be branched.",
            )

    async def stream_edit() -> AsyncIterator[str]:
        async with runtime.thread_locks.hold(edit.thread_id):
            if isinstance(target_message, HumanMessage):
                edited_message = HumanMessage(
                    id=target_message.id,
                    content=edit.content,
                )
                async for event in stream_graph_run(
                    runtime.agent,
                    edit.thread_id,
                    {"messages": [edited_message]},
                    parent_config,
                    runtime.settings.request_timeout_seconds,
                ):
                    yield event
                return

            try:
                edited_message = AIMessage(id=target_message.id, content=edit.content)
                fork_config = await runtime.agent.aupdate_state(
                    parent_config,
                    {"messages": [edited_message]},
                    as_node="generate_completion",
                )
                result_checkpoint = checkpoint_id(fork_config)
                if result_checkpoint is None:
                    raise RuntimeError("Edited state has no checkpoint ID.")
                yield ndjson_event(StreamDoneEvent(checkpoint_id=result_checkpoint))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "Assistant edit failed for thread %s",
                    edit.thread_id,
                )
                yield ndjson_event(
                    StreamErrorEvent(
                        code="edit_failed",
                        message="The edited response could not be saved.",
                    )
                )

    return streaming_response(stream_edit())


@router.post("/messages/regenerate", response_class=StreamingResponse)
async def regenerate_message(
    regenerate: RegenerateRequest,
    request: Request,
) -> StreamingResponse:
    """Generate an alternative for an existing assistant message."""
    runtime = get_runtime(request)
    async with runtime.thread_locks.hold(regenerate.thread_id):
        target = await runtime.agent.aget_state(
            graph_config(regenerate.thread_id, regenerate.checkpoint_id)
        )
        messages = target.values.get("messages", [])
        if (
            not messages
            or not isinstance(messages[-1], AIMessage)
            or not is_message_checkpoint(target)
        ):
            raise HTTPException(
                status_code=404,
                detail="Assistant checkpoint not found.",
            )

        parent_config = await checkpoint_before_message(runtime.agent, target)
        if not parent_config:
            raise HTTPException(
                status_code=409,
                detail="This message cannot be regenerated.",
            )

    async def stream_regeneration() -> AsyncIterator[str]:
        async with runtime.thread_locks.hold(regenerate.thread_id):
            async for event in stream_graph_run(
                runtime.agent,
                regenerate.thread_id,
                None,
                parent_config,
                runtime.settings.request_timeout_seconds,
            ):
                yield event

    return streaming_response(stream_regeneration())


@router.get("/history/{thread_id}", response_model=ConversationHistory)
async def history(
    thread_id: str,
    request: Request,
    checkpoint: str | None = None,
) -> ConversationHistory:
    runtime = get_runtime(request)
    async with runtime.thread_locks.hold(thread_id):
        selected_checkpoint = checkpoint
        if selected_checkpoint is None:
            selected_checkpoint = await latest_completed_checkpoint_id(
                runtime.saver,
                thread_id,
            )
            if selected_checkpoint is None:
                return ConversationHistory(
                    thread_id=thread_id,
                    checkpoint_id=None,
                    messages=[],
                )
        result = await conversation_history(
            runtime.agent,
            thread_id,
            selected_checkpoint,
        )
    if result is None:
        raise HTTPException(status_code=404, detail="Conversation branch not found.")
    return result


@router.delete("/threads/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(thread_id: str, request: Request) -> Response:
    runtime = get_runtime(request)
    async with runtime.thread_locks.hold(thread_id):
        await runtime.saver.adelete_thread(thread_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
