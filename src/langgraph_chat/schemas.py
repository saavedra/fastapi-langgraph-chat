from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

ThreadId = Annotated[str, Field(min_length=1, max_length=200)]
MessageContent = Annotated[str, Field(min_length=1, max_length=10_000)]
CheckpointId = Annotated[str, Field(min_length=1)]


class ChatRequest(BaseModel):
    message: MessageContent
    thread_id: ThreadId
    parent_checkpoint_id: str | None = None


class EditRequest(BaseModel):
    thread_id: ThreadId
    checkpoint_id: CheckpointId
    content: MessageContent


class RegenerateRequest(BaseModel):
    thread_id: ThreadId
    checkpoint_id: CheckpointId


class MessageVariant(BaseModel):
    message_id: str
    content: str
    checkpoint_id: str
    leaf_checkpoint_id: str


class HistoryMessage(BaseModel):
    message_id: str
    role: Literal["user", "assistant"]
    content: str
    checkpoint_id: str
    active_variant: int
    variants: list[MessageVariant]


class ConversationHistory(BaseModel):
    thread_id: str
    checkpoint_id: str | None
    messages: list[HistoryMessage]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ThreadList(BaseModel):
    threads: list[str]


class StreamTokenEvent(BaseModel):
    version: Literal[1] = 1
    type: Literal["token"] = "token"
    content: str


class StreamDoneEvent(BaseModel):
    version: Literal[1] = 1
    type: Literal["done"] = "done"
    checkpoint_id: str


class StreamErrorEvent(BaseModel):
    version: Literal[1] = 1
    type: Literal["error"] = "error"
    code: str
    message: str


StreamEvent = StreamTokenEvent | StreamDoneEvent | StreamErrorEvent
