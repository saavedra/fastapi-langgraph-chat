from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from langgraph_chat.config import Settings


class StreamingModel(Protocol):
    def astream(self, messages: list[AnyMessage]) -> AsyncIterator[Any]: ...


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


PrepareModelMessages = Callable[[list[AnyMessage]], list[AnyMessage]]
ModelFactory = Callable[[Settings], StreamingModel]


def create_model(settings: Settings) -> ChatOpenAI:
    """Create the default client for an OpenAI-compatible chat server."""
    return ChatOpenAI(
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=settings.openai_base_url,
        model=settings.openai_model,
    )


def system_prompt_preparer(system_prompt: str) -> PrepareModelMessages:
    def prepare(messages: list[AnyMessage]) -> list[AnyMessage]:
        return [SystemMessage(content=system_prompt), *messages]

    return prepare


def build_graph(
    model: StreamingModel,
    prepare_model_messages: PrepareModelMessages,
) -> StateGraph:
    """Build an uncompiled graph so callers can choose their checkpointer."""

    async def generate_completion(state: AgentState) -> AgentState:
        writer = get_stream_writer()
        completion: list[str] = []
        messages = prepare_model_messages(state["messages"])

        async for chunk in model.astream(messages):
            token = str(chunk.text)
            if token:
                completion.append(token)
                writer(token)

        return {"messages": [AIMessage(content="".join(completion))]}

    graph = StateGraph(AgentState)
    graph.add_node("generate_completion", generate_completion)
    graph.add_edge(START, "generate_completion")
    graph.add_edge("generate_completion", END)
    return graph
