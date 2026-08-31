from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from langgraph_chat.schemas import (
    ConversationHistory,
    HistoryMessage,
    MessageVariant,
)


def graph_config(
    thread_id: str,
    checkpoint_id_value: str | None = None,
) -> dict[str, Any]:
    configurable = {"thread_id": thread_id}
    if checkpoint_id_value:
        configurable["checkpoint_id"] = checkpoint_id_value
    return {"configurable": configurable}


def checkpoint_id(config: dict[str, Any] | None) -> str | None:
    if not config:
        return None
    return config.get("configurable", {}).get("checkpoint_id")


def message_role(message: AnyMessage) -> Literal["user", "assistant"] | None:
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    return None


def is_message_checkpoint(state: Any) -> bool:
    messages = state.values.get("messages", [])
    if not messages:
        return False
    role = message_role(messages[-1])
    return (role == "user" and state.next == ("generate_completion",)) or (
        role == "assistant" and not state.next
    )


async def checkpoint_before_message(agent: Any, state: Any) -> dict[str, Any] | None:
    """Walk past replay checkpoints to the state before the last message appeared."""
    message_count = len(state.values.get("messages", []))
    parent_config = state.parent_config
    while parent_config:
        parent_state = await agent.aget_state(parent_config)
        if len(parent_state.values.get("messages", [])) < message_count:
            return parent_state.config
        parent_config = parent_state.parent_config
    return None


async def list_thread_ids(saver: Any) -> list[str]:
    """Derive threads with completed assistant responses, newest first."""
    thread_ids: list[str] = []
    seen: set[str] = set()
    async for saved_checkpoint in saver.alist(None):
        messages = saved_checkpoint.checkpoint.get("channel_values", {}).get(
            "messages", []
        )
        if not messages or not isinstance(messages[-1], AIMessage):
            continue
        thread_id = saved_checkpoint.config.get("configurable", {}).get("thread_id")
        if isinstance(thread_id, str) and thread_id and thread_id not in seen:
            seen.add(thread_id)
            thread_ids.append(thread_id)
    return thread_ids


async def latest_completed_checkpoint_id(saver: Any, thread_id: str) -> str | None:
    """Return the newest checkpoint ending in a completed assistant response."""
    async for saved_checkpoint in saver.alist(graph_config(thread_id)):
        messages = saved_checkpoint.checkpoint.get("channel_values", {}).get(
            "messages", []
        )
        if messages and isinstance(messages[-1], AIMessage):
            return checkpoint_id(saved_checkpoint.config)
    return None


def _message_key(message: AnyMessage) -> tuple[str | None, str | None, str]:
    return message_role(message), message.id, str(message.text)


async def conversation_history(
    agent: Any,
    thread_id: str,
    selected_checkpoint: str | None,
) -> ConversationHistory | None:
    """Build one branch path plus sibling variants for each visible message."""
    selected_state = await agent.aget_state(
        graph_config(thread_id, selected_checkpoint)
    )
    selected_messages: list[AnyMessage] = selected_state.values.get("messages", [])
    selected_checkpoint_id = checkpoint_id(selected_state.config)
    if selected_checkpoint and not selected_messages:
        return None
    if not selected_messages:
        return ConversationHistory(
            thread_id=thread_id,
            checkpoint_id=selected_checkpoint_id,
            messages=[],
        )

    snapshots = [
        state async for state in agent.aget_state_history(graph_config(thread_id))
    ]
    snapshots_by_id = {
        state_id: state
        for state in snapshots
        if (state_id := checkpoint_id(state.config)) is not None
    }
    children: dict[str, list[str]] = defaultdict(list)
    for state in snapshots:
        state_id = checkpoint_id(state.config)
        parent_id = checkpoint_id(state.parent_config)
        if state_id and parent_id:
            children[parent_id].append(state_id)

    active_ancestors: set[str] = set()
    current_id = selected_checkpoint_id
    while current_id and current_id in snapshots_by_id:
        active_ancestors.add(current_id)
        current_id = checkpoint_id(snapshots_by_id[current_id].parent_config)

    active_message_states: dict[int, Any] = {}
    for state_id in active_ancestors:
        state = snapshots_by_id[state_id]
        if is_message_checkpoint(state):
            message_count = len(state.values["messages"])
            existing = active_message_states.get(message_count)
            if existing is None or (state.created_at or "") > (
                existing.created_at or ""
            ):
                active_message_states[message_count] = state

    def newest_leaf(root_id: str) -> str:
        stack = [root_id]
        leaves: list[str] = []
        while stack:
            candidate_id = stack.pop()
            candidate_children = children.get(candidate_id, [])
            if candidate_children:
                stack.extend(candidate_children)
            else:
                leaves.append(candidate_id)
        return max(leaves, key=lambda item: snapshots_by_id[item].created_at or "")

    history_messages: list[HistoryMessage] = []
    selected_keys = [_message_key(message) for message in selected_messages]

    for index, selected_message in enumerate(selected_messages):
        role = message_role(selected_message)
        active_state = active_message_states.get(index + 1)
        active_state_id = checkpoint_id(active_state.config) if active_state else None
        if role is None or active_state_id is None:
            continue

        candidates = []
        for state in snapshots:
            state_messages = state.values.get("messages", [])
            if (
                is_message_checkpoint(state)
                and len(state_messages) == index + 1
                and message_role(state_messages[-1]) == role
                and [_message_key(item) for item in state_messages[:index]]
                == selected_keys[:index]
            ):
                candidates.append(state)

        deduplicated: dict[tuple[str | None, str | None, str], Any] = {}
        for candidate in candidates:
            candidate_key = _message_key(candidate.values["messages"][-1])
            existing = deduplicated.get(candidate_key)
            candidate_is_active = checkpoint_id(candidate.config) in active_ancestors
            existing_is_active = (
                checkpoint_id(existing.config) in active_ancestors
                if existing
                else False
            )
            if (
                existing is None
                or (candidate_is_active and not existing_is_active)
                or (
                    candidate_is_active == existing_is_active
                    and (candidate.created_at or "") > (existing.created_at or "")
                )
            ):
                deduplicated[candidate_key] = candidate

        candidates = sorted(
            deduplicated.values(),
            key=lambda item: item.created_at or "",
        )
        variants: list[MessageVariant] = []
        for candidate in candidates:
            candidate_id = checkpoint_id(candidate.config)
            if candidate_id is None:
                continue
            candidate_message = candidate.values["messages"][-1]
            leaf_id = (
                selected_checkpoint_id
                if candidate_id in active_ancestors and selected_checkpoint_id
                else newest_leaf(candidate_id)
            )
            variants.append(
                MessageVariant(
                    message_id=candidate_message.id or candidate_id,
                    content=str(candidate_message.text),
                    checkpoint_id=candidate_id,
                    leaf_checkpoint_id=leaf_id,
                )
            )

        active_variant = next(
            (
                variant_index
                for variant_index, variant in enumerate(variants)
                if variant.checkpoint_id == active_state_id
            ),
            0,
        )
        history_messages.append(
            HistoryMessage(
                message_id=selected_message.id or active_state_id,
                role=role,
                content=str(selected_message.text),
                checkpoint_id=active_state_id,
                active_variant=active_variant,
                variants=variants,
            )
        )

    return ConversationHistory(
        thread_id=thread_id,
        checkpoint_id=selected_checkpoint_id,
        messages=history_messages,
    )
