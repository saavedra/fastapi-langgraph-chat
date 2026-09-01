from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessageChunk, BaseMessage

from langgraph_chat.app import create_app
from langgraph_chat.config import Settings


class MockStreamingModel:
    def __init__(
        self,
        responses: tuple[tuple[str, ...], ...] = (
            ("Original ", "reply"),
            ("Regenerated ", "reply"),
            ("Follow-up ", "reply"),
        ),
    ) -> None:
        self.calls: list[list[BaseMessage]] = []
        self.responses = responses

    async def astream(self, messages: list[BaseMessage]):
        self.calls.append(messages)
        for token in self.responses[len(self.calls) - 1]:
            yield AIMessageChunk(content=token)


class FailingModel:
    async def astream(self, messages: list[BaseMessage]):
        del messages
        raise RuntimeError("provider secret that must not reach the client")
        yield


class HangingModel:
    async def astream(self, messages: list[BaseMessage]):
        del messages
        await asyncio.sleep(1)
        yield AIMessageChunk(content="too late")


class FailsAfterSuccessModel:
    def __init__(self) -> None:
        self.call_count = 0

    async def astream(self, messages: list[BaseMessage]):
        del messages
        self.call_count += 1
        if self.call_count == 1:
            yield AIMessageChunk(content="Completed reply")
            return
        raise RuntimeError("interrupted provider call")


def make_settings(tmp_path: Path, *, timeout: float = 120.0) -> Settings:
    return Settings(
        openai_api_key="not-a-real-key",
        openai_base_url="http://model.test/v1",
        openai_model="test-model",
        checkpoint_database=tmp_path / "checkpoints.sqlite",
        request_timeout_seconds=timeout,
    )


def make_app(tmp_path: Path, model: Any, *, timeout: float = 120.0):
    settings = make_settings(tmp_path, timeout=timeout)
    return create_app(
        settings_provider=lambda: settings,
        model_factory=lambda _: model,
    )


async def send(app: Any, method: str, path: str, **kwargs: object) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.request(method, path, **kwargs)


def stream_events(response: httpx.Response) -> list[dict[str, Any]]:
    return [json.loads(line) for line in response.text.splitlines()]


def done_checkpoint(response: httpx.Response) -> str:
    done = next(event for event in stream_events(response) if event["type"] == "done")
    return done["checkpoint_id"]


def test_root_serves_split_chat_interface(tmp_path: Path) -> None:
    app = make_app(tmp_path, MockStreamingModel())

    async def run() -> tuple[
        httpx.Response,
        httpx.Response,
        httpx.Response,
        httpx.Response,
    ]:
        return (
            await send(app, "GET", "/"),
            await send(app, "GET", "/styles.css"),
            await send(app, "GET", "/app.js"),
            await send(app, "GET", "/markdown.js"),
        )

    page, styles, script, markdown = asyncio.run(run())
    assert page.status_code == 200
    assert "AI Chat Boilerplate" in page.text
    assert 'src="/app.js"' in page.text
    assert "Content-Security-Policy" in page.headers
    assert "grid-template-rows: auto minmax(0, 1fr) auto" in styles.text
    assert "overscroll-behavior: contain" in styles.text
    assert "overflow-anchor: none" in styles.text
    assert ".message-row.editing" in styles.text
    assert ".user-row.editing { margin-right: 4px; }" in styles.text
    assert ".assistant-row.editing { margin-left: 4px; }" in styles.text
    assert ".message.editing:focus-within" in styles.text
    assert "background: transparent" in styles.text
    assert "scrollToBottomIfFollowing" in script.text
    assert "stopFollowingOutput" in script.text
    assert "deferredMarkdownRenders" in script.text
    assert "Previous branch" in script.text
    assert "Save edit as a new branch" in script.text
    assert "Regenerate response" in script.text
    assert "openHistory" in script.text
    assert "switchThread" in script.text
    assert "deleteCurrentChat" in script.text
    assert "await deleteThread(deletedThreadId)" in script.text
    assert "value || currentHistory.messages.length === 0" in script.text
    assert "showRequestError" in script.text
    assert "showThreadListError" in script.text
    assert 'return "Could not reach the server."' in script.text
    assert 'createActionButton("Retry", "Retry request"' in script.text
    assert "restoreConversationAfterFailure" in script.text
    assert "activeRequestController?.abort()" in script.text
    assert '"Stop generation"' in script.text
    assert "bubble.className = `message ${role} markdown`" in script.text
    edit_shortcut = 'event.key === "Enter" && !event.shiftKey && !event.isComposing'
    assert edit_shortcut in script.text
    assert "resizeEditor" in script.text
    assert 'bubble.addEventListener("dblclick"' in script.text
    assert "History" in page.text
    assert "Delete chat" in page.text
    assert "DOMPurify.sanitize" in markdown.text
    assert "element.textContent = source" in markdown.text
    assert "integrity=" in page.text


def test_health_endpoint(tmp_path: Path) -> None:
    app = make_app(tmp_path, MockStreamingModel())

    async def run() -> httpx.Response:
        async with app.router.lifespan_context(app):
            return await send(app, "GET", "/api/v1/health")

    response = asyncio.run(run())
    assert response.json() == {"status": "ok"}


def test_threads_are_derived_from_checkpoints_newest_first(tmp_path: Path) -> None:
    model = MockStreamingModel(responses=(("First",), ("Second",)))
    app = make_app(tmp_path, model)

    async def run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with app.router.lifespan_context(app):
            empty = (await send(app, "GET", "/api/v1/threads")).json()
            await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "One", "thread_id": "thread-one"},
            )
            await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Two", "thread_id": "thread-two"},
            )
            populated = (await send(app, "GET", "/api/v1/threads")).json()
            return empty, populated

    empty, populated = asyncio.run(run())
    assert empty == {"threads": []}
    assert populated == {"threads": ["thread-two", "thread-one"]}


def test_chat_branching_editing_and_persistence(tmp_path: Path) -> None:
    model = MockStreamingModel()
    app = make_app(tmp_path, model)

    async def run_conversation() -> dict[str, Any]:
        async with app.router.lifespan_context(app):
            first = await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Original question", "thread_id": "test-thread"},
            )
            first_checkpoint = done_checkpoint(first)
            first_history = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": first_checkpoint},
                )
            ).json()

            original_ai = first_history["messages"][1]
            regenerated = await send(
                app,
                "POST",
                "/api/v1/messages/regenerate",
                json={
                    "thread_id": "test-thread",
                    "checkpoint_id": original_ai["checkpoint_id"],
                },
            )
            regenerated_checkpoint = done_checkpoint(regenerated)
            regenerated_history = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": regenerated_checkpoint},
                )
            ).json()

            regenerated_ai = regenerated_history["messages"][1]
            edited_ai = await send(
                app,
                "POST",
                "/api/v1/messages/edit",
                json={
                    "thread_id": "test-thread",
                    "checkpoint_id": regenerated_ai["checkpoint_id"],
                    "content": "Manually edited reply",
                },
            )
            edited_ai_checkpoint = done_checkpoint(edited_ai)
            edited_ai_history = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": edited_ai_checkpoint},
                )
            ).json()

            original_user = edited_ai_history["messages"][0]
            edited_user = await send(
                app,
                "POST",
                "/api/v1/messages/edit",
                json={
                    "thread_id": "test-thread",
                    "checkpoint_id": original_user["checkpoint_id"],
                    "content": "Edited question",
                },
            )
            edited_user_checkpoint = done_checkpoint(edited_user)
            edited_user_history = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": edited_user_checkpoint},
                )
            ).json()

            original_user_variant = next(
                variant
                for variant in edited_user_history["messages"][0]["variants"]
                if variant["content"] == "Original question"
            )
            original_branch = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": original_user_variant["leaf_checkpoint_id"]},
                )
            ).json()

            follow_up = await send(
                app,
                "POST",
                "/api/v1/chat",
                json={
                    "message": "Continue from here",
                    "thread_id": "test-thread",
                    "parent_checkpoint_id": edited_ai_checkpoint,
                },
            )
            follow_up_checkpoint = done_checkpoint(follow_up)

        async with app.router.lifespan_context(app):
            persisted = (
                await send(
                    app,
                    "GET",
                    "/api/v1/history/test-thread",
                    params={"checkpoint": follow_up_checkpoint},
                )
            ).json()
        return {
            "first": first,
            "regenerated": regenerated_history,
            "edited_ai": edited_ai_history,
            "edited_user": edited_user_history,
            "original_branch": original_branch,
            "persisted": persisted,
        }

    result = asyncio.run(run_conversation())
    assert result["first"].headers["content-type"].startswith("application/x-ndjson")
    first_events = stream_events(result["first"])
    assert all(event["version"] == 1 for event in first_events)
    assert [event["content"] for event in first_events[:-1]] == ["Original ", "reply"]

    regenerated_ai = result["regenerated"]["messages"][1]
    assert regenerated_ai["content"] == "Regenerated reply"
    assert len(regenerated_ai["variants"]) == 2
    assert regenerated_ai["active_variant"] == 1

    edited_ai = result["edited_ai"]["messages"][1]
    assert edited_ai["content"] == "Manually edited reply"
    assert {variant["content"] for variant in edited_ai["variants"]} == {
        "Original reply",
        "Regenerated reply",
        "Manually edited reply",
    }

    assert [message["content"] for message in result["edited_user"]["messages"]] == [
        "Edited question",
    ]
    assert len(result["edited_user"]["messages"][0]["variants"]) == 2
    assert (
        result["original_branch"]["messages"][1]["content"] == "Manually edited reply"
    )
    assert [message["content"] for message in result["persisted"]["messages"]] == [
        "Original question",
        "Manually edited reply",
        "Continue from here",
        "Follow-up reply",
    ]
    assert len(model.calls) == 3
    assert [message.content for message in model.calls[2]] == [
        "You are a helpful assistant",
        "Original question",
        "Manually edited reply",
        "Continue from here",
    ]


def test_validation_errors_and_missing_branches(tmp_path: Path) -> None:
    app = make_app(tmp_path, MockStreamingModel())

    async def run() -> tuple[httpx.Response, httpx.Response]:
        async with app.router.lifespan_context(app):
            empty = await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "", "thread_id": "test-thread"},
            )
            missing = await send(
                app,
                "GET",
                "/api/v1/history/test-thread",
                params={"checkpoint": "missing"},
            )
            return empty, missing

    empty, missing = asyncio.run(run())
    assert empty.status_code == 422
    assert missing.status_code == 404


def test_provider_errors_are_sanitized(tmp_path: Path) -> None:
    app = make_app(tmp_path, FailingModel())

    async def run() -> httpx.Response:
        async with app.router.lifespan_context(app):
            return await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Hello", "thread_id": "failure-thread"},
            )

    response = asyncio.run(run())
    event = stream_events(response)[0]
    assert event == {
        "version": 1,
        "type": "error",
        "code": "generation_failed",
        "message": "The agent could not complete the response.",
    }
    assert "provider secret" not in response.text


def test_generation_timeout_is_a_stable_stream_error(tmp_path: Path) -> None:
    app = make_app(tmp_path, HangingModel(), timeout=0.001)

    async def run() -> httpx.Response:
        async with app.router.lifespan_context(app):
            return await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Hello", "thread_id": "slow-thread"},
            )

    response = asyncio.run(run())
    assert stream_events(response) == [
        {
            "version": 1,
            "type": "error",
            "code": "generation_timeout",
            "message": "The agent took too long to respond.",
        }
    ]


def test_incomplete_turn_does_not_replace_default_resume_checkpoint(
    tmp_path: Path,
) -> None:
    app = make_app(tmp_path, FailsAfterSuccessModel())

    async def run() -> tuple[httpx.Response, dict[str, Any], dict[str, Any]]:
        async with app.router.lifespan_context(app):
            completed = await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Completed question", "thread_id": "mixed-thread"},
            )
            completed_checkpoint = done_checkpoint(completed)
            interrupted = await send(
                app,
                "POST",
                "/api/v1/chat",
                json={
                    "message": "Interrupted question",
                    "thread_id": "mixed-thread",
                    "parent_checkpoint_id": completed_checkpoint,
                },
            )
            resumed = (await send(app, "GET", "/api/v1/history/mixed-thread")).json()
            threads = (await send(app, "GET", "/api/v1/threads")).json()
            return interrupted, resumed, threads

    interrupted, resumed, threads = asyncio.run(run())
    assert stream_events(interrupted)[-1]["type"] == "error"
    assert [message["content"] for message in resumed["messages"]] == [
        "Completed question",
        "Completed reply",
    ]
    assert threads == {"threads": ["mixed-thread"]}


def test_never_completed_thread_is_not_resumable(tmp_path: Path) -> None:
    app = make_app(tmp_path, FailingModel())

    async def run() -> tuple[dict[str, Any], dict[str, Any]]:
        async with app.router.lifespan_context(app):
            await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Never completed", "thread_id": "failed-thread"},
            )
            history = (await send(app, "GET", "/api/v1/history/failed-thread")).json()
            threads = (await send(app, "GET", "/api/v1/threads")).json()
            return history, threads

    history, threads = asyncio.run(run())
    assert history["messages"] == []
    assert threads == {"threads": []}


def test_delete_thread_removes_history(tmp_path: Path) -> None:
    app = make_app(tmp_path, MockStreamingModel(responses=(("Reply",),)))

    async def run() -> tuple[httpx.Response, dict[str, Any], dict[str, Any]]:
        async with app.router.lifespan_context(app):
            await send(
                app,
                "POST",
                "/api/v1/chat",
                json={"message": "Hello", "thread_id": "delete-me"},
            )
            deleted = await send(app, "DELETE", "/api/v1/threads/delete-me")
            history = (await send(app, "GET", "/api/v1/history/delete-me")).json()
            threads = (await send(app, "GET", "/api/v1/threads")).json()
            return deleted, history, threads

    deleted, history, threads = asyncio.run(run())
    assert deleted.status_code == 204
    assert history["messages"] == []
    assert threads == {"threads": []}


def test_explicit_settings_do_not_load_dotenv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> None:
        raise AssertionError("dotenv should not be read when Settings are injected")

    monkeypatch.setattr("langgraph_chat.config.dotenv_values", fail_if_called)
    app = make_app(tmp_path, MockStreamingModel())

    async def run() -> httpx.Response:
        async with app.router.lifespan_context(app):
            return await send(app, "GET", "/api/v1/health")

    assert asyncio.run(run()).status_code == 200
