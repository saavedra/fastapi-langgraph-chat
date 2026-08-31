from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from langgraph_chat.agent import (
    ModelFactory,
    build_graph,
    create_model,
    system_prompt_preparer,
)
from langgraph_chat.api import router
from langgraph_chat.config import PACKAGE_DIRECTORY, Settings
from langgraph_chat.runtime import Runtime, ThreadLocks

SettingsProvider = Callable[[], Settings]


def create_app(
    *,
    settings_provider: SettingsProvider = Settings.from_environment,
    model_factory: ModelFactory = create_model,
) -> FastAPI:
    """Application factory with injectable configuration and model boundaries."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        settings = settings_provider()
        settings.checkpoint_database.parent.mkdir(parents=True, exist_ok=True)
        model = model_factory(settings)
        graph = build_graph(
            model,
            system_prompt_preparer(settings.read_system_prompt()),
        )
        async with AsyncSqliteSaver.from_conn_string(
            str(settings.checkpoint_database)
        ) as saver:
            await saver.setup()
            application.state.runtime = Runtime(
                settings=settings,
                saver=saver,
                agent=graph.compile(checkpointer=saver),
                thread_locks=ThreadLocks(),
            )
            yield

    application = FastAPI(
        title="LangGraph Chat Boilerplate",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def security_headers(request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "font-src 'self' https://cdn.jsdelivr.net data:; "
            "img-src 'self' data:; connect-src 'self'",
        )
        return response

    application.include_router(router, prefix="/api/v1")

    static_directory = PACKAGE_DIRECTORY / "static"
    application.mount(
        "/",
        StaticFiles(directory=static_directory, html=True),
        name="static",
    )
    return application


app = create_app()
