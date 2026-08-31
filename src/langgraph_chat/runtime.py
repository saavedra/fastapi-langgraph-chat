from __future__ import annotations

import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langgraph_chat.config import Settings


class ThreadLocks:
    """Serialize writes within a thread while allowing separate threads in parallel."""

    def __init__(self) -> None:
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    @asynccontextmanager
    async def hold(self, thread_id: str):
        lock = self._locks[thread_id]
        async with lock:
            yield


@dataclass(slots=True)
class Runtime:
    settings: Settings
    saver: AsyncSqliteSaver
    agent: Any
    thread_locks: ThreadLocks
