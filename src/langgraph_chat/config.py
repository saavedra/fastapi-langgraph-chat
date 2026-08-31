from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr

PACKAGE_DIRECTORY = Path(__file__).parent
PROJECT_DIRECTORY = PACKAGE_DIRECTORY.parent.parent


class Settings(BaseModel):
    """Runtime configuration for the chat application."""

    model_config = ConfigDict(frozen=True)

    openai_api_key: SecretStr = Field(min_length=1)
    openai_base_url: str = Field(min_length=1)
    openai_model: str = Field(min_length=1)
    checkpoint_database: Path = PROJECT_DIRECTORY / "data" / "checkpoints.sqlite"
    system_prompt_file: Path = PACKAGE_DIRECTORY / "prompts" / "system.txt"
    request_timeout_seconds: float = Field(default=120.0, gt=0)

    @classmethod
    def from_environment(
        cls,
        env_file: Path | None = PROJECT_DIRECTORY / ".env",
        environ: Mapping[str, str] | None = None,
    ) -> Settings:
        """Load runtime settings without modifying the process environment."""
        values: dict[str, str | None] = {}
        if env_file is not None and env_file.is_file():
            values.update(dotenv_values(env_file))
        values.update(environ if environ is not None else os.environ)

        return cls(
            openai_api_key=values.get("OPENAI_API_KEY", ""),
            openai_base_url=values.get("OPENAI_BASE_URL", ""),
            openai_model=values.get("OPENAI_MODEL", ""),
            checkpoint_database=Path(
                values.get("CHECKPOINT_DATABASE")
                or PROJECT_DIRECTORY / "data" / "checkpoints.sqlite"
            ),
            system_prompt_file=Path(
                values.get("SYSTEM_PROMPT_FILE")
                or PACKAGE_DIRECTORY / "prompts" / "system.txt"
            ),
            request_timeout_seconds=float(
                values.get("REQUEST_TIMEOUT_SECONDS") or 120.0
            ),
        )

    def read_system_prompt(self) -> str:
        return self.system_prompt_file.read_text(encoding="utf-8").strip()
