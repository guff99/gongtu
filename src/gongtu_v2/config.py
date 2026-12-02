"""Load application settings from the environment and an optional .env file."""

from os import environ
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    llm_base_url: str | None = None
    llm_api_key: str | None = Field(default=None, repr=False)
    fast_vlm_model: str = "qwen3-vl-flash"
    fast_vlm_thinking: bool = False
    fast_vlm_timeout_s: int = Field(default=15, gt=0)
    strong_vlm_model: str = "qwen3-vl-plus"
    strong_vlm_thinking: str = "medium"
    strong_vlm_timeout_s: int = Field(default=45, gt=0)
    max_refinement_rounds: int = Field(default=2, ge=0)
    sandbox_timeout_s: int = Field(default=25, gt=0)
    sandbox_memory_mb: int = Field(default=2048, gt=0)
    enable_deskew: bool = False


def load_config(env_path: Path | None = None) -> AppConfig:
    """Read the given file (default .env in the cwd) and apply process overrides."""
    file_values = dotenv_values(env_path if env_path is not None else Path(".env"))
    values = {key: value for key, value in file_values.items() if value is not None}
    values.update(environ)
    settings: dict[str, str | None] = {
        name: values[name.upper()] for name in AppConfig.model_fields if name.upper() in values
    }
    settings["llm_base_url"] = values.get("LLM_BASE_URL") or values.get("BAILIAN_BASE_URL") or None
    settings["llm_api_key"] = values.get("LLM_API_KEY") or values.get("BAILIAN_API_KEY") or None
    return AppConfig.model_validate(settings)
