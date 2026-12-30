from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://rageval:rageval@127.0.0.1:55433/rageval"
    qdrant_url: str = "http://127.0.0.1:6335"
    qdrant_prefix: str = "rageval"
    model_cache_dir: Path = Path(".cache/models")
    model_threads: int = Field(4, ge=1)

    api_key: SecretStr | None = None
    max_upload_mb: int = Field(10, ge=1)

    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: float = Field(60, gt=0)
    llm_requests_per_minute: float = Field(0, ge=0)  # 0 means no limit
    judge_model: str | None = None
    judge_embedding_model: str = "text-embedding-3-small"
    llm_input_usd_per_1m: float = Field(0, ge=0)
    llm_output_usd_per_1m: float = Field(0, ge=0)

    @field_validator("api_key", "llm_api_key", "judge_model", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        return None if value == "" else value

    @property
    def llm_configured(self) -> bool:
        return self.llm_api_key is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
