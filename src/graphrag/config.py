import os
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    qdrant_url: str = "http://127.0.0.1:6333"
    collection: str = "multihop_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_threads: int = Field(default=4, ge=1, le=16)
    chunk_words: int = 180
    chunk_overlap: int = 30
    seed: int = 42
    api_key: SecretStr = Field(
        default=SecretStr(""), validation_alias=AliasChoices("AGENT__API_KEY", "LLM_API_KEY")
    )
    base_url: str = Field(
        default="https://ftii.llm.actcognitive.org/v1", validation_alias="AGENT__BASE_URL"
    )
    model: str = Field(default="bonsai2-27b", validation_alias="AGENT__MODEL")

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


def get_settings() -> Settings:
    return Settings(_env_file=os.environ.get("RAG_ENV_FILE", ".env"))
