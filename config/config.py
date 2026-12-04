from pathlib import Path

from pydantic import Field, AliasChoices
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: mylanggraphandhain/ (parent of src/), so .env loads from any cwd.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )
    OPENAI_API_KEY: str = Field(..., description="OpenAI API key")
    OPENAI_MODEL: str = Field(
        default="gpt-4o-mini",
        description="OpenAI chat model",
        validation_alias=AliasChoices("OPENAI_MODEL", "OPEN_API_MODEL"),
    )
    # Chat models (gpt-4o-mini) are NOT valid embedding models.
    OPENAI_EMBEDDING_MODEL: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model used for RAG",
    )
    TAVILY_API_KEY: str = Field(..., description="Tavily API key")
    PINECONE_API_KEY: str = Field(..., description="Pinecone API key")
    PINECONE_INDEX_NAME: str = Field(..., description="Pinecone index name")
    DATABASE_URL: str = Field(..., description="Postgres URL for LangGraph checkpointer")

    def model_post_init(self, __context) -> None:
        object.__setattr__(self, "OPENAI_API_KEY", self.OPENAI_API_KEY.strip())
        object.__setattr__(self, "TAVILY_API_KEY", self.TAVILY_API_KEY.strip())
        object.__setattr__(self, "OPENAI_MODEL", self.OPENAI_MODEL.strip())
        object.__setattr__(
            self, "OPENAI_EMBEDDING_MODEL", self.OPENAI_EMBEDDING_MODEL.strip()
        )
        object.__setattr__(self, "PINECONE_API_KEY", self.PINECONE_API_KEY.strip())
        object.__setattr__(self, "PINECONE_INDEX_NAME", self.PINECONE_INDEX_NAME.strip())
        object.__setattr__(self, "DATABASE_URL", self.DATABASE_URL.strip())


_settings: Settings | None = None


def load_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def get_settings() -> Settings:
    return load_settings()
