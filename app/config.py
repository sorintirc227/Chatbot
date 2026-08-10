"""Application configuration.

All settings are read from the environment (or a local ``.env`` file) via
``pydantic-settings``. Secrets are wrapped in :class:`~pydantic.SecretStr` so
they are never accidentally logged or serialised.

Settings are exposed through :func:`get_settings`, a cached accessor. This
keeps the module importable without a populated environment (important for
tests) and matches the FastAPI dependency-injection idiom, where routes depend
on ``get_settings`` and tests can override it.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings, populated from the environment/``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- OpenAI / LangChain -------------------------------------------------
    openai_api_key: SecretStr = Field(
        ...,
        description="OpenAI API key. Supplied by the environment; never committed.",
    )
    # Backend selectors decouple the app from concrete providers. OpenAI is the
    # default provider; the vector store defaults to "memory" so the app runs
    # with no database, while docker-compose selects "pgvector" explicitly.
    # Tests and offline development use "stub" + "fake" + "memory".
    embedding_backend: Literal["openai", "stub"] = "openai"
    chat_backend: Literal["openai", "fake"] = "openai"
    vector_store: Literal["pgvector", "memory"] = "memory"
    embedding_model: str = "text-embedding-3-small"
    # Coupled to ``embedding_model``: text-embedding-3-small emits 1536-dim
    # vectors, which fixes the pgvector column width. Changing the model implies
    # a re-embed (see scripts/) and possibly a schema migration.
    embedding_dimensions: int = 1536
    # Must be one of the challenge's allowed chat models. Override via CHAT_MODEL
    # if the allowed list differs from this default.
    chat_model: str = "gpt-5.4-mini"
    llm_temperature: float = 0.0

    # --- Retrieval / routing ------------------------------------------------
    # Cosine similarity in [-1, 1] (higher = more similar); retrieval computes
    # similarity = 1 - cosine_distance. The threshold itself is constrained to
    # [0, 1] because a negative acceptance threshold is never useful here.
    #
    # Calibrated with eval/evaluate.py against the golden dataset using
    # text-embedding-3-small: 0.55 gives precision 1.0 (no false local matches)
    # at recall 0.87, against an F1 optimum near 0.50. This is a precision-first
    # choice: a confidently wrong KB answer is worse than falling through to the
    # LLM. The sacrificed recall becomes false negatives that fall through to the
    # scope gate and the general LLM fallback -- they are still answered, just
    # not from the knowledge base. Separately, the grounded relevance check
    # guards the other direction: false-positive matches *above* the threshold.
    similarity_threshold: float = Field(0.55, ge=0.0, le=1.0)
    # Only the best match is used. Retrieval accuracy@1 is at ceiling on the
    # evaluation set and competing entries are well separated, so a rerank stage
    # would add LLM calls and a candidate-blending risk for no measurable gain
    # (see README, "Retrieval depth"). Raising this is the first step if the
    # knowledge base grows enough for semantic collisions to matter.
    top_k: int = Field(1, ge=1)
    # Decision: local hits are re-phrased against the user's wording via grounded
    # generation (RAG). Set False to return the stored answer verbatim instead.
    personalize_local_answers: bool = True

    # --- Database (pgvector) ------------------------------------------------
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "faq"
    postgres_password: SecretStr = SecretStr("faq")
    postgres_db: str = "faq"

    # --- API auth (bonus 1) -------------------------------------------------
    api_token: SecretStr = SecretStr("dev-token-change-me")

    # --- App ----------------------------------------------------------------
    app_name: str = "Semantic FAQ Assistant"
    log_level: str = "INFO"

    @property
    def database_url(self) -> str:
        """SQLAlchemy DSN using the psycopg (v3) driver."""
        return (
            f"postgresql+psycopg://{self.postgres_user}:"
            f"{self.postgres_password.get_secret_value()}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache
def get_settings() -> Settings:
    """Return a process-wide cached :class:`Settings` instance."""
    return Settings()  # env-populated; pydantic-settings supplies required fields
