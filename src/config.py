
"""
Application configuration for the RAG pipeline.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Store application configuration and environment variables.
    """

    app_name: str = "Customer Support RAG Assistant"

    embedding_model_name: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    knowledge_base_directory: Path = Path(
        "data/knowledge_base"
    )

    vector_store_directory: Path = Path(
        "data/vector_store"
    )

    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
