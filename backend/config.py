"""
Centralized configuration management using pydantic-settings.
All settings are loaded from environment variables / .env file.
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Azure OpenAI — Embedding (own endpoint + key)
    azure_openai_embedding_api_key: str
    azure_openai_embedding_endpoint: str
    azure_openai_embedding_api_version: str = "2023-05-15"
    azure_openai_embedding_deployment: str = "text-embedding-ada-002"
    embedding_dimension: int = 1536

    # Azure OpenAI — Chat (own endpoint + key)
    azure_openai_chat_api_key: str
    azure_openai_chat_endpoint: str
    azure_openai_chat_api_version: str = "2024-02-15-preview"
    azure_openai_chat_deployment: str = "gpt-4o"

    # Pinecone
    pinecone_api_key: str
    pinecone_index_name: str = "rag-multimodal"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # RAG
    top_k: int = 5
    score_threshold: float = 0.7
    chunk_size: int = 512
    chunk_overlap: int = 50

    # App
    upload_dir: str = "./uploads"
    max_file_size_mb: int = 50
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def allowed_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.allowed_origins.split(",")]

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
    }


settings = Settings()
