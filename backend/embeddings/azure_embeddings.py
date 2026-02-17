"""
Azure OpenAI Embeddings integration.
Uses the dedicated embedding endpoint and API key.
"""

import logging
from typing import List

from openai import AzureOpenAI

from config import settings

logger = logging.getLogger(__name__)

_client: AzureOpenAI = None


def _get_client() -> AzureOpenAI:
    """Get or create the Azure OpenAI client for embeddings."""
    global _client
    if _client is None:
        _client = AzureOpenAI(
            api_key=settings.azure_openai_embedding_api_key,
            api_version=settings.azure_openai_embedding_api_version,
            azure_endpoint=settings.azure_openai_embedding_endpoint,
        )
    return _client


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for a list of texts using Azure OpenAI.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors (list of floats).
    """
    if not texts:
        return []

    client = _get_client()
    embeddings = []

    # Process in batches of 16 (Azure OpenAI limit)
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # Clean texts: remove null chars, limit length
        cleaned = []
        for t in batch:
            t = t.replace("\x00", "").strip()
            if len(t) > 30000:
                t = t[:30000]
            if not t:
                t = " "
            cleaned.append(t)

        try:
            response = client.embeddings.create(
                input=cleaned,
                model=settings.azure_openai_embedding_deployment,
            )
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
        except Exception as e:
            logger.error(f"Embedding batch {i // batch_size} failed: {e}")
            for _ in cleaned:
                embeddings.append([0.0] * settings.embedding_dimension)

    return embeddings


def embed_query(text: str) -> List[float]:
    """Embed a single query text."""
    results = embed_texts([text])
    return results[0] if results else [0.0] * settings.embedding_dimension
