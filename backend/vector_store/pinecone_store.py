"""
Pinecone vector store integration.
Handles index creation, upserting vectors, and similarity search.
"""

import logging
from typing import List, Dict, Any, Optional

from pinecone import Pinecone, ServerlessSpec

from config import settings

logger = logging.getLogger(__name__)

# Module-level client
_pc: Pinecone = None
_index = None


def _get_pinecone() -> Pinecone:
    """Get or create the Pinecone client."""
    global _pc
    if _pc is None:
        _pc = Pinecone(api_key=settings.pinecone_api_key)
    return _pc


def init_index() -> None:
    """
    Initialize the Pinecone index.
    Creates the index if it doesn't exist.
    """
    global _index
    pc = _get_pinecone()

    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if settings.pinecone_index_name not in existing_indexes:
        logger.info(
            f"Creating Pinecone index '{settings.pinecone_index_name}' "
            f"with dimension {settings.embedding_dimension}"
        )
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )
        logger.info(f"Index '{settings.pinecone_index_name}' created successfully")
    else:
        logger.info(f"Using existing Pinecone index '{settings.pinecone_index_name}'")

    _index = pc.Index(settings.pinecone_index_name)


def get_index():
    """Get the initialized Pinecone index."""
    global _index
    if _index is None:
        init_index()
    return _index


def upsert_vectors(
    ids: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
    namespace: str = "",
    batch_size: int = 100,
) -> int:
    """
    Upsert vectors into Pinecone in batches.

    Args:
        ids: Vector IDs.
        embeddings: Embedding vectors.
        metadatas: Metadata dicts for each vector.
        namespace: Pinecone namespace.
        batch_size: Number of vectors per batch.

    Returns:
        Total number of vectors upserted.
    """
    index = get_index()
    total_upserted = 0

    # Clean metadata: Pinecone doesn't support list/dict values well
    clean_metadatas = []
    for meta in metadatas:
        clean = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif isinstance(v, list):
                clean[k] = str(v)
            elif isinstance(v, dict):
                clean[k] = str(v)
            elif v is None:
                continue
            else:
                clean[k] = str(v)
        clean_metadatas.append(clean)

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_embs = embeddings[i : i + batch_size]
        batch_meta = clean_metadatas[i : i + batch_size]

        vectors = [
            {"id": vid, "values": emb, "metadata": meta}
            for vid, emb, meta in zip(batch_ids, batch_embs, batch_meta)
        ]

        try:
            index.upsert(vectors=vectors, namespace=namespace)
            total_upserted += len(vectors)
            logger.info(
                f"Upserted batch {i // batch_size + 1}: {len(vectors)} vectors"
            )
        except Exception as e:
            logger.error(f"Upsert batch {i // batch_size + 1} failed: {e}")
            raise

    return total_upserted


def query_vectors(
    query_embedding: List[float],
    top_k: int = None,
    namespace: str = "",
    filter: Optional[Dict[str, Any]] = None,
    include_metadata: bool = True,
) -> List[Dict[str, Any]]:
    """
    Query Pinecone for similar vectors.

    Args:
        query_embedding: Query embedding vector.
        top_k: Number of results to return.
        namespace: Pinecone namespace.
        filter: Metadata filter.
        include_metadata: Whether to include metadata.

    Returns:
        List of match dicts with id, score, and metadata.
    """
    index = get_index()
    k = top_k or settings.top_k

    try:
        results = index.query(
            vector=query_embedding,
            top_k=k,
            namespace=namespace,
            filter=filter,
            include_metadata=include_metadata,
        )

        matches = []
        for match in results.get("matches", []):
            matches.append(
                {
                    "id": match["id"],
                    "score": match["score"],
                    "metadata": match.get("metadata", {}),
                }
            )
        return matches
    except Exception as e:
        logger.error(f"Pinecone query failed: {e}")
        return []


def delete_by_file(file_name: str, namespace: str = "") -> None:
    """Delete all vectors associated with a specific file."""
    index = get_index()
    try:
        # Use metadata filter to find and delete
        index.delete(
            filter={"file_name": {"$eq": file_name}},
            namespace=namespace,
        )
        logger.info(f"Deleted vectors for file: {file_name}")
    except Exception as e:
        logger.error(f"Delete failed for file {file_name}: {e}")


def get_index_stats() -> Dict[str, Any]:
    """Get statistics about the Pinecone index."""
    index = get_index()
    try:
        stats = index.describe_index_stats()
        # Manually extract serializable fields to avoid RLock serialization errors
        total = getattr(stats, "total_vector_count", 0) or 0
        namespaces_raw = getattr(stats, "namespaces", {}) or {}
        namespaces = {}
        for ns_name, ns_info in namespaces_raw.items():
            namespaces[ns_name] = {
                "vector_count": getattr(ns_info, "vector_count", 0) or 0,
            }
        return {
            "total_vector_count": total,
            "namespaces": namespaces,
        }
    except Exception as e:
        logger.error(f"Failed to get index stats: {e}")
        return {"total_vector_count": 0, "namespaces": {}}
