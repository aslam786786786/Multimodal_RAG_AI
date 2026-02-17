"""
Semantic retriever — embeds user queries and retrieves relevant chunks from Pinecone.
"""

import logging
from typing import List, Dict, Any, Optional

from embeddings.azure_embeddings import embed_query
from vector_store.pinecone_store import query_vectors
from config import settings

logger = logging.getLogger(__name__)


class RetrievalResult:
    """A single retrieved chunk with score and metadata."""

    def __init__(self, text: str, score: float, metadata: Dict[str, Any]):
        self.text = text
        self.score = score
        self.metadata = metadata

    @property
    def file_name(self) -> str:
        return self.metadata.get("file_name", "Unknown")

    @property
    def page_number(self) -> Optional[int]:
        return self.metadata.get("page_number")

    @property
    def modality(self) -> str:
        return self.metadata.get("modality", "unknown")

    def to_citation(self) -> str:
        """Format as a citation string."""
        parts = [f"📄 {self.file_name}"]
        if self.page_number:
            parts.append(f"Page {self.page_number}")
        slide = self.metadata.get("slide_number")
        if slide:
            parts.append(f"Slide {slide}")
        ts = self.metadata.get("timestamp")
        if ts:
            parts.append(f"Time: {ts}")
        parts.append(f"({self.modality})")
        return " | ".join(parts)


def retrieve(
    query: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
    file_filter: Optional[str] = None,
) -> List[RetrievalResult]:
    """
    Retrieve relevant chunks for a query.

    Args:
        query: User question.
        top_k: Number of results (defaults to settings.top_k).
        score_threshold: Minimum score threshold (defaults to settings.score_threshold).
        file_filter: Optional filter to restrict to a specific file.

    Returns:
        List of RetrievalResult sorted by score descending.
    """
    k = top_k or settings.top_k
    threshold = score_threshold or settings.score_threshold

    # Embed the query
    query_embedding = embed_query(query)

    # Build optional filter
    pinecone_filter = None
    if file_filter:
        pinecone_filter = {"file_name": {"$eq": file_filter}}

    # Query Pinecone
    matches = query_vectors(
        query_embedding=query_embedding,
        top_k=k,
        filter=pinecone_filter,
        include_metadata=True,
    )

    # Filter by score threshold and build results
    results = []
    seen_texts = set()
    for match in matches:
        if match["score"] >= threshold:
            text = match["metadata"].get("text", "")
            # Deduplicate: skip chunks with identical text (from duplicate uploads)
            text_key = text.strip()[:200]  # Use first 200 chars as dedup key
            if text_key in seen_texts:
                continue
            seen_texts.add(text_key)
            results.append(
                RetrievalResult(
                    text=text,
                    score=match["score"],
                    metadata=match["metadata"],
                )
            )

    logger.info(
        f"Retrieved {len(results)} chunks for query "
        f"(top_k={k}, threshold={threshold})"
    )
    return results
