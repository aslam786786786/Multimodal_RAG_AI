"""
Semantic chunker that splits text into meaningful chunks
based on sentence boundaries and semantic coherence.
"""

import logging
import re
from typing import List, Dict, Any, Optional

import nltk
from nltk.tokenize import sent_tokenize

from config import settings

logger = logging.getLogger(__name__)

# Ensure punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


class Chunk:
    """Represents a text chunk with metadata."""

    def __init__(
        self,
        text: str,
        chunk_index: int,
        file_name: str,
        modality: str,
        page_number: Optional[int] = None,
        slide_number: Optional[int] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.text = text
        self.chunk_index = chunk_index
        self.file_name = file_name
        self.modality = modality
        self.page_number = page_number
        self.slide_number = slide_number
        self.timestamp = timestamp
        self.metadata = metadata or {}

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Convert chunk metadata to a flat dict for vector storage."""
        meta = {
            "file_name": self.file_name,
            "chunk_index": self.chunk_index,
            "modality": self.modality,
            "text": self.text,
        }
        if self.page_number is not None:
            meta["page_number"] = self.page_number
        if self.slide_number is not None:
            meta["slide_number"] = self.slide_number
        if self.timestamp is not None:
            meta["timestamp"] = self.timestamp
        meta.update(self.metadata)
        return meta


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token for English text)."""
    return len(text) // 4


def semantic_chunk(
    text: str,
    file_name: str,
    modality: str,
    page_number: Optional[int] = None,
    slide_number: Optional[int] = None,
    timestamp: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
    max_chunk_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> List[Chunk]:
    """
    Split text into semantic chunks using sentence boundaries.

    Strategy:
    1. Split text into sentences using NLTK
    2. Group sentences together up to the max chunk size
    3. Add overlap from the end of the previous chunk

    This produces chunks that respect sentence boundaries rather than
    splitting mid-sentence, resulting in better embeddings.
    """
    max_tokens = max_chunk_tokens or settings.chunk_size
    overlap = overlap_tokens or settings.chunk_overlap

    if not text or not text.strip():
        return []

    # Split into sentences
    sentences = sent_tokenize(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current_sentences: List[str] = []
    current_token_count = 0
    chunk_index = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        sentence_tokens = _estimate_tokens(sentence)

        # If a single sentence exceeds max, split it by clauses/words
        if sentence_tokens > max_tokens:
            # Flush current buffer
            if current_sentences:
                chunk_text = " ".join(current_sentences)
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        chunk_index=chunk_index,
                        file_name=file_name,
                        modality=modality,
                        page_number=page_number,
                        slide_number=slide_number,
                        timestamp=timestamp,
                        metadata=extra_metadata,
                    )
                )
                chunk_index += 1
                current_sentences = []
                current_token_count = 0

            # Split long sentence into word-based sub-chunks
            words = sentence.split()
            sub_chunk_words = []
            for word in words:
                sub_chunk_words.append(word)
                if _estimate_tokens(" ".join(sub_chunk_words)) >= max_tokens:
                    chunk_text = " ".join(sub_chunk_words)
                    chunks.append(
                        Chunk(
                            text=chunk_text,
                            chunk_index=chunk_index,
                            file_name=file_name,
                            modality=modality,
                            page_number=page_number,
                            slide_number=slide_number,
                            timestamp=timestamp,
                            metadata=extra_metadata,
                        )
                    )
                    chunk_index += 1
                    sub_chunk_words = []

            if sub_chunk_words:
                current_sentences = [" ".join(sub_chunk_words)]
                current_token_count = _estimate_tokens(current_sentences[0])
            continue

        # Check if adding this sentence would exceed the limit
        if current_token_count + sentence_tokens > max_tokens and current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(
                Chunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    file_name=file_name,
                    modality=modality,
                    page_number=page_number,
                    slide_number=slide_number,
                    timestamp=timestamp,
                    metadata=extra_metadata,
                )
            )
            chunk_index += 1

            # Add overlap: keep last few sentences that fit within overlap tokens
            overlap_sentences = []
            overlap_count = 0
            for s in reversed(current_sentences):
                s_tokens = _estimate_tokens(s)
                if overlap_count + s_tokens <= overlap:
                    overlap_sentences.insert(0, s)
                    overlap_count += s_tokens
                else:
                    break

            current_sentences = overlap_sentences
            current_token_count = overlap_count

        current_sentences.append(sentence)
        current_token_count += sentence_tokens

    # Flush remaining
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(
            Chunk(
                text=chunk_text,
                chunk_index=chunk_index,
                file_name=file_name,
                modality=modality,
                page_number=page_number,
                slide_number=slide_number,
                timestamp=timestamp,
                metadata=extra_metadata,
            )
        )

    return chunks
