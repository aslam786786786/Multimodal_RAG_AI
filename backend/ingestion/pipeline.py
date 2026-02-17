"""
Ingestion pipeline — orchestrates file extraction, chunking, embedding, and upserting.
Designed to run as a FastAPI background task.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime, timezone

from ingestion.extractors import extract_content
from ingestion.chunker import semantic_chunk
from embeddings.azure_embeddings import embed_texts
from vector_store.pinecone_store import upsert_vectors
from utils.helpers import generate_id, get_timestamp

logger = logging.getLogger(__name__)

# Task status tracker
_task_status: Dict[str, Dict[str, Any]] = {}


def get_task_status(task_id: str) -> Optional[Dict[str, Any]]:
    """Get the status of an indexing task."""
    return _task_status.get(task_id)


def run_ingestion_pipeline(
    file_path: Path,
    file_name: str,
    task_id: str,
) -> None:
    """
    Full ingestion pipeline:
    1. Extract content from file
    2. Chunk the extracted text semantically
    3. Embed all chunks
    4. Upsert to Pinecone

    This runs synchronously but is meant to be called from a background task.
    """
    _task_status[task_id] = {
        "status": "processing",
        "file_name": file_name,
        "stage": "extracting",
        "progress": 0,
        "started_at": get_timestamp(),
        "error": None,
    }

    try:
        # Stage 1: Extract content
        logger.info(f"[{task_id}] Extracting content from {file_name}")
        _task_status[task_id]["stage"] = "extracting"
        _task_status[task_id]["progress"] = 10

        extraction_results = extract_content(file_path, file_name)

        if not extraction_results:
            _task_status[task_id] = {
                **_task_status[task_id],
                "status": "completed",
                "stage": "done",
                "progress": 100,
                "warning": "No text content could be extracted from the file.",
                "chunks_created": 0,
                "vectors_upserted": 0,
            }
            return

        # Stage 2: Chunk the extracted text
        logger.info(f"[{task_id}] Chunking {len(extraction_results)} extraction results")
        _task_status[task_id]["stage"] = "chunking"
        _task_status[task_id]["progress"] = 30

        all_chunks = []
        for result in extraction_results:
            chunks = semantic_chunk(
                text=result.text,
                file_name=result.file_name,
                modality=result.modality,
                page_number=result.page_number,
                slide_number=result.slide_number,
                timestamp=result.timestamp,
                extra_metadata=result.metadata,
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            _task_status[task_id] = {
                **_task_status[task_id],
                "status": "completed",
                "stage": "done",
                "progress": 100,
                "warning": "Content was extracted but produced no chunks.",
                "chunks_created": 0,
                "vectors_upserted": 0,
            }
            return

        logger.info(f"[{task_id}] Created {len(all_chunks)} chunks")

        # Stage 3: Embed chunks
        logger.info(f"[{task_id}] Embedding {len(all_chunks)} chunks")
        _task_status[task_id]["stage"] = "embedding"
        _task_status[task_id]["progress"] = 50

        chunk_texts = [chunk.text for chunk in all_chunks]
        embeddings = embed_texts(chunk_texts)

        # Stage 4: Upsert to Pinecone
        logger.info(f"[{task_id}] Upserting {len(all_chunks)} vectors to Pinecone")
        _task_status[task_id]["stage"] = "upserting"
        _task_status[task_id]["progress"] = 75

        ids = [generate_id() for _ in all_chunks]
        metadatas = [chunk.to_metadata_dict() for chunk in all_chunks]

        # Add ingestion timestamp to all metadata
        ingest_time = get_timestamp()
        for meta in metadatas:
            meta["ingested_at"] = ingest_time

        total_upserted = upsert_vectors(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Done
        _task_status[task_id] = {
            **_task_status[task_id],
            "status": "completed",
            "stage": "done",
            "progress": 100,
            "chunks_created": len(all_chunks),
            "vectors_upserted": total_upserted,
            "completed_at": get_timestamp(),
        }
        logger.info(
            f"[{task_id}] Pipeline complete: "
            f"{len(all_chunks)} chunks, {total_upserted} vectors"
        )

    except Exception as e:
        logger.error(f"[{task_id}] Pipeline failed: {e}", exc_info=True)
        _task_status[task_id] = {
            **_task_status[task_id],
            "status": "failed",
            "stage": "error",
            "error": str(e),
            "failed_at": get_timestamp(),
        }
