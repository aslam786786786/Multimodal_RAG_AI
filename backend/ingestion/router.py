"""
Upload API router — handles file uploads and indexing status polling.
"""

import logging
from pathlib import Path
from typing import List

from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from pydantic import BaseModel

from config import settings
from utils.helpers import (
    generate_id,
    is_supported_file,
    validate_file_size,
    save_upload_file,
    get_file_extension,
    get_modality,
    ALL_EXTENSIONS,
)
from ingestion.pipeline import run_ingestion_pipeline, get_task_status

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload", tags=["Upload"])


class UploadResponse(BaseModel):
    """Response model for file upload."""
    task_id: str
    file_name: str
    modality: str
    status: str
    message: str


class BatchUploadResponse(BaseModel):
    """Response model for batch file upload."""
    tasks: List[UploadResponse]
    total_files: int


@router.post("/", response_model=BatchUploadResponse)
async def upload_files(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
):
    """
    Upload one or more files for indexing.
    Files are saved to disk and processed in the background.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    tasks = []

    for file in files:
        # Validate file type
        if not is_supported_file(file.filename):
            tasks.append(
                UploadResponse(
                    task_id="",
                    file_name=file.filename,
                    modality="unknown",
                    status="rejected",
                    message=f"Unsupported file type. Supported: {', '.join(sorted(ALL_EXTENSIONS))}",
                )
            )
            continue

        # Read file content
        content = await file.read()

        # Validate file size
        if not validate_file_size(len(content)):
            tasks.append(
                UploadResponse(
                    task_id="",
                    file_name=file.filename,
                    modality=get_modality(file.filename) or "unknown",
                    status="rejected",
                    message=f"File too large. Max size: {settings.max_file_size_mb}MB",
                )
            )
            continue

        # Save file
        file_path = await save_upload_file(content, file.filename)

        # Create task
        task_id = generate_id()
        modality = get_modality(file.filename) or "unknown"

        # Schedule background processing
        background_tasks.add_task(
            run_ingestion_pipeline,
            file_path=file_path,
            file_name=file.filename,
            task_id=task_id,
        )

        tasks.append(
            UploadResponse(
                task_id=task_id,
                file_name=file.filename,
                modality=modality,
                status="processing",
                message="File uploaded and indexing started",
            )
        )
        logger.info(f"File '{file.filename}' uploaded, task_id={task_id}")

    return BatchUploadResponse(
        tasks=tasks,
        total_files=len(tasks),
    )


@router.get("/status/{task_id}")
async def get_upload_status(task_id: str):
    """Get the status of an indexing task."""
    status = get_task_status(task_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return status
