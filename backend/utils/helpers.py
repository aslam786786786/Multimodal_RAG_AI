"""Utility helpers for the RAG bot."""

import os
import uuid
import aiofiles
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import settings

# Supported file extensions by modality
SUPPORTED_EXTENSIONS = {
    "document": {".pdf", ".docx", ".txt", ".csv", ".pptx"},
    "image": {".png", ".jpg", ".jpeg"},
    "audio": {".mp3", ".wav"},
    "video": {".mp4"},
}

ALL_EXTENSIONS = set()
for exts in SUPPORTED_EXTENSIONS.values():
    ALL_EXTENSIONS.update(exts)

EXTENSION_TO_MODALITY = {}
for modality, exts in SUPPORTED_EXTENSIONS.items():
    for ext in exts:
        EXTENSION_TO_MODALITY[ext] = modality


def generate_id() -> str:
    """Generate a unique ID."""
    return str(uuid.uuid4())


def get_file_extension(filename: str) -> str:
    """Get lowercase file extension including the dot."""
    return Path(filename).suffix.lower()


def get_modality(filename: str) -> Optional[str]:
    """Determine the modality of a file based on its extension."""
    ext = get_file_extension(filename)
    return EXTENSION_TO_MODALITY.get(ext)


def is_supported_file(filename: str) -> bool:
    """Check if a file type is supported."""
    return get_file_extension(filename) in ALL_EXTENSIONS


def get_upload_dir() -> Path:
    """Get and ensure the upload directory exists."""
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


async def save_upload_file(file_content: bytes, filename: str) -> Path:
    """Save uploaded file to disk asynchronously."""
    upload_dir = get_upload_dir()
    unique_name = f"{generate_id()}_{filename}"
    file_path = upload_dir / unique_name
    async with aiofiles.open(file_path, "wb") as f:
        await f.write(file_content)
    return file_path


def cleanup_file(file_path: Path) -> None:
    """Remove a temporary file."""
    try:
        if file_path.exists():
            file_path.unlink()
    except Exception:
        pass


def get_timestamp() -> str:
    """Get current UTC timestamp as an ISO string."""
    return datetime.now(timezone.utc).isoformat()


def validate_file_size(file_size: int) -> bool:
    """Check if file size is within the allowed limit."""
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    return file_size <= max_bytes
