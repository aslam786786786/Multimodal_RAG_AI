"""
File content extractors for all supported modalities.
Each function takes a file path and returns extracted text with metadata.
"""

import io
import os
import csv
import subprocess
import tempfile
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from pptx import Presentation
from PIL import Image
import pandas as pd

logger = logging.getLogger(__name__)


class ExtractionResult:
    """Holds extracted text and metadata from a file."""

    def __init__(
        self,
        text: str,
        modality: str,
        file_name: str,
        page_number: Optional[int] = None,
        slide_number: Optional[int] = None,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.text = text
        self.modality = modality
        self.file_name = file_name
        self.page_number = page_number
        self.slide_number = slide_number
        self.timestamp = timestamp
        self.metadata = metadata or {}


def extract_pdf(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from PDF files page by page using PyMuPDF."""
    results = []
    try:
        doc = fitz.open(str(file_path))
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()

            # Also try to extract text from images on the page via OCR
            if not text:
                # Try to get images from the page for OCR
                image_list = page.get_images(full=True)
                ocr_texts = []
                for img_info in image_list:
                    try:
                        xref = img_info[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        img = Image.open(io.BytesIO(image_bytes))
                        try:
                            import pytesseract
                            ocr_text = pytesseract.image_to_string(img).strip()
                            if ocr_text:
                                ocr_texts.append(ocr_text)
                        except Exception:
                            pass
                    except Exception:
                        continue
                if ocr_texts:
                    text = "\n".join(ocr_texts)

            if text:
                results.append(
                    ExtractionResult(
                        text=text,
                        modality="document",
                        file_name=file_name,
                        page_number=page_num + 1,
                        metadata={"source_type": "pdf", "total_pages": len(doc)},
                    )
                )
        doc.close()
    except Exception as e:
        logger.error(f"Error extracting PDF {file_name}: {e}")
        raise

    return results


def extract_docx(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from DOCX files."""
    results = []
    try:
        doc = DocxDocument(str(file_path))
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text.strip())

        # Also extract tables
        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_data = [cell.text.strip() for cell in row.cells]
                table_text.append(" | ".join(row_data))
            if table_text:
                paragraphs.append("\n".join(table_text))

        full_text = "\n\n".join(paragraphs)
        if full_text:
            results.append(
                ExtractionResult(
                    text=full_text,
                    modality="document",
                    file_name=file_name,
                    metadata={"source_type": "docx"},
                )
            )
    except Exception as e:
        logger.error(f"Error extracting DOCX {file_name}: {e}")
        raise

    return results


def extract_txt(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from plain text files."""
    results = []
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()

        if text:
            results.append(
                ExtractionResult(
                    text=text,
                    modality="document",
                    file_name=file_name,
                    metadata={"source_type": "txt"},
                )
            )
    except Exception as e:
        logger.error(f"Error extracting TXT {file_name}: {e}")
        raise

    return results


def extract_csv(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from CSV files, converting to markdown table format."""
    results = []
    try:
        df = pd.read_csv(str(file_path))

        # Convert to markdown table for better LLM understanding
        markdown_table = df.to_markdown(index=False)

        if markdown_table:
            results.append(
                ExtractionResult(
                    text=markdown_table,
                    modality="document",
                    file_name=file_name,
                    metadata={
                        "source_type": "csv",
                        "rows": len(df),
                        "columns": len(df.columns),
                        "column_names": list(df.columns),
                    },
                )
            )
    except Exception as e:
        logger.error(f"Error extracting CSV {file_name}: {e}")
        raise

    return results


def extract_pptx(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from PPTX files slide by slide."""
    results = []
    try:
        prs = Presentation(str(file_path))
        for slide_num, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for paragraph in shape.text_frame.paragraphs:
                        text = paragraph.text.strip()
                        if text:
                            texts.append(text)

                # Extract table text
                if shape.has_table:
                    table = shape.table
                    for row in table.rows:
                        row_text = [cell.text.strip() for cell in row.cells]
                        texts.append(" | ".join(row_text))

            slide_text = "\n".join(texts)
            if slide_text:
                results.append(
                    ExtractionResult(
                        text=slide_text,
                        modality="document",
                        file_name=file_name,
                        slide_number=slide_num,
                        metadata={
                            "source_type": "pptx",
                            "total_slides": len(prs.slides),
                        },
                    )
                )
    except Exception as e:
        logger.error(f"Error extracting PPTX {file_name}: {e}")
        raise

    return results


def extract_image(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Extract text from images using OCR (pytesseract)."""
    results = []
    try:
        img = Image.open(str(file_path))

        # OCR extraction
        try:
            import pytesseract
            ocr_text = pytesseract.image_to_string(img).strip()
        except ImportError:
            logger.warning("pytesseract not installed, skipping OCR")
            ocr_text = ""
        except Exception as e:
            logger.warning(f"OCR failed for {file_name}: {e}")
            ocr_text = ""

        # Build result text
        text_parts = []
        if ocr_text:
            text_parts.append(f"[OCR Text from image '{file_name}']:\n{ocr_text}")
        else:
            text_parts.append(
                f"[Image '{file_name}' uploaded — no text detected via OCR]"
            )

        results.append(
            ExtractionResult(
                text="\n\n".join(text_parts),
                modality="image",
                file_name=file_name,
                metadata={"source_type": "image", "image_size": img.size},
            )
        )
    except Exception as e:
        logger.error(f"Error extracting image {file_name}: {e}")
        raise

    return results


def extract_audio(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """
    Extract text from audio using Azure OpenAI Whisper (via the openai SDK).
    Falls back to a placeholder if transcription is unavailable.
    """
    results = []
    try:
        from openai import AzureOpenAI
        from config import settings

        client = AzureOpenAI(
            api_key=settings.azure_openai_chat_api_key,
            api_version=settings.azure_openai_chat_api_version,
            azure_endpoint=settings.azure_openai_chat_endpoint,
        )

        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper", file=audio_file
            )

        text = transcript.text.strip() if transcript.text else ""

        if text:
            results.append(
                ExtractionResult(
                    text=f"[Audio Transcription from '{file_name}']:\n{text}",
                    modality="audio",
                    file_name=file_name,
                    metadata={"source_type": "audio"},
                )
            )
        else:
            results.append(
                ExtractionResult(
                    text=f"[Audio file '{file_name}' uploaded — transcription returned empty]",
                    modality="audio",
                    file_name=file_name,
                    metadata={"source_type": "audio"},
                )
            )
    except ImportError:
        logger.warning("openai package not available for audio transcription")
        results.append(
            ExtractionResult(
                text=f"[Audio file '{file_name}' uploaded — transcription not available]",
                modality="audio",
                file_name=file_name,
                metadata={"source_type": "audio"},
            )
        )
    except Exception as e:
        logger.error(f"Error extracting audio {file_name}: {e}")
        results.append(
            ExtractionResult(
                text=f"[Audio file '{file_name}' uploaded — transcription failed: {str(e)}]",
                modality="audio",
                file_name=file_name,
                metadata={"source_type": "audio"},
            )
        )

    return results


def extract_video(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """
    Extract content from video:
    1. Extract audio track and transcribe it
    2. Extract keyframes and run OCR on them
    """
    results = []

    # Step 1: Extract audio from video using ffmpeg
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
            tmp_audio_path = tmp_audio.name

        subprocess.run(
            [
                "ffmpeg", "-i", str(file_path),
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                tmp_audio_path, "-y",
            ],
            capture_output=True,
            timeout=120,
        )

        if os.path.exists(tmp_audio_path) and os.path.getsize(tmp_audio_path) > 0:
            audio_results = extract_audio(Path(tmp_audio_path), file_name)
            for r in audio_results:
                r.metadata["source_type"] = "video_audio"
                r.modality = "video"
            results.extend(audio_results)

        # Cleanup audio temp
        if os.path.exists(tmp_audio_path):
            os.unlink(tmp_audio_path)
    except Exception as e:
        logger.warning(f"Could not extract audio from video {file_name}: {e}")

    # Step 2: Extract keyframes for OCR
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            subprocess.run(
                [
                    "ffmpeg", "-i", str(file_path),
                    "-vf", "fps=1/10",  # 1 frame every 10 seconds
                    os.path.join(tmp_dir, "frame_%04d.png"),
                    "-y",
                ],
                capture_output=True,
                timeout=120,
            )

            frame_files = sorted(Path(tmp_dir).glob("frame_*.png"))
            for i, frame_path in enumerate(frame_files[:10]):  # Max 10 frames
                try:
                    frame_results = extract_image(frame_path, file_name)
                    for r in frame_results:
                        r.metadata["source_type"] = "video_frame"
                        r.metadata["frame_number"] = i + 1
                        r.modality = "video"
                        r.timestamp = f"~{(i + 1) * 10}s"
                    results.extend(frame_results)
                except Exception:
                    continue
    except Exception as e:
        logger.warning(f"Could not extract frames from video {file_name}: {e}")

    if not results:
        results.append(
            ExtractionResult(
                text=f"[Video file '{file_name}' uploaded — extraction failed]",
                modality="video",
                file_name=file_name,
                metadata={"source_type": "video"},
            )
        )

    return results


# Router mapping: extension → extractor function
EXTRACTOR_MAP = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_txt,
    ".csv": extract_csv,
    ".pptx": extract_pptx,
    ".png": extract_image,
    ".jpg": extract_image,
    ".jpeg": extract_image,
    ".mp3": extract_audio,
    ".wav": extract_audio,
    ".mp4": extract_video,
}


def extract_content(file_path: Path, file_name: str) -> List[ExtractionResult]:
    """Route to the correct extractor based on file extension."""
    ext = Path(file_name).suffix.lower()
    extractor = EXTRACTOR_MAP.get(ext)
    if not extractor:
        raise ValueError(f"Unsupported file type: {ext}")
    return extractor(file_path, file_name)
