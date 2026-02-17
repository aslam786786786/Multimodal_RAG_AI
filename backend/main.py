"""
FastAPI application entry point.
Sets up CORS, lifespan events, and all API routes.
"""

import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import settings
from ingestion.router import router as upload_router
from vector_store.pinecone_store import init_index, get_index_stats, get_index
from rag_chain.chain import query_rag, stream_rag, clear_history

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — initialize services on startup."""
    logger.info("🚀 Starting Multimodal RAG Bot...")
    try:
        init_index()
        logger.info("✅ Pinecone index initialized")
    except Exception as e:
        logger.error(f"⚠️ Pinecone initialization failed: {e}")
        logger.info("The app will start, but upload/query will fail until Pinecone is configured.")
    yield
    logger.info("👋 Shutting down Multimodal RAG Bot...")


app = FastAPI(
    title="Multimodal RAG AI Bot",
    description="Production-ready RAG chatbot supporting documents, images, audio, and video",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(upload_router)


# ---- Request / Response Models ----

class ChatRequest(BaseModel):
    """Chat request payload."""
    query: str
    session_id: str
    top_k: Optional[int] = None
    file_filter: Optional[str] = None
    stream: bool = True


class ChatResponse(BaseModel):
    """Non-streaming chat response."""
    answer: str
    citations: list
    sources: list
    session_id: str


# ---- API Routes ----

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "Multimodal RAG AI Bot",
        "version": "1.0.0",
    }


@app.get("/api/stats")
async def index_stats():
    """Get Pinecone index statistics."""
    try:
        stats = get_index_stats()
        return {"status": "ok", **stats}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """
    Chat endpoint — supports both streaming and non-streaming modes.

    For streaming: Returns SSE (Server-Sent Events) stream.
    For non-streaming: Returns JSON response.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if request.stream:
        return StreamingResponse(
            _stream_response(request),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        try:
            result = query_rag(
                query=request.query,
                session_id=request.session_id,
                top_k=request.top_k,
                file_filter=request.file_filter,
            )
            return ChatResponse(
                answer=result["answer"],
                citations=result["citations"],
                sources=result["sources"],
                session_id=request.session_id,
            )
        except Exception as e:
            logger.error(f"Chat error: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=str(e))


async def _stream_response(request: ChatRequest):
    """Generate SSE stream from the RAG chain."""
    try:
        for event in stream_rag(
            query=request.query,
            session_id=request.session_id,
            top_k=request.top_k,
            file_filter=request.file_filter,
        ):
            data = json.dumps(event)
            yield f"data: {data}\n\n"
    except Exception as e:
        logger.error(f"Stream error: {e}", exc_info=True)
        error_data = json.dumps({"type": "error", "content": str(e)})
        yield f"data: {error_data}\n\n"


@app.post("/api/chat/clear")
async def clear_chat(session_id: str):
    """Clear conversation history for a session."""
    clear_history(session_id)
    return {"status": "ok", "message": "Conversation history cleared"}


@app.delete("/api/index/purge")
async def purge_index():
    """Delete ALL vectors from the Pinecone index. Use to clean up duplicates."""
    try:
        index = get_index()
        index.delete(delete_all=True)
        return {"status": "ok", "message": "All vectors deleted from index"}
    except Exception as e:
        logger.error(f"Purge failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
