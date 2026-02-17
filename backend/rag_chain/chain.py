"""
RAG chain — orchestrates retrieval, prompt construction, and streaming LLM response.
Maintains conversation memory per session.
Now supports three modes: general_chat, web_search, and rag_query via intent classification.
"""

import logging
import json
from typing import List, Dict, Any, Optional, AsyncGenerator
from collections import defaultdict

from openai import AzureOpenAI

from config import settings
from retriever.semantic_retriever import retrieve, RetrievalResult
from prompts.system_prompt import (
    get_system_prompt,
    get_chat_system_prompt,
    get_web_search_system_prompt,
    build_context_block,
)
from intent_classifier import classify_intent
from web_search import search_web, format_search_results

logger = logging.getLogger(__name__)

# In-memory conversation store: session_id → list of messages
_conversation_store: Dict[str, List[Dict[str, str]]] = defaultdict(list)

# Max conversation history to keep (to avoid token overflow)
MAX_HISTORY_TURNS = 10

# Module-level client
_client: AzureOpenAI = None


def _get_client() -> AzureOpenAI:
    """Get or initialize the Azure OpenAI chat client."""
    global _client
    if _client is None:
        _client = AzureOpenAI(
            api_key=settings.azure_openai_chat_api_key,
            api_version=settings.azure_openai_chat_api_version,
            azure_endpoint=settings.azure_openai_chat_endpoint,
        )
    return _client


def get_conversation_history(session_id: str) -> List[Dict[str, str]]:
    """Get conversation history for a session."""
    return _conversation_store[session_id]


def add_to_history(session_id: str, role: str, content: str) -> None:
    """Add a message to the conversation history."""
    _conversation_store[session_id].append({"role": role, "content": content})

    # Trim to max history
    if len(_conversation_store[session_id]) > MAX_HISTORY_TURNS * 2:
        _conversation_store[session_id] = _conversation_store[session_id][
            -(MAX_HISTORY_TURNS * 2) :
        ]


def clear_history(session_id: str) -> None:
    """Clear conversation history for a session."""
    _conversation_store[session_id] = []


# =========================================================================
#  RAG Messages (existing logic, unchanged)
# =========================================================================

def _build_rag_messages(
    query: str,
    retrieved_chunks: List[RetrievalResult],
    session_id: str,
) -> List[Dict[str, str]]:
    """Build the messages array for RAG queries."""
    messages = []

    # System prompt
    messages.append({"role": "system", "content": get_system_prompt()})

    # Add conversation history
    history = get_conversation_history(session_id)
    for msg in history:
        messages.append(msg)

    # Build context from retrieved chunks
    context_block = build_context_block(retrieved_chunks)

    # User message with context
    user_message = f"""## Retrieved Context:
{context_block}

## User Question:
{query}

Please answer based ONLY on the retrieved context above. Cite your sources."""

    messages.append({"role": "user", "content": user_message})

    return messages


# =========================================================================
#  General Chat Messages
# =========================================================================

def _build_chat_messages(
    query: str,
    session_id: str,
) -> List[Dict[str, str]]:
    """Build the messages array for general conversation."""
    messages = [{"role": "system", "content": get_chat_system_prompt()}]

    # Add conversation history
    history = get_conversation_history(session_id)
    for msg in history:
        messages.append(msg)

    messages.append({"role": "user", "content": query})
    return messages


# =========================================================================
#  Web Search Messages
# =========================================================================

def _build_web_search_messages(
    query: str,
    search_results_context: str,
    session_id: str,
) -> List[Dict[str, str]]:
    """Build the messages array for web search queries."""
    messages = [{"role": "system", "content": get_web_search_system_prompt()}]

    # Add conversation history
    history = get_conversation_history(session_id)
    for msg in history:
        messages.append(msg)

    user_message = f"""## Web Search Results:
{search_results_context}

## User Question:
{query}

Please answer based on the web search results above. Include source URLs."""

    messages.append({"role": "user", "content": user_message})
    return messages


# =========================================================================
#  Unified Query (non-streaming)
# =========================================================================

def query_rag(
    query: str,
    session_id: str,
    top_k: Optional[int] = None,
    file_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Smart query — classifies intent, then routes to the right handler.

    Returns:
        Dict with 'answer', 'citations', 'sources', and 'intent'.
    """
    # Classify intent
    intent = classify_intent(query)
    logger.info(f"Query intent: {intent}")

    if intent == "general_chat":
        return _query_general_chat(query, session_id)
    elif intent == "web_search":
        return _query_web_search(query, session_id)
    else:
        return _query_rag_documents(query, session_id, top_k, file_filter)


def _query_general_chat(query: str, session_id: str) -> Dict[str, Any]:
    """Handle general conversation queries."""
    messages = _build_chat_messages(query, session_id)

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        messages=messages,
        max_completion_tokens=1024,
    )

    answer = response.choices[0].message.content

    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    return {
        "answer": answer,
        "citations": [],
        "sources": [],
        "intent": "general_chat",
    }


def _query_web_search(query: str, session_id: str) -> Dict[str, Any]:
    """Handle web search queries."""
    # Fetch web results
    results = search_web(query, max_results=5)
    search_context = format_search_results(results)

    messages = _build_web_search_messages(query, search_context, session_id)

    client = _get_client()
    response = client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        messages=messages,
        max_completion_tokens=2048,
    )

    answer = response.choices[0].message.content

    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    # Build web citations
    web_sources = [
        {
            "file_name": r["title"],
            "page_number": None,
            "modality": "web",
            "score": 1.0,
            "text_preview": r["snippet"][:200],
        }
        for r in results
    ]

    return {
        "answer": answer,
        "citations": [f"🌐 {r['title']} — {r['url']}" for r in results],
        "sources": web_sources,
        "intent": "web_search",
    }


def _query_rag_documents(
    query: str,
    session_id: str,
    top_k: Optional[int] = None,
    file_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Handle RAG document queries (original logic)."""
    # Retrieve relevant chunks
    retrieved = retrieve(query, top_k=top_k, file_filter=file_filter)

    # Build messages
    messages = _build_rag_messages(query, retrieved, session_id)

    # Get completion
    client = _get_client()
    response = client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        messages=messages,
        max_completion_tokens=2048,
    )

    answer = response.choices[0].message.content

    # Save to history
    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    # Build citations
    citations = [chunk.to_citation() for chunk in retrieved]

    return {
        "answer": answer,
        "citations": citations,
        "sources": [
            {
                "file_name": c.file_name,
                "page_number": c.page_number,
                "modality": c.modality,
                "score": round(c.score, 4),
                "text_preview": c.text[:200] + "..." if len(c.text) > 200 else c.text,
            }
            for c in retrieved
        ],
        "intent": "rag_query",
    }


# =========================================================================
#  Unified Streaming
# =========================================================================

def stream_rag(
    query: str,
    session_id: str,
    top_k: Optional[int] = None,
    file_filter: Optional[str] = None,
):
    """
    Smart streaming — classifies intent, then streams the appropriate response.

    Yields:
        Dicts with {type, content} for tokens, citations, intent, and done.
    """
    # Classify intent
    intent = classify_intent(query)
    logger.info(f"Stream intent: {intent}")

    # Emit intent so frontend knows the mode
    yield {"type": "intent", "content": intent}

    if intent == "general_chat":
        yield from _stream_general_chat(query, session_id)
    elif intent == "web_search":
        yield from _stream_web_search(query, session_id)
    else:
        yield from _stream_rag_documents(query, session_id, top_k, file_filter)


def _stream_general_chat(query: str, session_id: str):
    """Stream general conversation response."""
    messages = _build_chat_messages(query, session_id)

    client = _get_client()
    full_response = []

    try:
        stream = client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=messages,
            max_completion_tokens=1024,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response.append(token)
                yield {"type": "token", "content": token}

    except Exception as e:
        logger.error(f"Chat streaming error: {e}")
        yield {"type": "token", "content": f"\n\n⚠️ Error: {str(e)}"}

    # Save to history
    answer = "".join(full_response)
    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    # No citations for general chat
    yield {"type": "citations", "content": [], "sources": []}
    yield {"type": "done"}


def _stream_web_search(query: str, session_id: str):
    """Stream web search response."""
    # Fetch web results first
    results = search_web(query, max_results=5)
    search_context = format_search_results(results)

    messages = _build_web_search_messages(query, search_context, session_id)

    client = _get_client()
    full_response = []

    try:
        stream = client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=messages,
            max_completion_tokens=2048,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response.append(token)
                yield {"type": "token", "content": token}

    except Exception as e:
        logger.error(f"Web search streaming error: {e}")
        yield {"type": "token", "content": f"\n\n⚠️ Error: {str(e)}"}

    # Save to history
    answer = "".join(full_response)
    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    # Web citations
    citations = [f"🌐 {r['title']} — {r['url']}" for r in results]
    web_sources = [
        {
            "file_name": r["title"],
            "page_number": None,
            "modality": "web",
            "score": 1.0,
            "text_preview": r["snippet"][:200],
        }
        for r in results
    ]

    yield {"type": "citations", "content": citations, "sources": web_sources}
    yield {"type": "done"}


def _stream_rag_documents(
    query: str,
    session_id: str,
    top_k: Optional[int] = None,
    file_filter: Optional[str] = None,
):
    """Stream RAG document response (original logic)."""
    # Retrieve relevant chunks
    retrieved = retrieve(query, top_k=top_k, file_filter=file_filter)

    # Build messages
    messages = _build_rag_messages(query, retrieved, session_id)

    # Stream completion
    client = _get_client()
    full_response = []

    try:
        stream = client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=messages,
            max_completion_tokens=2048,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                full_response.append(token)
                yield {"type": "token", "content": token}

    except Exception as e:
        logger.error(f"Streaming error: {e}")
        yield {"type": "token", "content": f"\n\n⚠️ Error during generation: {str(e)}"}

    # Save full response to history
    answer = "".join(full_response)
    add_to_history(session_id, "user", query)
    add_to_history(session_id, "assistant", answer)

    # Yield citations
    citations = [chunk.to_citation() for chunk in retrieved]
    sources = [
        {
            "file_name": c.file_name,
            "page_number": c.page_number,
            "modality": c.modality,
            "score": round(c.score, 4),
            "text_preview": c.text[:200] + "..." if len(c.text) > 200 else c.text,
        }
        for c in retrieved
    ]

    yield {"type": "citations", "content": citations, "sources": sources}
    yield {"type": "done"}
