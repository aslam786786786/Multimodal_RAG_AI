"""
Intent classifier — uses the LLM to classify user queries into:
  - general_chat  : greetings, casual conversation, personal questions
  - web_search    : current events, weather, general knowledge, latest news
  - rag_query     : questions about uploaded documents / files
"""

import json
import logging
from typing import Literal

from openai import AzureOpenAI
from config import settings

logger = logging.getLogger(__name__)

IntentType = Literal["general_chat", "web_search", "rag_query"]

CLASSIFIER_PROMPT = """You are an intent classifier. Given a user message, classify it into EXACTLY one of these categories:

1. "general_chat" — Greetings (hi, hello, hey), casual conversation (how are you, what's your name, tell me a joke, thank you, bye), compliments, or any social/personal exchange that does NOT require external information.

2. "web_search" — Questions about current events, real-time data, weather, news, facts about the world, or anything that requires up-to-date information from the internet (e.g., "What is the weather in Tokyo?", "Latest AI news", "Who is the president of France?").

3. "rag_query" — Questions that refer to uploaded documents, files, data, or specific content the user has provided. Keywords like "my document", "the file", "uploaded", "the PDF", or domain-specific technical questions that likely relate to user-uploaded content.

RULES:
- If unsure between web_search and rag_query, prefer rag_query (so the user's documents are checked first).
- Short greetings and social exchanges are ALWAYS general_chat.
- Respond with ONLY a JSON object: {"intent": "<category>"}
- Do NOT include any other text."""

# Module-level client (reuse the same chat client)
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


def classify_intent(query: str) -> IntentType:
    """
    Classify a user query into one of the three intent types.

    Uses a fast LLM call with low token budget for speed.
    Falls back to 'rag_query' on any error.
    """
    # Quick heuristic for obvious greetings (saves an LLM call)
    greeting_patterns = [
        "hi", "hello", "hey", "hii", "hiii", "howdy", "yo",
        "good morning", "good afternoon", "good evening", "good night",
        "how are you", "how r u", "how are u",
        "what's up", "whats up", "sup",
        "thank you", "thanks", "bye", "goodbye", "see you",
        "what is your name", "what's your name", "who are you",
        "tell me a joke", "tell me about yourself",
    ]

    query_lower = query.strip().lower().rstrip("?!.,")
    for pattern in greeting_patterns:
        if query_lower == pattern or query_lower.startswith(pattern + " "):
            logger.info(f"Intent classified via heuristic: general_chat")
            return "general_chat"

    # LLM-based classification for non-obvious queries
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": CLASSIFIER_PROMPT},
                {"role": "user", "content": query},
            ],
            max_completion_tokens=50,
            temperature=0,
        )

        result_text = response.choices[0].message.content.strip()
        logger.info(f"Intent classifier raw response: {result_text}")

        # Parse the JSON response
        parsed = json.loads(result_text)
        intent = parsed.get("intent", "rag_query")

        if intent not in ("general_chat", "web_search", "rag_query"):
            logger.warning(f"Unknown intent '{intent}', falling back to rag_query")
            intent = "rag_query"

        logger.info(f"Intent classified: {intent}")
        return intent

    except Exception as e:
        logger.error(f"Intent classification failed: {e}, defaulting to rag_query")
        return "rag_query"
