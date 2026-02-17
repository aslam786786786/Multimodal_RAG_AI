"""
Web search utility — uses DuckDuckGo to fetch search results
and formats them as context for the LLM.
"""

import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


def search_web(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search the web using DuckDuckGo and return results.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of dicts with 'title', 'url', 'snippet' keys.
    """
    try:
        from duckduckgo_search import DDGS

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })

        logger.info(f"Web search returned {len(results)} results for: {query}")
        return results

    except ImportError:
        logger.error("duckduckgo-search package not installed. Run: pip install duckduckgo-search")
        return []
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return []


def format_search_results(results: List[Dict[str, Any]]) -> str:
    """
    Format search results into a context block for the LLM.

    Args:
        results: List of search result dicts.

    Returns:
        Formatted context string.
    """
    if not results:
        return "No web search results were found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"--- Web Result {i} ---\n"
            f"Title: {r['title']}\n"
            f"URL: {r['url']}\n"
            f"Snippet: {r['snippet']}\n"
        )

    return "\n".join(parts)
