"""Web search tools for retrieving information from the internet."""
import os
import logging
import hashlib
import json
from typing import Dict, Any, List, Optional, cast
from tavily import TavilyClient
from diskcache import Cache

logger = logging.getLogger(__name__)

_tavily_cache = Cache("/app/data/tavily_cache")

# Move client initialization inside function but cache it
_tavily_client = None  # Global variable to cache the client

def get_tavily_client():
    """Get or initialize the Tavily client."""
    global _tavily_client
    if _tavily_client is None:
        _tavily_client = TavilyClient(os.getenv("TAVILY_API_KEY"))
    return _tavily_client

def tavily_web_search(
    query: str, 
    include_answer: Optional[bool] = False, 
    include_domains: Optional[List[str]] = None, 
    exclude_domains: Optional[List[str]] = None, 
    include_images: Optional[bool] = False, 
    max_results: Optional[int] = 5
    ) -> Dict[str, Any]:
    """
        Search the web using Tavily for information on a topic.

    Args:
        query: Search query in natural language
        include_answer: Include AI-generated answer summary (default: false)
        include_domains: Specific domains to search within (optional)
        exclude_domains: Domains to exclude from search (optional)
        include_images: Include image search results (default: false)
        max_results: Maximum number of search results (default: 5)

    Returns:
        Search results with query, results array containing title/url/content/score for each result,
        and optionally answer summary and images array if requested.
        """
    client = get_tavily_client()
    cache = _tavily_cache

    # Build a stable cache key from function parameters
    key_data: Dict[str, Any] = {
        "query": query,
        "include_answer": include_answer,
        "include_domains": include_domains,
        "exclude_domains": exclude_domains,
        "include_images": include_images,
        "max_results": max_results,
    }
    key_str = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
    cache_key = "tavily_search:" + hashlib.sha256(key_str.encode("utf-8")).hexdigest()

    if cache_key in cache:
        logger.info("Tavily cache hit for key %s", cache_key)
        return cast(Dict[str, Any], cache[cache_key])

    logger.info("Tavily cache miss for key %s", cache_key)
    include_images_bool: bool = bool(include_images) if include_images is not None else False
    max_results_int: int = max_results if isinstance(max_results, int) else 5
    result: Dict[str, Any] = client.search(
        query=query,
        include_answer=include_answer,  # type: ignore
        include_domains=include_domains,  # type: ignore
        exclude_domains=exclude_domains,  # type: ignore
        include_raw_content=False,
        include_images=include_images_bool,
        max_results=max_results_int,
    )
    cache[cache_key] = result
    return result

tavily_web_search.short_description = "Search the web."