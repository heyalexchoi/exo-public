"""Utility functions for graph operations."""
import logging
from typing import Dict, List, Callable, Set
from langgraph.config import get_config
from langchain_core.runnables import RunnableConfig
from langchain_core.exceptions import OutputParserException
from langgraph.types import default_retry_on

logger = logging.getLogger(__name__)

def safely_get_config():
    """
    Get the config, or return an empty RunnableConfig if get_config() raises a RuntimeError, such as when invoking outside runnable context.
    """
    try:
        return get_config()
    except RuntimeError:
        return RunnableConfig()


def retry_on(exc: Exception) -> bool:
    """
    Langgraph's default retry on with additions:
    - Retry on OutputParserException
    """
    # should retry on pydantic.ValidationError by default
    if isinstance(exc, OutputParserException):
        return True
    default = default_retry_on(exc=exc)
    return default