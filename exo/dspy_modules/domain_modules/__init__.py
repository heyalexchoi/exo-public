"""Domain-specific DSPy modules for different agent routes."""

# Consolidated action modules (NEW)
from .web_search import WebSearchActionModule
from .wikipedia import WikipediaActionModule
from .arxiv import ArxivActionModule
from .code import CodeActionModule
from .thinking import ThinkingActionModule
from .misc import MiscActionModule
from .browser_use import BrowserUseActionModule

__all__ = [
    # Consolidated action modules (NEW)
    "WebSearchActionModule",
    "WikipediaActionModule",
    "ArxivActionModule",
    "CodeActionModule",
    "ThinkingActionModule",
    "MiscActionModule",
    "BrowserUseActionModule",
    
]
