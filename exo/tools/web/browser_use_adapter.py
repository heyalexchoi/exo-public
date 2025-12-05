"""Adapter to provide sync wrappers for browser_use async tools.

This module bridges browser_use's async tool ecosystem with the synchronous
ReAct agent tool execution pattern.

Key Design Decisions:
1. Returns structured dict observations (DSPy renders them)
2. Always includes browser_state['elements'] with interactive indices [1], [2], [3] etc.
   - This is CRITICAL - browser_use tools require indices from the formatted DOM tree
   - Agent must see "[1]<button>", "[2]<input>" to know what indices to use
3. Uses browser_use's llm_representation() for DOM formatting (preserves indices)
4. Returns full extracted_content (not condensed long_term_memory) for agent to handle
5. Maintains independent browser session with own event loop (separate from ChromeBrowser)
"""
import asyncio
import os
import json
import logging
import threading
import tempfile
from typing import Dict, Callable, Any, Optional, List
from pathlib import Path

import httpx
from browser_use import BrowserSession
from browser_use.browser.profile import BrowserProfile
from browser_use.browser.views import BrowserError
from browser_use.tools.service import Tools
from browser_use.filesystem.file_system import FileSystem
from browser_use.agent.views import ActionResult
from pydantic import BaseModel
import dspy
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)
from .cookie_utils import convert_chrome_cookies_to_cdp

# Import for content extraction
import trafilatura
from markdownify import markdownify
from exo.utils.web_utils import clean_html_for_llm
from exo.utils.str_utils import truncate_str
from typing import Literal
from urllib.parse import urljoin
from bs4 import BeautifulSoup, Tag
import diskcache
import psutil

logger = logging.getLogger(__name__)

# Timeout constants for browser operations
BROWSER_SESSION_START_TIMEOUT = 180.0  # Browser launch/init
BROWSER_ACTION_TIMEOUT = 45.0  # Most actions (click, scroll, navigate, etc.)
BROWSER_ACTION_WAIT_TIMEOUT = 10.0  # Wait for page to stabilize after action
BROWSER_STATE_TIMEOUT = 20.0  # Getting DOM state
BROWSER_EXTRACT_TIMEOUT = 15.0  # Page content extraction
BROWSER_CDP_SET_COOKIES_TIMEOUT = 10.0  # Setting cookies via CDP
BROWSER_CDP_SANITY_PING_TIMEOUT = 5.0  # Quick CDP session check after startup
BROWSER_KILL_TIMEOUT = 10.0  # Browser kill timeout
BROWSER_MAX_CONCURRENT_STARTS = 1  # Max browsers starting simultaneously across all threads (reduced to avoid CDP contention)

EXCLUDED_BROWSER_USE_ACTIONS = ['extract_structured_data', 'done', 'write_file', 'replace_file_str', 'read_file']

# Shared semaphore to coordinate browser starts across all threads (dspy.Evaluate uses ThreadPoolExecutor)
_browser_start_semaphore = threading.Semaphore(BROWSER_MAX_CONCURRENT_STARTS)

# Shared disk cache for binary fetches across all processes and threads
_binary_cache = diskcache.Cache("/app/data/.cache/browser_use_adapter/binary_cache", 
                               size_limit=5_000_000_000)  # 5GB limit


class BinaryFetchResult(BaseModel):
    """Binary fetch result with file path (not bytes in memory).
    
    Design: Bytes are written to disk immediately upon fetch to keep memory usage low
    and make caching efficient. Cache stores this model (just metadata + path string).
    Bytes are only loaded from file when actually needed (e.g., dspy.Image.from_file).

    Attributes:
        file_path: Path to binary file on disk
        url_final: Final URL after navigation or request
        status_code: HTTP status code if available
        headers: Response headers
        mime_type: Detected MIME type from Content-Type header
        size_bytes: File size in bytes
    """
    file_path: str
    url_final: str
    status_code: Optional[int] = None
    headers: Dict[str, str] = {}
    mime_type: Optional[str] = None
    size_bytes: Optional[int] = None


def _get_cache_file_path(url: str, mime_type: str, cache_dir: Path) -> Path:
    """Generate content-addressed cache file path.
    
    Uses URL hash for deterministic naming (same URL = same file).
    This enables cache file reuse even after diskcache evicts entries.
    
    Args:
        url: URL being cached
        mime_type: MIME type for extension determination
        cache_dir: Directory for cache files
        
    Returns:
        Path to cache file with appropriate extension
    """
    import hashlib
    
    # Use URL for cache key (URL-based caching, not content-based)
    url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
    
    # Determine extension from mime type for better tooling support
    ext_map = {
        'application/pdf': '.pdf',
        'image/jpeg': '.jpg',
        'image/jpg': '.jpg', 
        'image/png': '.png',
        'image/gif': '.gif',
        'image/webp': '.webp',
        'image/svg+xml': '.svg',
        'audio/mpeg': '.mp3',
        'audio/wav': '.wav',
        'audio/ogg': '.ogg',
        'audio/flac': '.flac',
        'video/mp4': '.mp4',
        'video/webm': '.webm',
        'text/html': '.html',
        'text/plain': '.txt',
        'application/json': '.json',
    }
    
    # Extract base mime type (remove parameters like charset)
    base_mime = mime_type.lower().split(';')[0].strip() if mime_type else ''
    extension = ext_map.get(base_mime, '.bin')
    
    return cache_dir / f"{url_hash}{extension}"


ProcessingMode = Literal[
    "content_markdown",  # extracted main content as markdown (trafilatura)
    "clean_markdown",    # cleaned HTML (scripts/styles/iframes removed) converted to markdown
    "clean_html",        # cleaned HTML (scripts/styles/iframes removed)
    "raw_html",          # unmodified HTML from the browser
]

# Schema for extract_page_content tool (shared between placeholder and actual tool)
EXTRACT_PAGE_CONTENT_SCHEMA = {
    "name": "extract_page_content",
    "desc": "Extract content from current browser page",
    "args": {
        "processing": {
            "type": "string",
            "enum": ["content_markdown", "clean_markdown", "clean_html", "raw_html"],
            "default": "content_markdown",
            "description": "Processing mode: content_markdown (main content only), clean_markdown (full page), clean_html, or raw_html"
        },
        "include_metadata": {
            "type": "boolean", 
            "default": True,
            "description": "Extract metadata (og tags, description, author, etc.)"
        }
    },
    "arg_types": {
        "processing": ProcessingMode,
        "include_metadata": bool
    }
}


class MetadataInfo(BaseModel):
    """Metadata extracted from HTML head."""
    title: Optional[str] = None
    description: Optional[str] = None
    keywords: Optional[str] = None
    canonical: Optional[str] = None
    og_title: Optional[str] = None
    og_description: Optional[str] = None
    og_url: Optional[str] = None
    og_type: Optional[str] = None
    og_image: Optional[str] = None
    article_published_time: Optional[str] = None
    article_modified_time: Optional[str] = None
    author: Optional[str] = None


class PageContentResult(BaseModel):
    """Result from extract_page_content."""
    url: str
    content: str
    content_format: Literal["markdown", "html", "raw_html"]
    metadata: Optional[MetadataInfo] = None


class BrowserUseAdapter:
    """Adapter providing sync wrappers for browser_use async tools.
    
    Creates a dedicated event loop and browser session for browser_use tools,
    completely independent of ChromeBrowser. Loads cookies from file and provides
    temp directory for file operations accessible to code_execute.
    """
    
    @staticmethod
    def create_placeholder_browser_tools() -> Dict[str, dspy.Tool]:
        """Create placeholder dspy.Tool objects with correct schemas but no-op functions.
        
        These tools have full dspy.Tool functionality for validation/optimization,
        but raise errors if invoked. At runtime, their .func attributes are swapped
        with real implementations in TaskAgentModule.forward().
        
        Returns:
            Dict mapping tool names to dspy.Tool objects with placeholder functions
        """
        from browser_use.tools.service import Tools
        
        bu_tools = Tools(exclude_actions=EXCLUDED_BROWSER_USE_ACTIONS)
        placeholder_tools = {}
        
        for action_name in bu_tools.registry.registry.actions.keys():
            action = bu_tools.registry.registry.actions[action_name]
            
            # Create no-op function that raises if called (use closure to capture action_name)
            def placeholder_function(action_name=action_name, **kwargs):
                raise RuntimeError(
                    f"Placeholder browser_use tool '{action_name}' called. "
                    f"Real implementation should be injected at runtime via .func attribute."
                )
            
            # Extract schema from Pydantic param_model
            param_schema = action.param_model.model_json_schema()
            args_schema = param_schema.get('properties', {})
            arg_types = {
                field_name: field_info.annotation
                for field_name, field_info in action.param_model.model_fields.items()
            }
            
            # Create real dspy.Tool with placeholder func
            placeholder_tools[action_name] = dspy.Tool(
                placeholder_function,
                name=action_name,
                desc=action.description,
                args=args_schema,
                arg_types=arg_types
            )
            logger.debug(f"Created placeholder dspy.Tool for browser_use action: {action_name}")
                
        placeholder_tools['extract_page_content'] = dspy.Tool(
            placeholder_function,
            name=EXTRACT_PAGE_CONTENT_SCHEMA["name"],
            desc=EXTRACT_PAGE_CONTENT_SCHEMA["desc"],
            args=EXTRACT_PAGE_CONTENT_SCHEMA["args"],
            arg_types=EXTRACT_PAGE_CONTENT_SCHEMA["arg_types"]
        )
        logger.info("Created placeholder dspy.Tool for extract_page_content")
        
        logger.info(f"Created {len(placeholder_tools)} placeholder browser_use dspy.Tools")
        return placeholder_tools
    
    def __init__(
        self, 
        agent_id: str,
        temp_dir: str,
        cookie_file: str = "/app/exo/tools/web/cookies.json",
        headless: bool = True,
    ):
        """Initialize browser_use adapter.
        
        Args:
            agent_id: Unique identifier for this agent instance
            cookie_file: Path to cookies.json (Chrome extension format)
            temp_dir: Directory for browser_use file operations
            headless: Run browser in headless mode
        """
        self.agent_id = agent_id
        self.headless = headless
        self.cookie_file = cookie_file
        
        # Create dedicated event loop for browser_use
        self.loop = asyncio.new_event_loop()
        
        # Load browser profile (cookies loaded separately via CDP after browser starts)
        self.profile = self._load_profile(temp_dir=temp_dir)
        
        # Create temp directory and FileSystem
        os.makedirs(temp_dir, exist_ok=True)
        self.temp_dir = temp_dir
        self.file_system = FileSystem(base_dir=temp_dir)
        
        # Initialize browser_use tools (exclude extract_structured_data for now - no LLM, exclude done - handled separately)
        self.bu_tools = Tools(exclude_actions=EXCLUDED_BROWSER_USE_ACTIONS)
        
        # Browser session (lazy init)
        self.browser_session: Optional[BrowserSession] = None
        
        # Download tracking - syncs from browser_session.downloaded_files
        self._last_known_downloads: list[str] = []
        
        logger.info(f"BrowserUseAdapter initialized for agent {agent_id}, temp_dir={temp_dir}")
    
    @staticmethod
    def get_default_browser_config() -> tuple[str, dict[str, str]]:
        """Return default user agent and extra headers for browser context.
        
        Matches ChromeBrowser configuration to appear human-driven.
        
        Returns:
            Tuple of (user_agent, extra_headers_dict)
        """
        user_agent = (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        )
        extra_headers = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Sec-Ch-Ua": '"Google Chrome";v="131", "Not(A:Brand";v="8", "Chromium";v="131"',
            "Sec-Ch-Ua-Mobile": "?0",
            "Sec-Ch-Ua-Platform": '"macOS"',
            "Upgrade-Insecure-Requests": "1",
        }
        return (user_agent, extra_headers)
    
    def _load_profile(self, temp_dir: str) -> BrowserProfile:
        """Create browser profile
        
        Creates a browser profile with:
        - Human-like user agent (Chrome 131 on macOS)
        - Stealth mode via browser_use's built-in anti-detection (disables AutomationControlled, etc.)
        
        Cookies are loaded separately via CDP after browser starts.
        Cookies are exported via: https://chromewebstore.google.com/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc
        
        Args:
            temp_dir: Temporary directory for browser files
            
        Returns:
            BrowserProfile
        """
        user_agent, _extra_headers = self.get_default_browser_config()
        
        return BrowserProfile(
            headless=self.headless,
            user_agent=user_agent,
            downloads_path=temp_dir,
            auto_download_pdfs=True,  # Enable automatic PDF download
            user_data_dir=None,
            keep_alive=True,
        )
    
    async def _load_cookies(self, browser_session: BrowserSession) -> None:
        """Load cookies from file into browser session via CDP.
        
        Note: browser_session.start() must be called before this method.
        The start() method dispatches BrowserStartEvent which initializes the CDP connection.
        
        Args:
            browser_session: Browser session to load cookies into (must be started)
        """
        if not os.path.exists(self.cookie_file):
            logger.warning(f"Cookie file not found: {self.cookie_file}, skipping cookie loading")
            return
        
        try:
            # Load cookies from Chrome extension format
            with open(self.cookie_file) as f:
                chrome_cookies = json.load(f)
            
            # Convert to CDP CookieParam format
            cdp_cookies = convert_chrome_cookies_to_cdp(chrome_cookies)
            
            logger.info(f"Loaded {len(cdp_cookies)} cookies from {self.cookie_file}")
            
            # Set cookies via CDP Storage.setCookies with timeout to prevent infinite hang on bad CDP socket
            # Note: _cdp_set_cookies is typed as list[Cookie] but actually accepts list[CookieParam]
            # (browser_use has the same type: ignore in their code for this reason)
            try:
                await asyncio.wait_for(
                    browser_session._cdp_set_cookies(cdp_cookies),  # type: ignore[arg-type]
                    timeout=BROWSER_CDP_SET_COOKIES_TIMEOUT
                )
                logger.info(f"Successfully set {len(cdp_cookies)} cookies via CDP")
            except asyncio.TimeoutError:
                logger.warning(
                    f"Timeout setting {len(cdp_cookies)} cookies after {BROWSER_CDP_SET_COOKIES_TIMEOUT}s. "
                    f"CDP socket may be in bad state. Continuing without cookies."
                )
            
        except Exception as e:
            logger.error(f"Error loading cookies from {self.cookie_file}: {e}", exc_info=True)
    
    async def _get_browser_session(self) -> BrowserSession:
        """Lazy init browser session with profile and stealth configuration.
        
        Note: browser_use already provides built-in anti-detection by disabling
        'AutomationControlled' and other fingerprinting vectors in its default
        browser args (see CHROME_DISABLED_COMPONENTS in browser_use/browser/profile.py).
        
        Uses threading.Semaphore to limit concurrent browser starts across all threads
        (prevents resource contention when running 10+ parallel evaluations).
        """
        if self.browser_session is None:
            # Acquire semaphore to limit concurrent browser starts (blocks if at limit)
            _browser_start_semaphore.acquire()
            try:
                logger.info(f"Starting browser_use session for agent {self.agent_id}")
                self.browser_session = BrowserSession(browser_profile=self.profile)
                try:
                    await asyncio.wait_for(
                        self.browser_session.start(),
                        timeout=BROWSER_SESSION_START_TIMEOUT
                    )
                    logger.info(f"Browser session started for agent {self.agent_id}")
                    
                    # Load cookies via CDP after browser starts
                    await self._load_cookies(self.browser_session)
                    
                    # CDP sanity ping: ensure CDP session is responsive after startup
                    # This catches bad CDP sockets early (e.g., from concurrent launch contention)
                    # before the first tool call, preventing infinite hangs
                    try:
                        await asyncio.wait_for(
                            self.browser_session.get_or_create_cdp_session(),
                            timeout=BROWSER_CDP_SANITY_PING_TIMEOUT
                        )
                        logger.info(f"CDP sanity ping OK for agent {self.agent_id}")
                    except Exception as e:
                        # CDP socket is bad - restart browser once and retry
                        logger.warning(
                            f"CDP sanity ping failed for agent {self.agent_id}: {e}. "
                            f"Restarting browser once to recover from bad CDP state."
                        )
                        try:
                            await asyncio.wait_for(self.browser_session.kill(), timeout=BROWSER_KILL_TIMEOUT)
                        except asyncio.TimeoutError:
                            logger.warning(f"TIMEOUT: Browser kill timed out during CDP recovery for agent {self.agent_id}")
                        except Exception:
                            pass  # Best effort kill
                        
                        # Restart browser
                        self.browser_session = BrowserSession(browser_profile=self.profile)
                        await asyncio.wait_for(
                            self.browser_session.start(),
                            timeout=BROWSER_SESSION_START_TIMEOUT
                        )
                        logger.info(f"Browser session restarted after CDP failure for agent {self.agent_id}")
                        
                        # Reload cookies
                        await self._load_cookies(self.browser_session)
                        
                        # Final sanity ping (raise if still bad)
                        await asyncio.wait_for(
                            self.browser_session.get_or_create_cdp_session(),
                            timeout=BROWSER_CDP_SANITY_PING_TIMEOUT
                        )
                        logger.info(f"CDP sanity ping OK after restart for agent {self.agent_id}")
                    
                except asyncio.TimeoutError:
                    logger.error(f"TIMEOUT: Browser session start timed out after {BROWSER_SESSION_START_TIMEOUT}s for agent {self.agent_id}")
                    self.browser_session = None
                    raise RuntimeError(f"Browser session failed to start within {BROWSER_SESSION_START_TIMEOUT}s")
            finally:
                # Always release semaphore, even on failure
                _browser_start_semaphore.release()
        return self.browser_session
    
    def _save_screenshot_to_file(self, screenshot_b64: str) -> str:
        """Save base64 screenshot to file and return path.
        
        Args:
            screenshot_b64: Base64-encoded PNG screenshot
            
        Returns:
            Absolute path to saved screenshot file
        """
        import base64
        
        # Create filename using last 5 chars of agent_id
        filename = "screenshot.png"
        filepath = os.path.join(self.temp_dir, filename)
        
        # Decode and write to file
        screenshot_bytes = base64.b64decode(screenshot_b64)
        with open(filepath, 'wb') as f:
            f.write(screenshot_bytes)
        
        return filepath
    
    def _run_async(self, coro, timeout: Optional[float] = None):
        """Run async coroutine on dedicated loop synchronously with optional timeout.
        
        Since each BrowserUseAdapter is owned by a single thread (not shared), we use
        the simpler pattern: set_event_loop + run_until_complete.
        
        Args:
            coro: Async coroutine to execute
            timeout: Optional timeout in seconds
            
        Returns:
            Result of coroutine execution
            
        Raises:
            asyncio.TimeoutError: If timeout is exceeded
        """
        if timeout is not None:
            coro = asyncio.wait_for(coro, timeout=timeout)
        
        return self.loop.run_until_complete(coro)
            
    
    def _build_observation(self, result: ActionResult, browser_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Format ActionResult to structured observation dict for agent.
        
        Returns the FULL extracted_content (not condensed long_term_memory) since
        the agent handles trajectory condensing separately.
        
        browser_use logic:
        - If long_term_memory exists, use it (condensed summary)
        - Else if extracted_content exists (and not include_once), use it (full content)
        - Always include error
        
        For our agent: Always prefer extracted_content (full content) since we handle condensing.
        
        Args:
            result: ActionResult from browser_use tool
            browser_state: Optional browser state dict with formatted DOM
            
        Returns:
            Structured observation dict
        """
        observation = {}
        
        # Always include error if present
        if result.error:
            observation['error'] = result.error
        
        # Always include extracted_content (full content, not summary)
        if result.extracted_content:
            observation['extracted_content'] = result.extracted_content
        elif result.long_term_memory:
            # Fallback to long_term_memory if no extracted_content
            observation['condensed_output'] = result.long_term_memory
        
        # Mark done actions
        if result.is_done:
            observation['done'] = True
            observation['success'] = result.success
        
        # Include browser state with interactive elements - CRITICAL for next actions
        if browser_state:
            observation['browser_state'] = browser_state
            
            # Add PDF guidance if on PDF viewer page
            if browser_state.get('is_pdf_viewer'):
                observation['pdf_guidance'] = (
                    'PDF viewer page detected. The PDF has been automatically downloaded. '
                    'Check available_file_paths for the downloaded PDF file. '
                    'Use read_file or other file tools to process the PDF content.'
                )
        
        # Add available file paths - show ALL downloaded files (not just new ones)
        # Agent sees complete list every time (matches browser_use AgentService behavior)
        if self._last_known_downloads:
            observation['available_file_paths'] = self._last_known_downloads.copy()
        
        return observation
    
    def _create_sync_wrapper(self, action_name: str) -> Callable:
        """Create sync wrapper for a browser_use action.
        
        The wrapper handles:
        - Lazy browser session initialization
        - Parameter injection (browser_session, file_system, llm)
        - Async to sync conversion
        - ActionResult to observation conversion
        - Error handling with timeouts
        
        Args:
            action_name: Name of the browser_use action
            
        Returns:
            Synchronous wrapper function with name and description set
        """
        
        def sync_wrapper(**kwargs):
            """Sync wrapper that executes browser_use action."""
            async def execute():
                # Log action start
                logger.info(f"[BrowserAction] START {action_name} with args: {kwargs}")
                result = None
                try:
                    # Get or create browser session
                    browser_session = await self._get_browser_session()
                    
                    # Create action model dynamically
                    # browser_use uses a union of action models
                    action_model_class = self.bu_tools.registry.create_action_model()
                    
                    # Construct action params: {action_name: {param1: val1, ...}}
                    action_params = {action_name: kwargs}
                    action_model = action_model_class(**action_params)
                    
                    # Execute with injected dependencies and timeout
                    result = await asyncio.wait_for(
                        self.bu_tools.act(
                            action=action_model,
                            browser_session=browser_session,
                            file_system=self.file_system,
                            # available_file_paths=[],  # Empty for now
                        ),
                        timeout=BROWSER_ACTION_TIMEOUT
                    )
                    
                    # Wait for page to stabilize after action (JS execution, rendering, etc)
                    await asyncio.sleep(BROWSER_ACTION_WAIT_TIMEOUT)
                    
                    # Check for new downloads (PDFs may have auto-downloaded during action)
                    await self._check_and_update_downloads()
                    
                    # Get browser state after action
                    browser_state = await self._get_browser_state()
                    if not browser_state:
                        logger.warning(f"[BrowserAction] Failed to get browser state for {action_name}, proceeding without state")
                    
                    # Convert ActionResult to structured observation
                    observation = self._build_observation(result=result, browser_state=browser_state)
                    
                    logger.info(f"[BrowserAction] END {action_name} - success")
                    return observation
                    
                except asyncio.TimeoutError:
                    error_message = f"[BrowserAction] TIMEOUT: {action_name} after {BROWSER_ACTION_TIMEOUT}s with args: {json.dumps(kwargs)}"
                    logger.error(error_message)
                    raise RuntimeError(error_message)
                except Exception as e:
                    logger.exception(f"[BrowserAction] ERROR {action_name}: kwargs={json.dumps(kwargs)} {type(e).__name__}: {e}")
                    raise
            
            # Outer timeout guard: prevent any unanticipated hangs in the entire action flow
            # Total: action (40s) + wait (10s) + state (20s) + margin = 80s
            TOTAL_ACTION_TIMEOUT = BROWSER_ACTION_TIMEOUT + BROWSER_ACTION_WAIT_TIMEOUT + BROWSER_STATE_TIMEOUT + 10.0
            
            # Let exceptions propagate - tool runner handles error formatting
            # Pass timeout to _run_async so wait_for is created AFTER setting event loop
            return self._run_async(execute(), timeout=TOTAL_ACTION_TIMEOUT)
        
        return sync_wrapper
    
    def _create_extract_page_content_tool(self) -> dspy.Tool:
        """Create extract_page_content dspy.Tool with proper schema.
        
        DSPy will auto-extract schema from the bound method signature (self is excluded).
        We only need to override the arg schema to add enum/description metadata.
        
        Returns:
            dspy.Tool for extract_page_content
        """
        # Pass bound method directly - DSPy auto-excludes 'self' from signature
        return dspy.Tool(
            self.extract_page_content,
            args=EXTRACT_PAGE_CONTENT_SCHEMA["args"],
            arg_types=EXTRACT_PAGE_CONTENT_SCHEMA["arg_types"]
        )
    
    def create_sync_tools(self) -> Dict[str, dspy.Tool]:
        """Create dspy.Tool objects for all browser_use tools plus custom tools.
        
        Returns:
            Dictionary mapping tool names to dspy.Tool objects with proper schemas
        """
        tools = {}
        # Add all browser_use native tools (done already excluded in self.bu_tools init)
        # Available actions: search, go_to_url, go_back, wait, click_element_by_index, input_text, 
        # upload_file_to_element, switch_tab, close_tab, scroll, send_keys, scroll_to_text, 
        # get_dropdown_options, select_dropdown_option, write_file, replace_file_str, read_file, execute_js
        for action_name in self.bu_tools.registry.registry.actions.keys():
            # Get action and create wrapper
            action = self.bu_tools.registry.registry.actions[action_name]
            sync_wrapper = self._create_sync_wrapper(action_name)
            
            # Extract schema from Pydantic param_model
            param_schema = action.param_model.model_json_schema()
            args_schema = param_schema.get('properties', {})
            arg_types = {
                field_name: field_info.annotation
                for field_name, field_info in action.param_model.model_fields.items()
            }
            
            # Create dspy.Tool with schema
            tools[action_name] = dspy.Tool(
                sync_wrapper,
                name=action_name,
                desc=action.description,
                args=args_schema,
                arg_types=arg_types
            )
            logger.debug(f"Created dspy.Tool for browser_use action: {action_name}")
        
        # Add custom tools
        tools['extract_page_content'] = self._create_extract_page_content_tool()
        logger.debug(f"Added custom dspy.Tool: extract_page_content")
        
        logger.info(f"Created {len(tools)} browser_use dspy.Tools ({len(tools) - 1} native + 1 custom)")
        return tools
    
    @retry(
        stop=stop_after_attempt(3),  # Try up to 3 times
        wait=wait_exponential(multiplier=1, min=1, max=4),  # 1s, 2s, 4s between attempts
        retry=retry_if_exception_type(asyncio.TimeoutError),  # Only retry on timeout
        before_sleep=before_sleep_log(logger, logging.WARNING),  # Log retry attempts
        reraise=False,  # Don't reraise - we handle by returning None
    )
    async def _check_and_update_downloads(self) -> None:
        """Check for new downloads from browser session and update tracking.
        
        Logs new downloads for visibility, but maintains full list of all downloads
        for inclusion in observations (matching browser_use AgentService behavior).
        """
        try:
            browser_session = await self._get_browser_session()
            current_downloads = browser_session.downloaded_files
            
            # Log only NEW downloads for visibility
            new_downloads = [f for f in current_downloads if f not in self._last_known_downloads]
            if new_downloads:
                logger.info(f"📁 New downloads detected: {len(new_downloads)} files")
                for file_path in new_downloads:
                    logger.info(f"📄 Downloaded: {file_path}")
            
            # Update tracking with complete list
            self._last_known_downloads = current_downloads.copy()
            
        except Exception as e:
            logger.warning(f"Failed to check downloads: {e}")
    
    async def _get_browser_state(self) -> Optional[Dict[str, Any]]:
        """Get browser state with formatted DOM containing interactive element indices.
        
        Retries up to 3 times on timeout with exponential backoff to handle transient
        CDP/DOM issues. Critical for ensuring browser state is included in tool results.
        
        Returns dict with:
        - url: Current page URL
        - title: Page title
        - tabs: List of open tabs
        - scroll_info: Pages above/below viewport
        - elements: Formatted DOM tree with [1], [2], [3] indices (CRITICAL)
        
        The 'elements' field contains browser_use's formatted DOM representation
        which includes interactive element indices that tools require.
        
        Returns:
            Browser state dict or None if all retries fail
        """
        try:
            browser_session = await self._get_browser_session()
            state = await asyncio.wait_for(
                browser_session.get_browser_state_summary(),
                timeout=BROWSER_STATE_TIMEOUT
            )
            
            if not state:
                return None
            
            # Get formatted DOM tree with interactive indices [1], [2], [3] - CRITICAL for agent
            from browser_use.dom.views import DEFAULT_INCLUDE_ATTRIBUTES
            elements_text = state.dom_state.llm_representation(include_attributes=DEFAULT_INCLUDE_ATTRIBUTES)
            
            # Calculate scroll info
            scroll_info = {}
            if state.page_info:
                pi = state.page_info
                pages_above = pi.pixels_above / pi.viewport_height if pi.viewport_height > 0 else 0
                pages_below = pi.pixels_below / pi.viewport_height if pi.viewport_height > 0 else 0
                scroll_info = {
                    'pages_above': pages_above,
                    'pages_below': pages_below,
                }
                
                # Add scroll context to elements text
                if pages_above > 0:
                    elements_text = f"... {pages_above:.1f} pages above - scroll to see more ...\n{elements_text}"
                else:
                    elements_text = f"[Start of page]\n{elements_text}"
                    
                if pages_below > 0:
                    elements_text = f"{elements_text}\n... {pages_below:.1f} pages below - scroll to see more ..."
                else:
                    elements_text = f"{elements_text}\n[End of page]"
            
            return {
                'url': state.url,
                'title': state.title,
                'screenshot': self._save_screenshot_to_file(state.screenshot) if state.screenshot else None,
                'tabs': [{'id': tab.target_id[-4:], 'url': tab.url, 'title': tab.title} 
                         for tab in state.tabs],
                'scroll_info': scroll_info,
                'elements': elements_text,  # Formatted DOM with indices - agent MUST see this
                'is_pdf_viewer': state.is_pdf_viewer,  # Whether current page is a PDF viewer
            }
            
        except asyncio.TimeoutError:
            # Tenacity will retry this automatically
            logger.warning(f"TIMEOUT: getting browser state after {BROWSER_STATE_TIMEOUT}s")
            raise  # Re-raise to trigger tenacity retry
        except Exception as e:
            # Non-timeout errors are not retried - fail fast
            logger.warning(f"Error getting browser state: {e}")
            return None
    
    def get_browser_state(self) -> Optional[Dict[str, Any]]:
        """Sync wrapper for getting browser state.
        
        Timeout: 70s to account for 3 retries @ 20s each plus overhead.
        """
        # Retry decorator can do up to 3 attempts * 20s = 60s, plus margin
        return self._run_async(self._get_browser_state(), timeout=70.0)
    
    async def _fetch_binary(self, url: str, timeout_s: int = 10) -> BinaryFetchResult:
        """Fetch binary resource (PDF, image, audio) using browser context with cookies.
        
        This bypasses captchas by using the browser's cookies and headers.
        Useful for fetching protected resources to send to LLMs.
        
        Args:
            url: URL to fetch
            timeout_s: Timeout in seconds
            
        Returns:
            BinaryFetchResult with body, mime_type, headers, etc.
        """
        browser_session = await self._get_browser_session()
        
        # Get cookies from browser filtered by target URL domain
        # Use Storage.getCookies (more reliable than Network.getCookies which requires domain enabling)
        # and filter manually by domain to avoid sending wrong-domain cookies
        if not browser_session._cdp_client_root:
            raise RuntimeError("Browser CDP client not initialized")
        
        from urllib.parse import urlparse
        parsed_url = urlparse(url)
        target_domain = parsed_url.hostname or ''
        
        cookies_result = await browser_session._cdp_client_root.send.Storage.getCookies(params={})
        cookies_dict = {}
        total_cookies = len(cookies_result['cookies'])
        for c in cookies_result['cookies']:
            cookie_domain = c.get('domain', '').lstrip('.')
            # Match if cookie domain is target domain or a parent domain
            # e.g., cookie for ".example.com" matches "api.example.com"
            if target_domain.endswith(cookie_domain) or cookie_domain == target_domain:
                cookies_dict[c['name']] = c['value']
        
        logger.debug(f"fetch_binary: filtered {len(cookies_dict)}/{total_cookies} cookies for domain {target_domain}")
        
        # Get browser-like headers to avoid detection
        user_agent, extra_headers = self.get_default_browser_config()
        headers = {
            **extra_headers,
            'User-Agent': user_agent,
        }
        
        # Use httpx to fetch with cookies and headers
        async with httpx.AsyncClient(
            cookies=cookies_dict,
            timeout=timeout_s,
            follow_redirects=True,
            headers=headers
        ) as client:
            response = await client.get(url)
        
        # Validate content-type - reject text-like responses
        body = response.content
        resp_headers = dict(response.headers)
        ct = response.headers.get('content-type', '').lower()
        
        # Treat common text types as invalid for binary fetches
        if ct.startswith(('text/', 'application/json', 'application/xml', 'application/xhtml')):
            raise RuntimeError(f"Expected binary content, received text-like content-type: '{ct or 'unknown'}'. url: {url}")

        if not response.is_success or not response.content:
            raise RuntimeError(f"Failed to fetch binary: {response.status_code} {response.text}. url: {url}")
        
        # Write to cache file immediately (keeps bytes out of memory after this)
        cache_dir = Path("/app/data/.cache/browser_use_adapter/binary")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = _get_cache_file_path(url, ct, cache_dir)
        
        # Write to temp file first, then atomic move (prevents corrupt files on failure)
        with tempfile.NamedTemporaryFile(
            delete=False, 
            dir=cache_dir,
            suffix='.tmp'
        ) as tmp:
            tmp.write(body)
            tmp_path = tmp.name
        
        # Atomic move (overwrites if exists from concurrent fetch - harmless)
        os.replace(tmp_path, cache_file)
        
        return BinaryFetchResult(
            file_path=str(cache_file),
            url_final=str(response.url),
            status_code=response.status_code,
            headers=resp_headers,
            mime_type=ct,
            size_bytes=len(body),
        )
    
    def fetch_binary(self, url: str, timeout_s: int = 10) -> BinaryFetchResult:
        """Sync wrapper for fetching binary resources with cookies (bypasses captchas).
        
        Use case: Fetch PDFs, images, audio from protected URLs to send to LLMs.
        The browser's cookies bypass captchas that would block direct requests.
        
        Results are cached (metadata only, not bytes) to avoid repeated downloads.
        Cache stores file path; bytes only loaded from disk when actually needed.
        
        Args:
            url: URL to fetch
            timeout_s: Timeout in seconds
            
        Returns:
            BinaryFetchResult with file_path, mime_type, status_code, headers, size_bytes
        """
        # Check disk cache first (loads metadata only, not bytes)
        cached_result = _binary_cache.get(url)
        
        if cached_result is not None and isinstance(cached_result, BinaryFetchResult):
            # Verify file still exists (handles manual deletion, cleanup scripts)
            if os.path.exists(cached_result.file_path):
                logger.info(f"fetch_binary cache hit for {url} -> {cached_result.file_path}")
                return cached_result
            else:
                logger.warning(f"Cached file missing for {url}: {cached_result.file_path}, re-fetching")
        
        # Fetch from network with margin over httpx timeout for CDP/browser overhead
        # httpx has timeout_s, so outer timeout = timeout_s + 10s margin
        res = self._run_async(self._fetch_binary(url, timeout_s), timeout=timeout_s + 10.0)
        
        # Cache successful result (just metadata + path, ~200 bytes)
        _binary_cache.set(url, res)
        logger.info(f"Cached binary result for {url} -> {res.file_path} ({res.size_bytes} bytes)")
        
        return res
    
    @classmethod
    def clear_binary_cache(cls) -> None:
        """Clear the shared disk cache for binary fetches."""
        try:
            cache_size = _binary_cache.volume()  # Get cache statistics
            _binary_cache.clear()
            logger.info(f"Cleared binary cache (was {cache_size} bytes)")
        except Exception:
            _binary_cache.clear()
            logger.info("Cleared binary cache")
    
    @classmethod
    def clear_binary_cache_entry(cls, url: str) -> bool:
        """Clear a single cache entry for the given URL.
        
        Args:
            url: The URL whose cache entry should be cleared
            
        Returns:
            True if entry was found and deleted, False otherwise
        """
        try:
            if url in _binary_cache:
                del _binary_cache[url]
                logger.info(f"Cleared binary cache entry for {url}")
                return True
            else:
                logger.debug(f"No binary cache entry found for {url}")
                return False
        except Exception as e:
            logger.warning(f"Error clearing binary cache entry for {url}: {e}")
            return False
    
    @staticmethod
    def _extract_metadata_from_html(html: str, base_url: str) -> MetadataInfo:
        """Extract standard and OpenGraph/Twitter-style metadata from HTML head."""
        soup = BeautifulSoup(html, "html.parser")
        md = MetadataInfo()
        
        # Title
        if soup.title and soup.title.string:
            md.title = soup.title.string.strip()
        
        # Canonical
        for link in soup.find_all("link"):
            if not isinstance(link, Tag):
                continue
            rel_val = link.get("rel")
            rel_list = rel_val if isinstance(rel_val, list) else ([rel_val] if rel_val is not None else [])
            rel_list_norm = [str(r).lower() for r in rel_list if r is not None]
            if "canonical" in rel_list_norm:
                href_val = link.get("href")
                if href_val:
                    md.canonical = urljoin(base_url, str(href_val))
                break
        
        # Named meta tags
        for name in ["description", "keywords", "author"]:
            m = soup.find("meta", attrs={"name": name})
            if isinstance(m, Tag):
                content_val = m.get("content")
                if content_val is not None:
                    value = str(content_val).strip()
                    if name == "description":
                        md.description = value
                    elif name == "keywords":
                        md.keywords = value
                    elif name == "author":
                        md.author = value
        
        # OpenGraph/Article
        og_map = {
            "og:title": "og_title",
            "og:description": "og_description",
            "og:url": "og_url",
            "og:type": "og_type",
            "og:image": "og_image",
            "article:published_time": "article_published_time",
            "article:modified_time": "article_modified_time",
            "article:author": "author",
        }
        for prop, out in og_map.items():
            m = soup.find("meta", attrs={"property": prop})
            if isinstance(m, Tag):
                content_val = m.get("content")
                if content_val is not None:
                    value = str(content_val).strip()
                    setattr(md, out, value)
        
        return md
    
    async def _extract_page_content(
        self,
        processing: ProcessingMode = "content_markdown",
        include_metadata: bool = True,
    ) -> PageContentResult:
        """Extract and process content from current browser page.
        
        Full-featured content extractor ported from fetch_webpage with:
        - Multiple processing modes (trafilatura, markdownify, clean HTML, raw HTML)
        - Metadata extraction (og tags, description, author, etc.)
        
        Args:
            processing: Output mode (content_markdown, clean_markdown, clean_html, raw_html)
            include_metadata: Extract metadata (title, og tags, etc.)
            
        Returns:
            PageContentResult with processed content and optional metadata
        """
        browser_session = await self._get_browser_session()
        
        # Get HTML from current page via CDP (same as browser_use's extract_clean_markdown)
        # Ensure CDP session is available before attempting extraction
        try:
            cdp_session = await asyncio.wait_for(
                browser_session.get_or_create_cdp_session(),
                timeout=BROWSER_EXTRACT_TIMEOUT
            )
        except asyncio.TimeoutError:
            raise RuntimeError(f"TIMEOUT: getting CDP session for extraction after {BROWSER_EXTRACT_TIMEOUT}s")
        
        try:
            body_id = await asyncio.wait_for(
                cdp_session.cdp_client.send.DOM.getDocument(session_id=cdp_session.session_id),
                timeout=BROWSER_EXTRACT_TIMEOUT
            )
            page_html_result = await asyncio.wait_for(
                cdp_session.cdp_client.send.DOM.getOuterHTML(
                    params={'backendNodeId': body_id['root']['backendNodeId']}, 
                    session_id=cdp_session.session_id
                ),
                timeout=BROWSER_EXTRACT_TIMEOUT
            )
            html = page_html_result['outerHTML']
            current_url = await browser_session.get_current_page_url()
        except asyncio.TimeoutError:
            raise RuntimeError(f"TIMEOUT: extracting page content after {BROWSER_EXTRACT_TIMEOUT}s")
        except Exception as e:
            raise RuntimeError(f"Couldn't extract page content: {e}")
        
        # Clean HTML (remove scripts, styles, iframes)
        cleaned_html = clean_html_for_llm(html)
        
        # Process content based on mode (ported from fetch_webpage_implementation)
        processed: str
        content_format: str
        if processing == "content_markdown":
            # Extract main content only using trafilatura
            processed = trafilatura.extract(cleaned_html or html, output_format="markdown") or ""
            content_format = "markdown"
            if not processed:
                # Fallback to full page markdown
                processed = markdownify(cleaned_html or html).strip()
                content_format = "markdown"
        elif processing == "clean_markdown":
            # Convert full page to markdown
            processed = markdownify(cleaned_html or html).strip()
            content_format = "markdown"
        elif processing == "clean_html":
            processed = cleaned_html
            content_format = "html"
        elif processing == "raw_html":
            processed = html
            content_format = "raw_html"
        else:
            raise ValueError(f"Unknown processing mode: {processing}")
        
        if not processed:
            raise RuntimeError("The webpage contained no processable content after processing.")
        
        # Truncate to 800k chars (same as original fetch_webpage)
        processed = truncate_str(processed, 800_000)
        
        result = PageContentResult(
            url=current_url,
            content=processed,
            content_format=content_format,  # type: ignore[arg-type]
        )
        
        # Extract metadata if requested
        if include_metadata:
            base_for_parsing = cleaned_html if cleaned_html else html
            result.metadata = self._extract_metadata_from_html(base_for_parsing, base_url=current_url)
        
        return result
    
    def extract_page_content(
        self,
        processing: ProcessingMode = "content_markdown",
        include_metadata: bool = True,
    ) -> PageContentResult:
        """Sync wrapper for extracting content from current browser page.
        
        Works on the CURRENT page. Agent should navigate first with go_to_url.
        
        Full-featured page content extraction with:
        - content_markdown: Extract main content only (trafilatura - removes nav/sidebars/ads)
        - clean_markdown: Convert full page to markdown (includes everything)
        - clean_html: Return cleaned HTML (scripts/styles removed)
        - raw_html: Return unmodified HTML
        
        Plus optional metadata extraction (og tags, description, author, etc.).
        
        Args:
            processing: Output mode (content_markdown, clean_markdown, clean_html, raw_html)
            include_metadata: Extract metadata (title, og tags, etc.)
            
        Returns:
            PageContentResult with content, format, and optional metadata
        """
        # Extract has multiple sequential 15s timeouts, total could be 45s+ for large pages
        # Set outer timeout to 60s to ensure we don't hang indefinitely
        return self._run_async(
            self._extract_page_content(
                processing=processing,
                include_metadata=include_metadata,
            ),
            timeout=60.0
        )
    
    def close(self):
        """Cleanup resources: stop browser and close event loop.
        
        Best-effort cleanup that never blocks:
        1. Extract browser PID for force kill if needed
        2. Kill browser with 10s timeout
        3. Force kill browser process if still running
        4. Cancel pending tasks
        5. Close loop immediately
        """
        browser_pid = None
        
        # Step 1: Extract browser PID before kill attempt
        # browser_session._local_browser_watchdog._subprocess is a psutil.Process
        if self.browser_session is not None:
            try:
                if self.browser_session._local_browser_watchdog and self.browser_session._local_browser_watchdog._subprocess:
                    browser_pid = self.browser_session._local_browser_watchdog._subprocess.pid
                    logger.info(f"Tracked browser PID {browser_pid} for agent {self.agent_id}")
            except Exception as e:
                logger.debug(f"Could not extract browser PID for agent {self.agent_id}: {e}")
        
        # Step 2: Kill browser (best effort, 5s timeout)
        if self.browser_session is not None and not self.loop.is_closed():
            logger.info(f"Stopping browser for agent {self.agent_id}")
            browser_session = self.browser_session
            try:
                async def kill_browser():
                    try:
                        await browser_session.kill()
                        logger.info(f"Browser killed for agent {self.agent_id}")
                    except Exception as e:
                        logger.warning(f"Error during browser kill for agent {self.agent_id}: {e}")
                
                # Use _run_async with timeout to ensure proper loop handling
                self._run_async(kill_browser(), timeout=BROWSER_KILL_TIMEOUT)
            except Exception as e:
                logger.warning(f"Browser cleanup timeout/error for agent {self.agent_id}: {e}")
        
        # Step 3: Force kill browser process if still running
        if browser_pid:
            try:
                if psutil.pid_exists(browser_pid):
                    logger.warning(f"Browser PID {browser_pid} still running, force killing for agent {self.agent_id}")
                    process = psutil.Process(browser_pid)
                    process.kill()  # SIGKILL - immediate termination
                    process.wait(timeout=2)
                    logger.info(f"Force killed browser PID {browser_pid} for agent {self.agent_id}")
                else:
                    logger.debug(f"Browser PID {browser_pid} confirmed terminated for agent {self.agent_id}")
            except psutil.NoSuchProcess:
                logger.debug(f"Browser PID {browser_pid} already terminated for agent {self.agent_id}")
            except Exception as e:
                logger.error(f"Failed to force kill browser PID {browser_pid} for agent {self.agent_id}: {e}")
        
        # Step 4: Cancel pending tasks and close loop immediately
        if self.loop.is_closed():
            logger.info(f"Event loop already closed for agent {self.agent_id}")
            return
        
        try:
            pending = asyncio.all_tasks(self.loop)
            if pending:
                logger.info(f"Cancelling {len(pending)} tasks for agent {self.agent_id}")
                for task in pending:
                    task.cancel()
            
            # Close immediately - don't wait for cancellation to complete
            self.loop.close()
            logger.info(f"Closed event loop for agent {self.agent_id}")
        except Exception as e:
            logger.warning(f"Error closing loop for agent {self.agent_id}: {e}")
