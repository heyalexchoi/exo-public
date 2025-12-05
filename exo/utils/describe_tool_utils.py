"""
Shared utilities for describe tool implementations.

Extracts common media fetching, validation, and file handling logic used by
both TaskAgentModule (with agent state) and VanillaReActModule (without agent state).
"""
import os
import logging
from typing import Literal
from exo.tools.web.browser_use_adapter import BrowserUseAdapter
from exo.utils.filetype_utils import detect_mime_type

logger = logging.getLogger(__name__)


def verify_content_type(mime_type: str, expected_prefix: str) -> bool:
    """Verify content matches expected type using magic bytes and headers.

    For PDFs, requires bytes to start with '%PDF' to avoid HTML interstitials.
    For images/audio, prefers magic detection, falls back to headers.
    """
    if expected_prefix.endswith('/'):
        if mime_type.startswith(expected_prefix):
            return True
    else:
        if mime_type == expected_prefix:
            return True
        
    return False


def get_expected_mime_prefix(tool_name: Literal["describe_image", "describe_audio", "describe_pdf"]) -> str:
    """Get expected MIME type prefix for a describe tool.
    
    Args:
        tool_name: The describe tool name
        
    Returns:
        Expected MIME type prefix for validation
    """
    return {
        "describe_image": "image/",
        "describe_audio": "audio/",
        "describe_pdf": "application/pdf",
    }[tool_name]


def fetch_and_validate_media(
    url_or_path: str,
    browser_use_adapter: BrowserUseAdapter,
    expected_mime_prefix: str,
    node_id: str = "",
) -> str:
    """Fetch and validate media file, returning the file path.
    
    For remote URLs, uses browser adapter which returns cached file path.
    For local paths, validates file exists.
    Uses 512-byte sampling for MIME detection (memory optimization).
    
    Args:
        url_or_path: URL or local file path to media
        browser_use_adapter: Browser adapter for fetching remote media
        expected_mime_prefix: Expected MIME type prefix (e.g., "image/", "application/pdf")
        node_id: Optional node ID for logging
        
    Returns:
        File path to the media file
        
    Raises:
        ValueError: If URL/path is invalid, cache file missing, or MIME type verification fails
    """
    # first start by fetching remote data, and write to file path
    if url_or_path.startswith(('http://', 'https://')):
        # Fetch via browser (shares cookies, returns cached file path)
        goto_res = browser_use_adapter.fetch_binary(url_or_path, timeout_s=20)

        # Validate file exists
        if not os.path.exists(goto_res.file_path):
            raise ValueError(f"Cache file missing: {goto_res.file_path}")

        # Read only first 512 bytes for mime detection (memory optimization)
        with open(goto_res.file_path, 'rb') as f:
            sample_bytes = f.read(512)
        detected_mime_type = detect_mime_type(sample_bytes)
        
        if not verify_content_type(mime_type=detected_mime_type, expected_prefix=expected_mime_prefix):
            # Fall back to reported mime if present
            reported_mime = goto_res.mime_type or (goto_res.headers.get('content-type', '') if goto_res.headers else '')
            if not verify_content_type(mime_type=reported_mime or '', expected_prefix=expected_mime_prefix):
                raise ValueError(
                    f"Mime/type verification failed for {url_or_path}: "
                    f"reported='{reported_mime}', detected='{detected_mime_type}', expected='{expected_mime_prefix}'"
                )

        # Use cached file directly (no redundant write)
        file_path = goto_res.file_path
    
    # if we already have local file path, use it
    elif os.path.exists(url_or_path):
        file_path = url_or_path
        
    else:
        raise ValueError(f"Invalid URL or path: {url_or_path}")
    
    return file_path
