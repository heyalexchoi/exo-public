"""
Measure token usage and estimate costs for GAIA evaluation runs.

This script fetches traces for a specific agent run, deduplicates them,
and calculates total token usage. It provides cost projections for running
the same workload with different models (Claude Sonnet 4 vs Grok 4 Fast).

CLI Usage:
    python -m gaia.measure_tokens --agent_type vanilla --attempt 1 --kind test
    python -m gaia.measure_tokens --agent_type vanilla --attempt 1 --kind eval
    python -m gaia.measure_tokens --agent_type custom --attempt 1 --kind eval
    python -m gaia.measure_tokens --agent_type exo-unoptimized --attempt 1 --kind test
"""
import argparse
import logging
import sys
import os
import gc
import math
import re
from typing import Dict, List, Any, Optional, TypedDict

# Configure MLflow timeouts BEFORE importing MLflow
os.environ.setdefault('MLFLOW_HTTP_REQUEST_MAX_RETRIES', '3')
os.environ.setdefault('MLFLOW_HTTP_REQUEST_TIMEOUT', '10')

from mlflow.tracking import MlflowClient
import tiktoken
import base64
import io

from exo.utils.mlflow_utils.trace_loader import get_all_task_results_for_eval
from exo.constants.mlflow import EXPERIMENT_NAME
from gaia.prepare_test_submission import deduplicate_task_results

# Binary Classification Constants
MIN_BASE64_LENGTH = 16  # Minimum length to consider as base64 (very permissive)
BASE64_PADDING_MODULO = 4  # Base64 strings must be divisible by 4

# Gemini Media Token Constants
GEMINI_TOKENS_PER_IMAGE_TILE = 258  # Tokens per image tile
GEMINI_TOKENS_PER_AUDIO_SECOND = 32  # Tokens per second of audio
GEMINI_IMAGE_TILE_SIZE = 768  # Pixels per tile dimension
GEMINI_SMALL_IMAGE_THRESHOLD = 384  # Below this, image is one tile
AUDIO_BYTES_PER_SECOND = 15 * 1024  # Estimated bytes per second (~15 KB/s)

# Token Counting Fallback
FALLBACK_CHARS_PER_TOKEN = 4  # Rough estimate when tiktoken fails

# Pricing Constants (USD per 1M tokens)
# Sources:
# - Claude Sonnet 4.5: https://www.claude.com/pricing#api
#   Base tier (≤ 200K tokens): $3 input / $15 output
#   High tier (> 200K tokens): $6 input / $22.50 output
# - Grok 4 Fast: OpenRouter pricing
#   Base tier (≤ 128K tokens): $0.20 input / $0.50 output
#   High tier (> 128K tokens): $0.40 input / $1.00 output
PRICING_REGISTRY = {
    "claude-sonnet-4": {
        "input_base": 3.00,      # ≤ 200K tokens
        "output_base": 15.00,    # ≤ 200K tokens
        "input_high": 6.00,      # > 200K tokens
        "output_high": 22.50,    # > 200K tokens
        "threshold": 200_000     # Token threshold for tier change
    },
    "grok-4-fast": {
        "input_base": 0.20,      # ≤ 128K tokens
        "output_base": 0.50,     # ≤ 128K tokens
        "input_high": 0.40,      # > 128K tokens
        "output_high": 1.00,     # > 128K tokens
        "threshold": 128_000     # Token threshold for tier change
    },
    "gemini-2.5-flash": {
        "input_base": 0.30,
        "output_base": 2.5,
        "input_audio": 1.0,
    },
}

logger = logging.getLogger(__name__)


class TraceMetrics(TypedDict):
    """Token usage and cost metrics from analyzing a trace."""
    input_tokens: int
    output_tokens: int
    image_tokens: int
    audio_tokens: int
    llm_calls: int
    grok_cost: float
    claude_cost: float
    media_cost: float


BASE64_BLOB_PATTERN = re.compile(r'^[A-Za-z0-9+/=\s]+$')
DATA_URI_PATTERN = re.compile(
    r'^data:(?P<mime>[-\w.+/]+);base64,(?P<data>[A-Za-z0-9+/=\s]+)$',
    re.IGNORECASE
)
PDF_MAGIC = b'%PDF'
IMAGE_PLACEHOLDER = "[Image payload omitted]"
AUDIO_PLACEHOLDER = "[Audio payload omitted]"
PDF_PLACEHOLDER = "[PDF document omitted]"


def _extract_base64_payload(value: str) -> Optional[str]:
    """
    Normalize potential base64 strings and strip data URI prefixes.
    
    Returns the cleaned payload if the string appears to be base64, otherwise None.
    """
    trimmed = value.strip()
    if not trimmed:
        return None
    
    if trimmed.startswith("data:"):
        header, _, payload = trimmed.partition(",")
        if ";base64" not in header:
            return None
        trimmed = payload.strip()
    
    if len(trimmed) < MIN_BASE64_LENGTH or len(trimmed) % BASE64_PADDING_MODULO != 0:
        return None
    if not BASE64_BLOB_PATTERN.fullmatch(trimmed):
        return None
    return trimmed


def _parse_data_uri(value: str) -> Optional[tuple[str, bytes]]:
    """Decode a data URI into (mime_type, bytes)."""
    match = DATA_URI_PATTERN.match(value.strip())
    if not match:
        return None
    try:
        blob = base64.b64decode(match.group("data"), validate=True)
        return match.group("mime").lower(), blob
    except Exception:
        return None


def _decode_base64_blob(value: str) -> tuple[Optional[bytes], Optional[str]]:
    """
    Attempt to decode a base64 string or data URI.
    
    Returns:
        (blob, mime_hint)
    """
    parsed = _parse_data_uri(value)
    if parsed:
        mime, blob = parsed
        return blob, mime
    
    payload = _extract_base64_payload(value)
    if payload is None:
        return None, None
    try:
        return base64.b64decode(payload, validate=True), None
    except Exception:
        return None, None


def _decode_audio_data_field(value: Any) -> Optional[bytes]:
    """Decode base64 audio data from DSPy Audio serialization."""
    if not isinstance(value, str):
        return None
    
    parsed = _parse_data_uri(value)
    if parsed:
        _, blob = parsed
        return blob
    
    compact = "".join(value.split())
    if not compact:
        return None
    try:
        return base64.b64decode(compact, validate=False)
    except Exception:
        return None


def _classify_binary_blob(data: bytes, mime_hint: Optional[str] = None) -> str:
    """
    Roughly classify binary payloads into image/audio/pdf buckets.
    
    Returns: "image", "audio", "pdf", or "unknown".
    """
    if mime_hint:
        mime = mime_hint.lower()
        if mime.startswith("image/"):
            return "image"
        if mime.startswith("audio/"):
            return "audio"
        if mime == "application/pdf":
            return "pdf"
    
    if not data:
        logger.warning("binary data could not be classified")
        return "unknown"
    
    if data.startswith(PDF_MAGIC):
        return "pdf"
    
    # Image signatures
    if (
        data[:3] == b'\xff\xd8\xff'  # JPEG
        or data[:8] == b'\x89PNG\r\n\x1a\n'  # PNG
        or data[:6] in (b'GIF87a', b'GIF89a')  # GIF
        or data[:2] == b'BM'  # BMP
        or data[:4] == b'\x00\x00\x01\x00'  # ICO
    ):
        return "image"
    
    # Audio signatures
    if (
        data[:4] == b'RIFF' and data[8:12] == b'WAVE'  # WAV
        or data[:4] == b'OggS'  # OGG/OPUS
        or data[:4] == b'fLaC'  # FLAC
        or data[:3] == b'ID3'  # MP3 with ID3 header
        or (len(data) > 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)  # MP3 frame
        or data[:4] == b'MThd'  # MIDI
    ):
        return "audio"
    
    return "unknown"


def setup_logging() -> None:
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def get_encoding() -> tiktoken.Encoding:
    """Get the tiktoken encoding for token counting."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return tiktoken.get_encoding("gpt2")


def _extract_from_message_content_item(
    item: Dict[str, Any],
    text_parts: List[str],
    images: List[bytes],
    audio_segments: List[bytes],
    is_gemini: bool
) -> None:
    """
    Extract content from a single message content item.
    
    Handles DSPy/OpenAI format content items:
    - {"type": "text", "text": "..."}
    - {"type": "image_url", "image_url": {"url": "data:..."}}
    - {"type": "input_audio", "input_audio": {"data": "...", "format": "..."}}
    """
    item_type = item.get("type")
    
    if item_type == "text":
        # Text content
        text = item.get("text", "")
        if text:
            text_parts.append(text)
        elif "text" not in item:
            logger.warning(f"Content item with type='text' missing 'text' field: {item.keys()}")
    
    elif item_type == "image_url":
        # Image content
        image_url_obj = item.get("image_url")
        if isinstance(image_url_obj, dict):
            url = image_url_obj.get("url", "")
            if url:
                decoded_blob, mime_hint = _decode_base64_blob(url)
                if decoded_blob is not None:
                    _handle_binary_blob(decoded_blob, mime_hint, None, text_parts, images, audio_segments, is_gemini)
                else:
                    logger.warning(f"Failed to decode image_url data (length={len(url)})")
            else:
                logger.warning(f"Content item with type='image_url' has empty url")
        else:
            logger.warning(f"Content item with type='image_url' has invalid image_url field: {type(image_url_obj)}")
    
    elif item_type == "input_audio":
        # Audio content
        input_audio_obj = item.get("input_audio")
        if isinstance(input_audio_obj, dict):
            data = input_audio_obj.get("data", "")
            if data:
                audio_blob = _decode_audio_data_field(data)
                if audio_blob is not None:
                    if is_gemini:
                        audio_segments.append(audio_blob)
                    else:
                        text_parts.append(AUDIO_PLACEHOLDER)
                else:
                    logger.warning(f"Failed to decode input_audio data (length={len(data)})")
            else:
                logger.warning(f"Content item with type='input_audio' has empty data")
        else:
            logger.warning(f"Content item with type='input_audio' has invalid input_audio field: {type(input_audio_obj)}")
    
    elif item_type is not None:
        # Unknown content type
        logger.warning(f"Unknown content item type: '{item_type}' (keys: {list(item.keys())})")
    else:
        # No type field - unexpected structure
        logger.warning(f"Content item missing 'type' field (keys: {list(item.keys())})")


def _extract_from_messages(
    messages: List[Dict[str, Any]],
    text_parts: List[str],
    images: List[bytes],
    audio_segments: List[bytes],
    is_gemini: bool
) -> None:
    """
    Extract content from a list of messages (DSPy/OpenAI format).
    
    Expected format:
    [
        {"role": "user", "content": "text" | [{"type": "text", "text": "..."}, ...]},
        {"role": "assistant", "content": "text"},
        ...
    ]
    """
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            logger.warning(f"Message at index {idx} is not a dict: {type(msg)}")
            continue
        
        # Validate message structure
        if "role" not in msg:
            logger.warning(f"Message at index {idx} missing 'role' field (keys: {list(msg.keys())})")
        
        content = msg.get("content")
        if content is None:
            # Empty content is valid (e.g., function calls)
            continue
        
        # Handle string content
        if isinstance(content, str):
            text_parts.append(content)
        
        # Handle list of content items (multimodal)
        elif isinstance(content, list):
            for item_idx, item in enumerate(content):
                if isinstance(item, dict):
                    _extract_from_message_content_item(item, text_parts, images, audio_segments, is_gemini)
                elif isinstance(item, str):
                    text_parts.append(item)
                else:
                    logger.warning(
                        f"Message {idx} content item {item_idx} has unexpected type: {type(item)}"
                    )
        else:
            logger.warning(
                f"Message {idx} has unexpected content type: {type(content)} "
                f"(expected str or list)"
            )


def _handle_binary_blob(
    blob: bytes,
    mime_hint: Optional[str],
    fallback_text: Optional[str],
    text_parts: List[str],
    images: List[bytes],
    audio_segments: List[bytes],
    is_gemini: bool
) -> None:
    """
    Process binary blob and add to appropriate collection.
    
    Args:
        blob: Binary data to classify and process.
        mime_hint: Optional MIME type hint.
        fallback_text: Text to use if blob cannot be classified.
        text_parts: List to append text placeholders/fallback to.
        images: List to append image bytes to (Gemini only).
        audio_segments: List to append audio bytes to (Gemini only).
        is_gemini: Whether this is for a Gemini model (affects media handling).
    """
    binary_kind = _classify_binary_blob(blob, mime_hint)
    if binary_kind == "image":
        if is_gemini:
            images.append(blob)
        else:
            text_parts.append(IMAGE_PLACEHOLDER)
    elif binary_kind == "audio":
        if is_gemini:
            audio_segments.append(blob)
        else:
            text_parts.append(AUDIO_PLACEHOLDER)
    elif binary_kind == "pdf":
        text_parts.append(PDF_PLACEHOLDER)
    elif fallback_text is not None:
        text_parts.append(fallback_text)


def extract_content(value: Any, model: str = "unknown") -> tuple[List[str], List[bytes], List[bytes]]:
    """
    Extract text, images, and audio from DSPy span inputs/outputs.
    
    Handles the known DSPy/MLflow span structure:
    - Inputs: typically {"messages": [...]} or similar dict with message lists
    - Outputs: typically {"choices": [{"message": {"content": "..."}}]} or list of strings
    
    Args:
        value: Span inputs or outputs dict/list.
        model: Model name (determines media handling for Gemini models).
        
    Returns:
        Tuple of (text_parts, images, audio_segments).
    """
    text_parts: List[str] = []
    images: List[bytes] = []
    audio_segments: List[bytes] = []
    
    is_gemini = 'gemini' in model.lower()
    
    # Track if we successfully parsed the structure
    parsed_known_structure = False
    
    # Handle dict (typical for inputs)
    if isinstance(value, dict):
        # Check for messages key (DSPy LM inputs)
        messages = value.get("messages")
        if isinstance(messages, list):
            _extract_from_messages(messages, text_parts, images, audio_segments, is_gemini)
            parsed_known_structure = True
        else:
            # Fallback: check all dict values for message-like structures
            found_messages = False
            for key, v in value.items():
                if isinstance(v, list):
                    # Try to parse as messages
                    if v and isinstance(v[0], dict) and "role" in v[0]:
                        logger.info(f"Found messages list under key '{key}' (not standard 'messages' key)")
                        _extract_from_messages(v, text_parts, images, audio_segments, is_gemini)
                        found_messages = True
                        parsed_known_structure = True
                    else:
                        # Generic list of strings
                        for item in v:
                            if isinstance(item, str):
                                text_parts.append(item)
                elif isinstance(v, str):
                    text_parts.append(v)
            
            if not found_messages and value:
                logger.warning(
                    f"Dict input does not contain 'messages' key or recognizable message list. "
                    f"Keys: {list(value.keys())}. Extracted {len(text_parts)} text parts via fallback."
                )
    
    # Handle list (typical for outputs or alternative input format)
    elif isinstance(value, list):
        # Check if it looks like a messages list
        if value and isinstance(value[0], dict) and "role" in value[0]:
            _extract_from_messages(value, text_parts, images, audio_segments, is_gemini)
            parsed_known_structure = True
        else:
            # Generic list of strings/dicts
            found_output_format = False
            for item in value:
                if isinstance(item, str):
                    text_parts.append(item)
                    parsed_known_structure = True
                elif isinstance(item, dict):
                    # Check for OpenAI response format
                    if "message" in item:
                        msg = item["message"]
                        if isinstance(msg, dict):
                            content = msg.get("content")
                            if isinstance(content, str):
                                text_parts.append(content)
                                found_output_format = True
                                parsed_known_structure = True
                            else:
                                logger.warning(
                                    f"Output item has 'message' but content is not string: {type(content)}"
                                )
                    else:
                        logger.warning(
                            f"List item is dict but doesn't match known patterns. Keys: {list(item.keys())}"
                        )
            
            if not found_output_format and not text_parts and value:
                logger.warning(
                    f"List output does not match known format (messages or OpenAI response). "
                    f"First item type: {type(value[0])}, keys: {list(value[0].keys()) if isinstance(value[0], dict) else 'N/A'}"
                )
    
    # Handle string
    elif isinstance(value, str):
        text_parts.append(value)
        parsed_known_structure = True
    
    # Handle other types
    elif value is not None:
        logger.warning(
            f"Unexpected span data type: {type(value)}. Converting to string as fallback."
        )
        text_parts.append(str(value))
    
    # Final validation: warn if we got nothing from non-empty input
    if not parsed_known_structure and value:
        logger.warning(
            f"Failed to parse span data into known structure. "
            f"Type: {type(value)}, extracted {len(text_parts)} text, {len(images)} images, {len(audio_segments)} audio, value: {value}"
        )
    
    return text_parts, images, audio_segments


def measure_images_tokens(images: List[bytes]) -> int:
    """Calculate Gemini token count for images based on tile count."""
    from PIL import Image
    total_tokens = 0
    for img_data in images:
        try:
            img = Image.open(io.BytesIO(img_data))
            w, h = img.size
            if w <= GEMINI_SMALL_IMAGE_THRESHOLD and h <= GEMINI_SMALL_IMAGE_THRESHOLD:
                total_tokens += GEMINI_TOKENS_PER_IMAGE_TILE
            else:
                tile_cols = (w + GEMINI_IMAGE_TILE_SIZE - 1) // GEMINI_IMAGE_TILE_SIZE
                tile_rows = (h + GEMINI_IMAGE_TILE_SIZE - 1) // GEMINI_IMAGE_TILE_SIZE
                tiles = tile_cols * tile_rows
                total_tokens += tiles * GEMINI_TOKENS_PER_IMAGE_TILE
            logger.debug(f"Image {w}x{h} -> {total_tokens} tokens")
        except Exception as e:
            logger.warning(f"Error measuring image: {e}. using default of 258 tokens")
            total_tokens += GEMINI_TOKENS_PER_IMAGE_TILE
    return total_tokens


def measure_audio_tokens(audio_segments: List[bytes]) -> int:
    """Calculate Gemini token count for audio (32 tokens per second)."""
    total_tokens = 0
    for audio_data in audio_segments:
        if not audio_data:
            continue
        # Estimate duration from size and round up to match billing
        duration = len(audio_data) / AUDIO_BYTES_PER_SECOND
        tokens = max(1, math.ceil(duration * GEMINI_TOKENS_PER_AUDIO_SECOND))
        total_tokens += tokens
        logger.debug(f"Audio {len(audio_data)} bytes -> ~{duration:.1f}s -> {tokens} tokens")
    return total_tokens


def calculate_gemini_media_cost(image_tokens: int, audio_tokens: int) -> float:
    """Calculate cost for media tokens using Gemini pricing."""
    pricing = PRICING_REGISTRY.get("gemini-2.5-flash")
    if not pricing:
        return 0.0
        
    image_cost = (image_tokens / 1_000_000) * pricing["input_base"]
    audio_cost = (audio_tokens / 1_000_000) * pricing["input_audio"]
    return image_cost + audio_cost


def count_tokens(text: str, encoding: tiktoken.Encoding) -> int:
    """Count tokens in text using the provided encoding."""
    if not text:
        return 0
    try:
        return len(encoding.encode(text))
    except Exception as e:
        logger.warning(f"Error counting tokens: {e}")
        # Fallback: rough estimate
        return len(text) // FALLBACK_CHARS_PER_TOKEN


def calculate_cost_for_model(model_key: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate cost for a given token usage based on model pricing.
    
    Handles tiered pricing where the input token count determines the tier
    for BOTH input and output tokens.
    
    Args:
        model_key: Model key from PRICING_REGISTRY (e.g., "claude-sonnet-4", "grok-4-fast").
        input_tokens: Number of input tokens.
        output_tokens: Number of output tokens.
        
    Returns:
        Total cost in USD.
    """
    pricing = PRICING_REGISTRY[model_key]
    
    # Check if this model has tiered pricing
    if "threshold" in pricing:
        threshold = pricing["threshold"]
        
        # Tier is determined by INPUT tokens only
        is_high_tier = input_tokens > threshold
        
        if is_high_tier:
            input_rate = pricing["input_high"]
            output_rate = pricing["output_high"]
        else:
            input_rate = pricing["input_base"]
            output_rate = pricing["output_base"]
            
        input_cost = (input_tokens / 1_000_000) * input_rate
        output_cost = (output_tokens / 1_000_000) * output_rate
        
        return input_cost + output_cost
    
    # Fallback for models without tiered pricing
    input_cost = (input_tokens / 1_000_000) * pricing.get("input", pricing.get("input_base", 0))
    output_cost = (output_tokens / 1_000_000) * pricing.get("output", pricing.get("output_base", 0))
    
    return input_cost + output_cost

def analyze_trace(trace_id: str, client: MlflowClient, encoding: tiktoken.Encoding) -> TraceMetrics:
    """
    Fetch full trace and analyze token usage for LLM spans.
    
    Calculates costs per LLM call (important for tiered pricing).
    
    Args:
        trace_id: MLflow trace request ID.
        client: MLflow client instance.
        encoding: Tiktoken encoding for token counting.
        
    Returns:
        TraceMetrics with input_tokens, output_tokens, llm_calls, and per-model costs.
    """
    empty_result: TraceMetrics = {
        "input_tokens": 0,
        "output_tokens": 0,
        "image_tokens": 0,
        "audio_tokens": 0,
        "llm_calls": 0,
        "grok_cost": 0.0,
        "claude_cost": 0.0,
        "media_cost": 0.0
    }
    trace = None  # Initialize to prevent UnboundLocalError in finally block
    try:
        # Fetch full trace with spans
        logger.debug(f"Fetching trace {trace_id}...")
        trace = client.get_trace(trace_id)
        if not trace:
            logger.warning(
                "Trace %s could not be fetched or is empty; cannot analyze tokens. "
                "This likely indicates an MLflow tracing or connectivity issue.",
                trace_id,
            )
            return empty_result

        trace_data = getattr(trace, "data", None)
        spans = getattr(trace_data, "spans", None) if trace_data is not None else None
        if not trace_data or not spans:
            logger.warning(
                "Trace %s has no data or spans; cannot analyze tokens. "
                "This likely indicates a change in the MLflow trace schema or span structure.",
                trace_id,
            )
            return empty_result

        total_input = 0
        total_output = 0
        total_image = 0
        total_audio = 0
        llm_calls = 0
        total_grok_cost = 0.0
        total_claude_cost = 0.0
        total_media_cost = 0.0

        # Iterate through all spans to find LLM calls
        for idx, span in enumerate(trace.data.spans):
            
            if "LM.__call__" in span.name:
                logger.debug(f"Processing span {idx} of {len(trace.data.spans)}")
                llm_calls += 1
                
                # Extract inputs and outputs
                inputs = span.inputs or {}
                outputs = span.outputs or {}
                
                # Determine model from span attributes FIRST
                attributes = getattr(span, 'attributes', None) or {}
                model = (
                    attributes.get("model") or 
                    attributes.get("lm_model") or 
                    attributes.get("mlflow.spanModel") or
                    "unknown"
                )
                
                logger.debug("Extracting content from inputs")
                # Extract content
                in_texts, in_imgs, in_auds = extract_content(inputs, model)
                out_texts, out_imgs, out_auds = extract_content(outputs, model) # Usually text only

                # Measure tokens
                logger.debug("Counting tokens")
                in_text_tokens = count_tokens("\n".join(in_texts), encoding)
                out_text_tokens = count_tokens("\n".join(out_texts), encoding)
                
                in_img_tokens = measure_images_tokens(in_imgs)
                in_aud_tokens = measure_audio_tokens(in_auds)
                
                # Note: assuming output is always text, but if we had output media we'd price it at output_base
                
                # Calculate Costs
                logger.debug("Calculating costs")
                
                # 1. Gemini Media Cost (Actual)
                # Media tokens priced according to Gemini rates
                media_cost = calculate_gemini_media_cost(in_img_tokens, in_aud_tokens)
                
                # 2. Text Costs (Tiered)
                # Grok text cost
                grok_text_cost = calculate_cost_for_model("grok-4-fast", in_text_tokens, out_text_tokens)
                # Claude text cost
                claude_text_cost = calculate_cost_for_model("claude-sonnet-4", in_text_tokens, out_text_tokens)

                total_input += in_text_tokens
                total_output += out_text_tokens
                total_image += in_img_tokens
                total_audio += in_aud_tokens
                
                total_media_cost += media_cost
                total_grok_cost += (grok_text_cost + media_cost)
                total_claude_cost += (claude_text_cost + media_cost)

                logger.info(
                    f"Trace {trace_id} | span id: {span.span_id} | Model: {model} | "
                    f"\nText In: {in_text_tokens:,} | Img in: {in_img_tokens} | Aud in: {in_aud_tokens} | \nText out: {out_text_tokens} | \ngrok cost: {grok_text_cost:.6f} | claude cost: {claude_text_cost:.6f} | gemini media cost: {media_cost:.6f} |"
                    f"\nGrok + Media cost: ${grok_text_cost + media_cost:.6f}"
                )

        # If we never saw any LM spans, warn so schema / naming changes are surfaced.
        if llm_calls == 0:
            logger.warning(
                "Trace %s contained %d spans but no 'LM.__call__' spans. "
                "This likely indicates a change in span naming or instrumentation.",
                trace_id,
                len(trace.data.spans),
            )

        return {
            "input_tokens": total_input,
            "output_tokens": total_output,
            "image_tokens": total_image,
            "audio_tokens": total_audio,
            "llm_calls": llm_calls,
            "grok_cost": total_grok_cost,
            "claude_cost": total_claude_cost,
            "media_cost": total_media_cost
        }

    except Exception as e:
        logger.error(f"Error analyzing trace {trace_id}: {e}", exc_info=True)
        return empty_result
    finally:
        # Clean up large trace object to free memory
        if trace:
            del trace
            gc.collect()

def main():
    """Main entry point for the token measurement script."""
    parser = argparse.ArgumentParser(
        description="Measure token usage and cost for GAIA evaluation runs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m gaia.measure_tokens --agent_type vanilla --attempt 1 --kind eval
  python -m gaia.measure_tokens --agent_type exo-default --attempt 1 --kind test
  python -m gaia.measure_tokens --agent_type exo-distilled --attempt 2 --kind eval --run_ids run1 run2
        """
    )
    parser.add_argument(
        "--agent_type",
        type=str,
        required=True,
        choices=["custom", "exo-default", "exo-unoptimized", "exo-distilled", "vanilla"],
        help="Agent type to analyze"
    )
    parser.add_argument(
        "--attempt",
        type=int,
        required=True,
        help="Attempt number"
    )
    parser.add_argument(
        "--kind",
        type=str,
        default="eval",
        choices=["eval", "test"],
        help="Run kind (eval or test)"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=EXPERIMENT_NAME,
        help=f"MLflow experiment name (default: {EXPERIMENT_NAME})"
    )
    parser.add_argument(
        "--run_ids",
        type=str,
        nargs="+",
        help="Optional list of MLflow run IDs to filter results by"
    )
    
    args = parser.parse_args()
    setup_logging()
    
    encoding = get_encoding()
    client = MlflowClient()
    
    logger.info(
        f"Fetching traces for agent_type={args.agent_type}, "
        f"attempt={args.attempt}, kind={args.kind}"
    )
    if args.run_ids:
        logger.info(f"Filtering by run_ids: {args.run_ids}")
    
    # Step 1: Get traces using the same logic as prepare_test_submission
    trace_data_list = get_all_task_results_for_eval(
        experiment_name=args.experiment_name,
        agent_type=args.agent_type,
        attempt=args.attempt,
        kind=args.kind,
        max_results=10_000,
        run_ids=args.run_ids
    )
    
    if not trace_data_list:
        logger.error("No traces found. Cannot calculate token usage.")
        sys.exit(1)

    logger.info(f"Found {len(trace_data_list)} raw traces")

    # Step 2: Deduplicate using the same logic as prepare_test_submission
    results, duplicates = deduplicate_task_results(trace_data_list)
    unique_tasks = list(results.values())
    logger.info(f"Deduplicated to {len(unique_tasks)} unique tasks")
    
    if duplicates:
        logger.info(f"Found {len(duplicates)} duplicate task_ids (kept first by timestamp)")

    # Step 3: Analyze token usage for each trace
    # Calculate costs per LLM call (tiered pricing applies per call)
    total_input = 0
    total_output = 0
    total_image = 0
    total_audio = 0
    total_calls = 0
    total_grok_cost = 0.0
    total_claude_cost = 0.0
    total_media_cost = 0.0
    
    logger.info("Analyzing token usage from trace spans...")
    
    for i, task_result in enumerate(unique_tasks):
        trace_id = task_result.get("trace_id")
        task_id = task_result.get("task_id")
        logger.info(f"Starting analysis of trace {trace_id}. task {task_id}...")
        
        if not trace_id:
            logger.warning(f"Task {task_id} has no trace_id, skipping")
            continue
            
        metrics = analyze_trace(trace_id, client, encoding)
        logger.info(f"finished analyzing trace {trace_id}. task {task_id}")
        
        total_input += metrics["input_tokens"]
        total_output += metrics["output_tokens"]
        total_image += metrics["image_tokens"]
        total_audio += metrics["audio_tokens"]
        total_calls += metrics["llm_calls"]
        total_grok_cost += metrics["grok_cost"]
        total_claude_cost += metrics["claude_cost"]
        total_media_cost += metrics["media_cost"]
        
        # Log progress every 10 tasks
        if (i + 1) % 10 == 0:
            logger.info(
                f"Processed {i + 1}/{len(unique_tasks)} tasks | "
                f"Total tokens: {total_input + total_output + total_image + total_audio:,} | "
                f"Grok: ${total_grok_cost:.2f} | Claude: ${total_claude_cost:.2f}"
            )
            # Periodic memory cleanup to prevent accumulation
            gc.collect()
    
    # Step 4: Print summary report
    print(f"\n{'='*60}")
    print(f"=== Token Usage & Cost Projection Report ===")
    print(f"{'='*60}")
    print(f"Agent Type: {args.agent_type}")
    print(f"Attempt: {args.attempt}")
    print(f"Kind: {args.kind}")
    print(f"Experiment: {args.experiment_name}")
    if args.run_ids:
        print(f"Filtered by Run IDs: {', '.join(args.run_ids)}")
    print(f"\n=== Coverage ===")
    print(f"Raw Traces Found: {len(trace_data_list)}")
    print(f"Unique Tasks Analyzed: {len(unique_tasks)}")
    if duplicates:
        print(f"Duplicate Task IDs: {len(duplicates)}")
    print(f"\n=== Token Usage ===")
    print(f"Total LLM Calls: {total_calls:,}")
    print(f"Total Text Input: {total_input:,}")
    print(f"Total Text Output: {total_output:,}")
    print(f"Total Image Tokens: {total_image:,} (Gemini sized)")
    print(f"Total Audio Tokens: {total_audio:,} (Gemini sized)")
    print(f"Total All Tokens: {total_input + total_output + total_image + total_audio:,}")
    
    print(f"\n=== Media Cost (Gemini 2.5 Flash) ===")
    print(f"Total Media Cost: ${total_media_cost:.4f}")
    print(f"(Included in both projections below)")

    print(f"\n=== Cost Projection: Real (Grok 4 Fast + Gemini Media) ===")
    print(f"Total Cost: ${total_grok_cost:.4f}")
    print(f"(Grok Text: ≤128K @ $0.20/$0.50, >128K @ $0.40/$1.00)")
    if len(unique_tasks) > 0:
        print(f"Avg Cost per Task: ${total_grok_cost / len(unique_tasks):.4f}")
    if total_calls > 0:
        print(f"Avg Cost per LLM Call: ${total_grok_cost / total_calls:.6f}")
    
    print(f"\n=== Cost Projection: Hypothetical (Claude Sonnet 4.5 + Gemini Media) ===")
    print(f"Total Cost: ${total_claude_cost:.4f}")
    print(f"(Claude Text: ≤200K @ $3/$15, >200K @ $6/$22.50)")
    if len(unique_tasks) > 0:
        print(f"Avg Cost per Task: ${total_claude_cost / len(unique_tasks):.4f}")
    if total_calls > 0:
        print(f"Avg Cost per LLM Call: ${total_claude_cost / total_calls:.6f}")
    
    print(f"\n=== Cost Comparison ===")
    if total_grok_cost > 0:
        multiplier = total_claude_cost / total_grok_cost
        print(f"Claude scenario is {multiplier:.1f}x more expensive than Real scenario")
        print(f"Savings with Grok: ${total_claude_cost - total_grok_cost:.4f} ({(1 - total_grok_cost/total_claude_cost) * 100:.1f}%)")
    
    print(f"{'='*60}\n")
    
    logger.info("Token measurement complete")

if __name__ == "__main__":
    main()

