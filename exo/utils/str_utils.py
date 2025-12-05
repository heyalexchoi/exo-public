from typing import Any
import pydantic


def truncate_str(s: str, max_length: int) -> str:
    """Truncate a string to a maximum length with a truncation notice.
    
    Args:
        s: The string to truncate
        max_length: Maximum length for the string
        
    Returns:
        The truncated string with a truncation notice prepended, or the original string if within limit
    """
    if len(s) > max_length:
        orig_len = len(s)
        truncated = s[:max_length]
        truncated = f"[TRUNCATED TO {max_length:,} CHARS - {max_length/orig_len*100:.1f}% OF ORIGINAL]\n{truncated}"
        return truncated
    return s


def recursively_truncate_strings(obj: Any, max_len: int) -> Any:
    """Recursively traverse an object and truncate all string values.
    
    Handles nested structures including dicts, lists, tuples, and pydantic BaseModels.
    Only truncates string values, not dictionary keys.
    
    Args:
        obj: The object to traverse (can be dict, list, BaseModel, primitive, etc.)
        max_len: Maximum length for string values
        
    Returns:
        A new object with all string values truncated. Pydantic models are converted to dicts.
    """
    if isinstance(obj, str):
        return truncate_str(obj, max_len)
    elif isinstance(obj, pydantic.BaseModel):
        # Convert to dict, truncate recursively, return dict (will be serialized by json.dumps)
        return recursively_truncate_strings(obj.model_dump(), max_len)
    elif isinstance(obj, dict):
        return {k: recursively_truncate_strings(v, max_len) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [recursively_truncate_strings(item, max_len) for item in obj]
    else:
        # Return primitives (int, float, bool, None, etc.) as-is
        return obj
