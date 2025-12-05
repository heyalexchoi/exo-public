"""Retry utilities for handling DSPy adapter errors.

This module provides utilities for retrying DSPy module calls when they fail
due to AdapterParseError (incomplete or unparseable LM responses).

DSPy does not automatically retry on parsing errors, so this must be handled
manually. The retry mechanism uses rollout_id to bypass caching for fresh responses.
"""

from typing import Callable, TypeVar, Any, Optional
import logging
import time
import uuid

logger = logging.getLogger(__name__)

T = TypeVar('T')


def retry_on_adapter_error(
    func: Callable[..., T],
    max_retries: int = 3,
    delay_seconds: float = 0.5,
    exponential_backoff: bool = True,
) -> T:
    """Retry a DSPy module call on AdapterParseError with cache bypass.
    
    When DSPy receives an incomplete or malformed response from the LM, it may
    raise AdapterParseError. This function wraps module calls and retries with
    a unique rollout_id on each attempt to bypass caching.
    
    Cache bypass mechanism:
        All DSPy modules accept a rollout_id parameter (passed via **kwargs or config dict).
        By providing a unique rollout_id on each retry, DSPy treats each request as 
        distinct, preventing cached responses from being served.
    
    Args:
        func: Function to call that accepts rollout_id via **kwargs.
            All DSPy modules accept rollout_id, so just pass through **kw.
            Example: lambda **kw: module(question="...", context="...", **kw)
        max_retries: Maximum retry attempts (default: 3)
        delay_seconds: Initial delay between retries in seconds (default: 0.5)
        exponential_backoff: Whether to double delay after each retry (default: True)
        
    Returns:
        Result from successful module call
        
    Raises:
        AdapterParseError: Re-raised from the final failed attempt
        
    Examples:
        >>> from exo.utils.dspy_utils import retry_on_adapter_error
        >>>
        >>> # Retry a reflection module call
        >>> result = retry_on_adapter_error(
        ...     lambda **kw: reflection_module(
        ...         action="search",
        ...         observation="results...",
        ...         previous_reflection="...",
        ...         **kw  # Passes rollout_id through
        ...     ),
        ...     max_retries=3
        ... )
        
        >>> # Retry with custom settings
        >>> result = retry_on_adapter_error(
        ...     lambda **kw: domain_router(task="...", history="...", **kw),
        ...     max_retries=5,
        ...     delay_seconds=1.0,
        ...     exponential_backoff=True
        ... )
    """
    # Import here to avoid circular dependency issues
    from dspy.utils.exceptions import AdapterParseError
    
    last_exception: Optional[Exception] = None
    current_delay = delay_seconds
    
    for attempt in range(max_retries):
        try:
            # Generate unique rollout_id for cache bypass
            rollout_id = attempt
            
            logger.info(f"Attempt {attempt + 1}/{max_retries} with rollout_id={rollout_id}...")
            
            # Call function with rollout_id for cache bypass
            # return func(rollout_id=rollout_id)
            # was not clear that the rollout_id as it was passed was changing outputs. cheatsheet suggets it should be passed in a config dict https://dspy.ai/cheatsheet/
            return func(config=dict(rollout_id=rollout_id))
            
        except AdapterParseError as e:
            last_exception = e
            
            logger.warning(
                f"Attempt {attempt + 1}/{max_retries} failed with AdapterParseError: {e}",
                exc_info=False  # Don't log full traceback for expected retries
            )
            
            # If this was the last attempt, re-raise
            if attempt == max_retries - 1:
                logger.error(
                    f"All {max_retries} retry attempts exhausted for AdapterParseError"
                )
                raise
            
            # Wait before retrying
            if delay_seconds > 0:
                logger.debug(f"Waiting {current_delay:.2f}s before retry...")
                time.sleep(current_delay)
                
                if exponential_backoff:
                    current_delay *= 2
        
        except Exception as e:
            # For non-AdapterParseError exceptions, log and re-raise immediately
            logger.error(
                f"Unexpected exception (not AdapterParseError) on attempt {attempt + 1}: {e}",
                exc_info=True
            )
            raise
    
    # Should never reach here due to raise in loop, but for type safety
    if last_exception:
        raise last_exception
    raise RuntimeError("Unexpected: no result and no exception")



