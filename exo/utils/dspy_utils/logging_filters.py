"""Logging filters for DSPy operations."""
import logging


class DeepCopyWarningFilter(logging.Filter):
    """
    Filter to suppress deep copy warnings for shared_browser_manager.
    
    The browser manager contains threading/asyncio primitives that cannot be deep copied.
    DSPy falls back to shallow copy (reference), which is the correct behavior since
    the browser manager is designed to be a shared singleton resource.
    """
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter out deep copy warning messages for shared_browser_manager."""
        return not (
            "Failed to deep copy attribute 'shared_browser_manager'" in record.getMessage()
        )


def suppress_browser_manager_deepcopy_warnings() -> None:
    """
    Apply DeepCopyWarningFilter to common loggers to suppress harmless warnings.
    
    Call this once at module initialization to prevent spam in logs during
    DSPy optimization when modules contain browser adapters.
    """
    for logger_name in ['', 'root', 'dspy', '__main__']:
        target_logger = logging.getLogger(logger_name)
        target_logger.addFilter(DeepCopyWarningFilter())

