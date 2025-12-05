"""Utilities to monkeypatch DSPy's ParallelExecutor straggler behavior.

This module provides a small, surgical monkeypatch for ``dspy.utils.parallelizer.ParallelExecutor``
so you can control long-task behavior during evaluation/optimization without forking DSPy.

Why this exists:
- DSPy's evaluator resubmits "straggler" jobs if they exceed a timeout (default ~120s) and
  does not cancel duplicates. With multi-threaded runs or long tasks, duplicates can continue
  after the first result is recorded, leading to surprising extra logs and occasional errors
  (e.g., background tasks trying to schedule new LLM calls after shutdown).

What this patch changes:
- Allow overriding ParallelExecutor constructor defaults:
  - ``timeout``: float | int. When > 0, DSPy may resubmit stragglers. Set very large to effectively avoid resubmission. Set 0 to disable straggler resubmission entirely.
  - ``straggler_limit``: int. Max number of concurrently "not done" futures to consider for resubmission.

Usage (in your entry script, before constructing Evaluate/GEPA):
    from exo.utils.dspy_utils.parallelizer_patch import apply_parallel_executor_monkeypatch

    # Example: effectively disable straggler resubmission (recommended for stability)
    apply_parallel_executor_monkeypatch(timeout=0, straggler_limit=0)

    # Or: keep behavior but make timeouts extremely long to avoid duplicates for long tasks
    apply_parallel_executor_monkeypatch(timeout=36000, straggler_limit=1)

    # Later, if desired, restore original class
    # from exo.utils.dspy_utils.parallelizer_patch import restore_parallel_executor_monkeypatch
    # restore_parallel_executor_monkeypatch()

Notes:
- This only adjusts constructor defaults; any explicit kwargs passed by DSPy (currently none
  from Evaluate) or by you will take precedence.
- We intentionally avoid copying private logic. We subclass and set safer defaults.

"""

from __future__ import annotations

import logging
from contextlib import contextmanager
import sys
from typing import Any, Optional, Type


logger = logging.getLogger(__name__)


try:
    # Import target to patch
    from dspy.utils import parallelizer as _px
except Exception as exc:  # pragma: no cover - defensive import
    raise RuntimeError(
        "Failed to import dspy.utils.parallelizer; is DSPy installed?"
    ) from exc


# Keep references to allow restoring
_ORIGINAL_PARALLEL_EXECUTOR: Optional[Type[Any]] = getattr(_px, "ParallelExecutor", None)
_PATCH_APPLIED: bool = False

# Stored desired defaults for the patch
_CONFIGURED_TIMEOUT: Optional[float | int] = None
_CONFIGURED_STRAGGLER_LIMIT: Optional[int] = None


def apply_parallel_executor_monkeypatch(
    *,
    timeout: Optional[float | int] = None,
    straggler_limit: Optional[int] = None,
) -> None:
    """Monkeypatch DSPy's ``ParallelExecutor`` to adjust straggler behavior.

    Args:
        timeout: Desired default timeout (seconds) for straggler detection.
            - 0 disables resubmission completely.
            - Very large values effectively avoid resubmission.
            - None leaves DSPy's default unchanged (only if not previously patched).
        straggler_limit: Max number of remaining futures to consider for resubmission at a time.
            - 0 with timeout=0 fully disables resubmission.
            - None leaves DSPy's default unchanged (only if not previously patched).

    Behavior:
        - Installs a subclass that sets constructor defaults via ``kwargs.setdefault``.
        - Explicit kwargs passed by callers always take precedence over these defaults.

    Example:
        >>> apply_parallel_executor_monkeypatch(timeout=0, straggler_limit=0)
    """

    global _PATCH_APPLIED, _CONFIGURED_TIMEOUT, _CONFIGURED_STRAGGLER_LIMIT

    if _ORIGINAL_PARALLEL_EXECUTOR is None:
        raise RuntimeError("ParallelExecutor not found on dspy.utils.parallelizer")

    # Record configured defaults for the patched class to use
    if timeout is not None:
        _CONFIGURED_TIMEOUT = timeout
    if straggler_limit is not None:
        _CONFIGURED_STRAGGLER_LIMIT = straggler_limit

    if _PATCH_APPLIED:
        logger.info("ParallelExecutor monkeypatch already applied; updating configured defaults only.")
        return

    Original = _ORIGINAL_PARALLEL_EXECUTOR

    class PatchedParallelExecutor(Original):  # type: ignore[misc]
        """Patched subclass that tweaks default constructor kwargs.

        We don't reimplement scheduling; we only set safer defaults for long-running tasks.
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401 - trivial constructor
            # Only set defaults if caller hasn't explicitly provided them
            if _CONFIGURED_TIMEOUT is not None:
                kwargs.setdefault("timeout", _CONFIGURED_TIMEOUT)
            if _CONFIGURED_STRAGGLER_LIMIT is not None:
                kwargs.setdefault("straggler_limit", _CONFIGURED_STRAGGLER_LIMIT)
            super().__init__(*args, **kwargs)
            logger.info(f"PatchedParallelExecutor self.timeout: {self.timeout} self.straggler_limit: {self.straggler_limit}")

    # Install the patched class
    setattr(_px, "ParallelExecutor", PatchedParallelExecutor)
    # Also rebind common module-level aliases that imported ParallelExecutor earlier
    for module_name in ("dspy.evaluate.evaluate", "dspy.predict.parallel"):
        module = sys.modules.get(module_name)
        if module is not None and getattr(module, "ParallelExecutor", None) is not getattr(_px, "ParallelExecutor"):
            logger.info(f"{module_name}.ParallelExecutor was not patched. Rebinding {module_name} to _px.ParallelExecutor")
            setattr(module, "ParallelExecutor", getattr(_px, "ParallelExecutor"))
    
    import dspy.evaluate.evaluate as ev
    assert ev.ParallelExecutor is _px.ParallelExecutor, f"ev.ParallelExecutor is not _px.ParallelExecutor: {ev.ParallelExecutor} != {_px.ParallelExecutor}"
    assert ev.ParallelExecutor is PatchedParallelExecutor, f"ev.ParallelExecutor is not PatchedParallelExecutor: {ev.ParallelExecutor} != {PatchedParallelExecutor}"
    test = ev.ParallelExecutor()
    if test.timeout != _CONFIGURED_TIMEOUT:
        raise ValueError(f"ParallelExecutor timeout not set correctly: {test.timeout} != {_CONFIGURED_TIMEOUT}")
    if test.straggler_limit != _CONFIGURED_STRAGGLER_LIMIT:
        raise ValueError(f"ParallelExecutor straggler_limit not set correctly: {test.straggler_limit} != {_CONFIGURED_STRAGGLER_LIMIT}")
    _PATCH_APPLIED = True
    logger.info(
        "Applied ParallelExecutor monkeypatch (timeout=%s, straggler_limit=%s)",
        _CONFIGURED_TIMEOUT,
        _CONFIGURED_STRAGGLER_LIMIT,
    )


def restore_parallel_executor_monkeypatch() -> None:
    """Restore DSPy's original ``ParallelExecutor`` class.

    Call this if you need to revert to stock behavior (e.g., for debugging).
    """

    global _PATCH_APPLIED
    if not _PATCH_APPLIED:
        return
    if _ORIGINAL_PARALLEL_EXECUTOR is not None:
        setattr(_px, "ParallelExecutor", _ORIGINAL_PARALLEL_EXECUTOR)
    _PATCH_APPLIED = False
    logger.info("Restored original ParallelExecutor.")


@contextmanager
def parallel_executor_monkeypatched(
    *, timeout: Optional[float | int] = None, straggler_limit: Optional[int] = None
):
    """Context manager to apply the monkeypatch temporarily.

    Example:
        >>> with parallel_executor_monkeypatched(timeout=0, straggler_limit=0):
        ...     # run Evaluate/GEPA here
        ...     pass
    """

    apply_parallel_executor_monkeypatch(timeout=timeout, straggler_limit=straggler_limit)
    try:
        yield
    finally:
        restore_parallel_executor_monkeypatch()


__all__ = [
    "apply_parallel_executor_monkeypatch",
    "restore_parallel_executor_monkeypatch",
    "parallel_executor_monkeypatched",
]


