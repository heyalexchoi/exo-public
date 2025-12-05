"""
Background memory monitor with hysteresis-based snapshots.

This module provides a fault-tolerant memory monitoring utility that can run
in the background without crashing the main application if errors occur.
"""

import logging
import threading
import time
import tracemalloc
from typing import Optional

import psutil


class MemoryMonitor:
    """Background memory monitor with hysteresis-based snapshots.
    
    Only takes snapshots when memory crosses the next GB threshold
    (e.g., 10GB, 11GB, 12GB) to avoid noise from repeated snapshots.
    
    This monitor is designed to be fault-tolerant - if any errors occur during
    monitoring or snapshot operations, they are logged but do not crash the
    main application.
    
    Example:
        >>> logger = logging.getLogger(__name__)
        >>> monitor = MemoryMonitor(logger, initial_threshold_gb=10.0)
        >>> monitor.start()
        >>> # ... do work ...
        >>> monitor.check_now()
        >>> monitor.stop()
    """
    
    def __init__(
        self, 
        logger: logging.Logger, 
        initial_threshold_gb: float = 10.0,
        check_interval_seconds: float = 60.0,
        top_n: int = 20
    ):
        """Initialize memory monitor.
        
        Args:
            logger: Logger instance for output
            initial_threshold_gb: Initial memory threshold in GB to trigger first snapshot
            check_interval_seconds: How often to check memory (in seconds)
            top_n: Number of top memory allocations to log in snapshots
        """
        self.logger = logger
        self.initial_threshold_gb = initial_threshold_gb
        self.check_interval = check_interval_seconds
        self.top_n = top_n
        
        # Track the last GB level where we took a snapshot
        self.last_snapshot_gb: Optional[float] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[psutil.Process] = None
    
    def _should_snapshot(self, current_gb: float) -> bool:
        """Determine if we should take a snapshot based on hysteresis logic.
        
        Args:
            current_gb: Current memory usage in GB
            
        Returns:
            True if snapshot should be taken
        """
        try:
            if current_gb < self.initial_threshold_gb:
                return False
            
            if self.last_snapshot_gb is None:
                # First snapshot at initial threshold
                return True
            
            # Snapshot only if we've crossed the next GB boundary
            # e.g., if last was at 10.7GB, next snapshot at 11GB+
            next_threshold = int(self.last_snapshot_gb) + 1
            return current_gb >= next_threshold
        except Exception as e:
            self.logger.error(f"Error in _should_snapshot: {e}", exc_info=True)
            return False
    
    def _take_snapshot(self, current_gb: float) -> None:
        """Take and log memory snapshot.
        
        This method is fault-tolerant - errors are logged but do not propagate.
        
        Args:
            current_gb: Current memory usage in GB
        """
        try:
            self.logger.warning(
                f"Memory usage ({current_gb:.2f} GB) crossed threshold. Taking snapshot..."
            )
            
            # Take snapshot of current allocations
            snapshot = tracemalloc.take_snapshot()
            top_stats = snapshot.statistics('lineno')
            
            self.logger.warning(f"Top {self.top_n} memory allocations:")
            for index, stat in enumerate(top_stats[:self.top_n], 1):
                try:
                    self.logger.warning(
                        f"  #{index}: {stat.filename}:{stat.lineno}: {stat.size / (1024**2):.1f} MB"  # type: ignore[attr-defined]
                    )
                except Exception as e:
                    self.logger.debug(f"Error logging stat {index}: {e}")
            
            # Also log by traceback for more context
            self.logger.warning(f"\nTop {min(10, self.top_n)} by traceback:")
            top_stats_traceback = snapshot.statistics('traceback')
            for index, stat in enumerate(top_stats_traceback[:min(10, self.top_n)], 1):
                try:
                    self.logger.warning(f"  #{index}: {stat.size / (1024**2):.1f} MB")
                    for line in stat.traceback.format()[:3]:  # Show top 3 frames
                        self.logger.warning(f"    {line}")
                except Exception as e:
                    self.logger.debug(f"Error logging traceback {index}: {e}")
            
            self.last_snapshot_gb = current_gb
            
        except Exception as e:
            # Catch all errors to prevent monitor from crashing
            self.logger.error(f"Error taking memory snapshot: {e}", exc_info=True)
    
    def _get_memory_gb(self) -> Optional[float]:
        """Get current memory usage in GB.
        
        Returns:
            Memory usage in GB, or None if error occurs
        """
        try:
            if self._process is None:
                self._process = psutil.Process()
            
            mem_info = self._process.memory_info()
            return mem_info.rss / (1024 ** 3)  # Convert to GB
        except Exception as e:
            self.logger.error(f"Error getting memory usage: {e}")
            return None
    
    def _monitor_loop(self) -> None:
        """Background monitoring loop.
        
        This loop is fault-tolerant and will continue running even if individual
        checks fail.
        """
        while not self._stop_event.is_set():
            try:
                mem_gb = self._get_memory_gb()
                
                if mem_gb is not None:
                    self.logger.debug(f"Memory monitor: {mem_gb:.2f} GB")
                    
                    if self._should_snapshot(mem_gb):
                        self._take_snapshot(mem_gb)
                
            except Exception as e:
                # Catch all errors to keep monitor running
                self.logger.error(f"Error in memory monitor loop: {e}", exc_info=True)
            
            # Wait for interval or until stop event
            self._stop_event.wait(self.check_interval)
    
    def start(self) -> None:
        """Start background monitoring thread.
        
        This method is fault-tolerant - if the thread fails to start, an error
        is logged but no exception is raised.
        """
        try:
            if self._thread is not None and self._thread.is_alive():
                self.logger.warning("Memory monitor already running")
                return
            
            self.logger.info(
                f"Starting memory monitor (threshold: {self.initial_threshold_gb}GB, "
                f"interval: {self.check_interval}s)"
            )
            
            # Reset stop event
            self._stop_event.clear()
            
            self._thread = threading.Thread(
                target=self._monitor_loop, 
                daemon=True, 
                name="MemoryMonitor"
            )
            self._thread.start()
            
        except Exception as e:
            self.logger.error(f"Failed to start memory monitor: {e}", exc_info=True)
    
    def stop(self) -> None:
        """Stop background monitoring thread.
        
        This method is fault-tolerant - errors during shutdown are logged but
        do not raise exceptions.
        """
        try:
            if self._thread is None:
                return
            
            if not self._thread.is_alive():
                self.logger.debug("Memory monitor thread already stopped")
                self._thread = None
                return
            
            self.logger.info("Stopping memory monitor...")
            self._stop_event.set()
            self._thread.join(timeout=5.0)
            
            if self._thread.is_alive():
                self.logger.warning("Memory monitor thread did not stop within timeout")
            
            self._thread = None
            self._stop_event.clear()
            
        except Exception as e:
            self.logger.error(f"Error stopping memory monitor: {e}", exc_info=True)
    
    def check_now(self, log_level: str = "info") -> Optional[float]:
        """Check memory once and log it (no snapshot unless threshold crossed).
        
        This method is fault-tolerant - if an error occurs, None is returned
        and the error is logged.
        
        Args:
            log_level: Log level to use ('info' or 'debug')
            
        Returns:
            Current memory usage in GB, or None if error occurs
        """
        try:
            mem_gb = self._get_memory_gb()
            
            if mem_gb is None:
                return None
            
            if log_level == "info":
                self.logger.info(f"Current memory usage: {mem_gb:.2f} GB")
            else:
                self.logger.debug(f"Current memory usage: {mem_gb:.2f} GB")
            
            if self._should_snapshot(mem_gb):
                self._take_snapshot(mem_gb)
            
            return mem_gb
            
        except Exception as e:
            self.logger.error(f"Error in check_now: {e}", exc_info=True)
            return None
    
    def __enter__(self) -> "MemoryMonitor":
        """Context manager entry - starts monitoring.
        
        Returns:
            Self for context manager usage
        """
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        """Context manager exit - stops monitoring.
        
        Args:
            exc_type: Exception type if an exception occurred
            exc_val: Exception value if an exception occurred
            exc_tb: Exception traceback if an exception occurred
        """
        self.stop()

