"""
Base Collector - Abstract class for all data collectors
"""

import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime, timedelta
from collections import deque

logger = logging.getLogger(__name__)


class BaseCollector(ABC):
    """
    Abstract base class for all data collectors.
    Provides common functionality for caching, rate limiting, and background updates.
    """

    def __init__(self, name: str, update_interval_seconds: int = 300,
                 cache_duration_seconds: int = 600):
        """
        Initialize base collector.

        Args:
            name: Collector name for logging
            update_interval_seconds: How often to fetch new data (default: 5 min)
            cache_duration_seconds: How long to keep cached data valid (default: 10 min)
        """
        self.name = name
        self.update_interval = update_interval_seconds
        self.cache_duration = cache_duration_seconds

        # Cache storage
        self._cache: Dict[str, Any] = {}
        self._cache_timestamps: Dict[str, datetime] = {}

        # Rate limiting
        self._last_request_time: datetime = datetime.min
        self._request_count: int = 0
        self._daily_request_count: int = 0
        self._last_reset_date: datetime = datetime.now().date()

        # Background thread
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Error tracking
        self._consecutive_errors: int = 0
        self._max_consecutive_errors: int = 5
        self._error_backoff_seconds: int = 60

        # Statistics
        self._stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'cache_hits': 0,
            'last_update': None,
            'last_error': None
        }

        logger.info(f"{self.name} collector initialized")

    @abstractmethod
    def _fetch_data(self, **kwargs) -> Dict[str, Any]:
        """
        Fetch data from the source. Must be implemented by subclasses.

        Returns:
            Dictionary containing the fetched data
        """
        pass

    @abstractmethod
    def get_features(self, symbol: str) -> Dict[str, float]:
        """
        Get features for a specific trading symbol.

        Args:
            symbol: Trading symbol (e.g., 'EURUSD')

        Returns:
            Dictionary of feature names to values
        """
        pass

    def get_data(self, key: str = 'default', force_refresh: bool = False,
                 **kwargs) -> Optional[Dict[str, Any]]:
        """
        Get data with caching.

        Args:
            key: Cache key
            force_refresh: Force fetch new data
            **kwargs: Additional arguments for fetch

        Returns:
            Cached or freshly fetched data
        """
        with self._lock:
            # Check cache
            if not force_refresh and self._is_cache_valid(key):
                self._stats['cache_hits'] += 1
                return self._cache.get(key)

        # Fetch new data
        try:
            data = self._fetch_data(**kwargs)
            if data:
                with self._lock:
                    self._cache[key] = data
                    self._cache_timestamps[key] = datetime.now()
                    self._stats['successful_requests'] += 1
                    self._stats['last_update'] = datetime.now().isoformat()
                    self._consecutive_errors = 0
                return data
        except Exception as e:
            self._handle_error(e)
            return self._cache.get(key)  # Return stale cache on error

        return None

    def _is_cache_valid(self, key: str) -> bool:
        """Check if cached data is still valid."""
        if key not in self._cache or key not in self._cache_timestamps:
            return False

        age = datetime.now() - self._cache_timestamps[key]
        return age.total_seconds() < self.cache_duration

    def _handle_error(self, error: Exception):
        """Handle fetch errors with backoff."""
        self._consecutive_errors += 1
        self._stats['failed_requests'] += 1
        self._stats['last_error'] = str(error)

        logger.error(f"{self.name} error: {error}")

        if self._consecutive_errors >= self._max_consecutive_errors:
            backoff = self._error_backoff_seconds * self._consecutive_errors
            logger.warning(f"{self.name} backing off for {backoff}s after {self._consecutive_errors} errors")
            time.sleep(backoff)

    def _check_rate_limit(self, requests_per_minute: int = 10,
                          daily_limit: Optional[int] = None) -> bool:
        """
        Check if we can make a request within rate limits.

        Args:
            requests_per_minute: Max requests per minute
            daily_limit: Max requests per day (optional)

        Returns:
            True if request is allowed
        """
        now = datetime.now()

        # Reset daily counter
        if now.date() != self._last_reset_date:
            self._daily_request_count = 0
            self._last_reset_date = now.date()

        # Check daily limit
        if daily_limit and self._daily_request_count >= daily_limit:
            logger.warning(f"{self.name} daily limit reached ({daily_limit})")
            return False

        # Check per-minute rate
        time_since_last = (now - self._last_request_time).total_seconds()
        min_interval = 60.0 / requests_per_minute

        if time_since_last < min_interval:
            return False

        return True

    def _record_request(self):
        """Record that a request was made."""
        self._last_request_time = datetime.now()
        self._request_count += 1
        self._daily_request_count += 1
        self._stats['total_requests'] += 1

    def start_background_updates(self):
        """Start background update thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._background_loop, daemon=True)
        self._thread.start()
        logger.info(f"{self.name} background updates started")

    def stop_background_updates(self):
        """Stop background update thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        logger.info(f"{self.name} background updates stopped")

    def _background_loop(self):
        """Background update loop."""
        while self._running:
            try:
                self.get_data(force_refresh=True)
            except Exception as e:
                logger.error(f"{self.name} background update error: {e}")

            time.sleep(self.update_interval)

    def get_stats(self) -> Dict[str, Any]:
        """Get collector statistics."""
        with self._lock:
            return self._stats.copy()

    def clear_cache(self):
        """Clear all cached data."""
        with self._lock:
            self._cache.clear()
            self._cache_timestamps.clear()
        logger.info(f"{self.name} cache cleared")

    def is_healthy(self) -> bool:
        """Check if collector is functioning properly."""
        return self._consecutive_errors < self._max_consecutive_errors


class DataBuffer:
    """
    Thread-safe circular buffer for time-series data.
    """

    def __init__(self, maxlen: int = 1000):
        self._buffer = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, data: Dict[str, Any]):
        """Add data to buffer."""
        with self._lock:
            self._buffer.append({
                'timestamp': datetime.now(),
                'data': data
            })

    def get_recent(self, seconds: int = 3600) -> list:
        """Get data from last N seconds."""
        cutoff = datetime.now() - timedelta(seconds=seconds)
        with self._lock:
            return [
                item['data'] for item in self._buffer
                if item['timestamp'] > cutoff
            ]

    def get_all(self) -> list:
        """Get all buffered data."""
        with self._lock:
            return [item['data'] for item in self._buffer]

    def clear(self):
        """Clear buffer."""
        with self._lock:
            self._buffer.clear()

    def __len__(self):
        return len(self._buffer)
