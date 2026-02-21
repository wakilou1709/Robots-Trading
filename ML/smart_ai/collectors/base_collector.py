"""
base_collector.py - Base class for all data collectors
"""

import os
import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from collections import deque
import hashlib
import threading

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataBuffer:
    """Thread-safe circular buffer for storing collected data."""

    def __init__(self, maxlen: int = 1000):
        self._buffer = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, item: Dict):
        """Add item to buffer."""
        with self._lock:
            self._buffer.append(item)

    def get_all(self) -> List[Dict]:
        """Get all items."""
        with self._lock:
            return list(self._buffer)

    def get_recent(self, seconds: int = 3600) -> List[Dict]:
        """Get items from last N seconds."""
        cutoff = datetime.now() - timedelta(seconds=seconds)
        with self._lock:
            return [
                item for item in self._buffer
                if item.get('fetch_time', datetime.min) > cutoff
            ]

    def clear(self):
        """Clear buffer."""
        with self._lock:
            self._buffer.clear()

    def __len__(self):
        return len(self._buffer)


class BaseCollector(ABC):
    """Abstract base class for data collectors."""

    def __init__(self, name: str = 'BaseCollector', update_interval: int = 300):
        self.name = name
        self.update_interval = update_interval
        self.cache_dir = os.path.join(os.path.dirname(__file__), '..', 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)

        self.last_fetch_time = {}
        self.min_fetch_interval = timedelta(seconds=5)
        self._stats = {
            'last_update': None,
            'request_count': 0,
            'daily_requests': 0,
            'last_reset': datetime.now().date()
        }
        self._lock = threading.Lock()

    @abstractmethod
    def _fetch_data(self, **kwargs) -> Dict[str, Any]:
        """Fetch data from source. Implement in subclass."""
        pass

    @abstractmethod
    def get_features(self, symbol: str = None) -> Dict[str, float]:
        """Get features for a symbol. Implement in subclass."""
        pass

    def collect(self, **kwargs) -> Dict[str, Any]:
        """Public method to collect data with rate limiting."""
        if not self._can_fetch(self.name):
            return {'cached': True}

        result = self._fetch_data(**kwargs)
        self._mark_fetched(self.name)
        self._stats['last_update'] = datetime.now().isoformat()
        return result

    def _check_rate_limit(self, requests_per_minute: int = 10,
                          daily_limit: int = 1000) -> bool:
        """Check if we can make another request."""
        with self._lock:
            # Reset daily counter
            today = datetime.now().date()
            if self._stats['last_reset'] != today:
                self._stats['daily_requests'] = 0
                self._stats['last_reset'] = today

            # Check limits
            if self._stats['daily_requests'] >= daily_limit:
                return False

            return True

    def _record_request(self):
        """Record that a request was made."""
        with self._lock:
            self._stats['request_count'] += 1
            self._stats['daily_requests'] += 1

    def _get_cache_key(self, params: Dict) -> str:
        param_str = json.dumps(params, sort_keys=True)
        return hashlib.md5(param_str.encode()).hexdigest()

    def _get_from_cache(self, cache_key: str) -> Optional[Dict]:
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        if not os.path.exists(cache_file):
            return None
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached = json.load(f)
            cached_time = datetime.fromisoformat(cached['timestamp'])
            if datetime.now() - cached_time > self.cache_ttl:
                return None
            return cached['data']
        except Exception as e:
            logger.warning(f"Cache read error: {e}")
            return None

    def _save_to_cache(self, cache_key: str, data: Dict):
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({'timestamp': datetime.now().isoformat(), 'data': data}, f)
        except Exception as e:
            logger.warning(f"Cache write error: {e}")

    def _can_fetch(self, source: str) -> bool:
        if source not in self.last_fetch_time:
            return True
        elapsed = datetime.now() - self.last_fetch_time[source]
        return elapsed >= self.min_fetch_interval

    def _mark_fetched(self, source: str):
        self.last_fetch_time[source] = datetime.now()

    def start_background_updates(self):
        """Start background update thread."""
        if hasattr(self, '_update_thread') and self._update_thread is not None:
            return  # Already running

        self._running = True
        self._update_thread = threading.Thread(target=self._background_update_loop, daemon=True)
        self._update_thread.start()
        logger.info(f"{self.name} background updates started")

    def stop_background_updates(self):
        """Stop background update thread."""
        self._running = False
        if hasattr(self, '_update_thread') and self._update_thread is not None:
            self._update_thread = None
        logger.info(f"{self.name} background updates stopped")

    def _background_update_loop(self):
        """Background update loop."""
        import time
        while getattr(self, '_running', False):
            try:
                self.collect()
            except Exception as e:
                logger.warning(f"{self.name} background update error: {e}")
            time.sleep(self.update_interval)

    def get_stats(self) -> Dict[str, Any]:
        """Get collector statistics."""
        with self._lock:
            return self._stats.copy()
