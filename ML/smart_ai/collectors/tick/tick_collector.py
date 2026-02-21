"""
Tick Data Collector for MT5

Collects and stores tick-by-tick data for:
- Order flow analysis
- Microstructure features
- VPIN calculation
- Bid-Ask spread analysis
- Trade imbalance detection

Data is stored in memory with optional disk persistence.
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
from pathlib import Path
import threading
import pickle

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

logger = logging.getLogger(__name__)


class TickDataCollector:
    """
    Collects tick-by-tick data from MT5.

    Features:
    - Real-time tick collection
    - Historical tick retrieval
    - Efficient circular buffer storage
    - Automatic bid/ask/last classification
    - Trade direction estimation (tick rule)
    """

    # Tick flags from MT5
    TICK_FLAG_BID = 0x02
    TICK_FLAG_ASK = 0x04
    TICK_FLAG_LAST = 0x08
    TICK_FLAG_VOLUME = 0x10
    TICK_FLAG_BUY = 0x20
    TICK_FLAG_SELL = 0x40

    def __init__(self, symbols: List[str] = None,
                 buffer_size: int = 100000,
                 cache_dir: Optional[str] = None,
                 auto_start: bool = False):
        """
        Initialize tick collector.

        Args:
            symbols: List of symbols to collect ticks for
            buffer_size: Maximum ticks to keep in memory per symbol
            cache_dir: Directory to cache tick data
            auto_start: Auto-start collection thread
        """
        self.symbols = symbols or ['EURUSD', 'GBPUSD', 'USDJPY']
        self.buffer_size = buffer_size

        # Tick buffers (circular buffers per symbol)
        self._tick_buffers: Dict[str, deque] = {
            symbol: deque(maxlen=buffer_size) for symbol in self.symbols
        }

        # Last tick info for tick rule
        self._last_price: Dict[str, float] = {}
        self._last_direction: Dict[str, int] = {}  # 1=buy, -1=sell, 0=unknown

        # Statistics
        self._stats: Dict[str, Dict] = {
            symbol: {
                'total_ticks': 0,
                'buy_ticks': 0,
                'sell_ticks': 0,
                'total_volume': 0,
                'buy_volume': 0,
                'sell_volume': 0,
                'start_time': None,
                'last_tick_time': None
            } for symbol in self.symbols
        }

        # Cache directory
        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            self.cache_dir = Path(__file__).parent.parent.parent / 'cache' / 'ticks'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Collection thread
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # MT5 connection
        self._mt5_initialized = False

        if auto_start:
            self.start_collection()

        logger.info(f"TickDataCollector initialized for {len(self.symbols)} symbols")

    def _init_mt5(self) -> bool:
        """Initialize MT5 connection."""
        if not HAS_MT5:
            logger.error("MetaTrader5 package not installed")
            return False

        if self._mt5_initialized:
            return True

        try:
            if not mt5.initialize():
                logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                return False

            self._mt5_initialized = True
            logger.info("MT5 connection established")
            return True
        except Exception as e:
            logger.error(f"MT5 initialization error: {e}")
            return False

    def _classify_tick(self, tick, symbol: str) -> Dict[str, Any]:
        """
        Classify tick as buy/sell using tick rule and flags.

        Args:
            tick: MT5 tick structure
            symbol: Symbol name

        Returns:
            Dict with classified tick data
        """
        # Extract tick data
        tick_data = {
            'time': datetime.fromtimestamp(tick.time),
            'time_msc': tick.time_msc,
            'bid': tick.bid,
            'ask': tick.ask,
            'last': tick.last,
            'volume': tick.volume,
            'flags': tick.flags
        }

        # Determine trade direction
        direction = 0  # Unknown

        # Check MT5 flags first (if available)
        if tick.flags & self.TICK_FLAG_BUY:
            direction = 1
        elif tick.flags & self.TICK_FLAG_SELL:
            direction = -1
        elif tick.flags & self.TICK_FLAG_LAST:
            # Use tick rule: compare to last price
            last_price = self._last_price.get(symbol, tick.last)

            if tick.last > last_price:
                direction = 1  # Uptick = buy
            elif tick.last < last_price:
                direction = -1  # Downtick = sell
            else:
                # Same price - use last direction
                direction = self._last_direction.get(symbol, 0)

            self._last_price[symbol] = tick.last
            self._last_direction[symbol] = direction if direction != 0 else self._last_direction.get(symbol, 0)

        tick_data['direction'] = direction
        tick_data['is_buy'] = direction == 1
        tick_data['is_sell'] = direction == -1

        # Calculate spread
        if tick.bid > 0 and tick.ask > 0:
            tick_data['spread'] = tick.ask - tick.bid
            tick_data['mid_price'] = (tick.bid + tick.ask) / 2
        else:
            tick_data['spread'] = 0
            tick_data['mid_price'] = tick.last if tick.last > 0 else tick.bid

        return tick_data

    def collect_ticks(self, symbol: str, count: int = 1000) -> List[Dict]:
        """
        Collect recent ticks for a symbol.

        Args:
            symbol: Symbol name
            count: Number of ticks to collect

        Returns:
            List of tick dictionaries
        """
        if not self._init_mt5():
            return []

        try:
            # Get ticks from MT5
            ticks = mt5.copy_ticks_from(symbol, datetime.now(), count, mt5.COPY_TICKS_ALL)

            if ticks is None or len(ticks) == 0:
                logger.warning(f"No ticks received for {symbol}")
                return []

            # Process ticks
            processed_ticks = []
            for tick in ticks:
                tick_data = self._classify_tick(tick, symbol)
                processed_ticks.append(tick_data)

                # Add to buffer
                self._tick_buffers[symbol].append(tick_data)

                # Update stats
                self._update_stats(symbol, tick_data)

            logger.info(f"Collected {len(processed_ticks)} ticks for {symbol}")
            return processed_ticks

        except Exception as e:
            logger.error(f"Error collecting ticks for {symbol}: {e}")
            return []

    def collect_ticks_range(self, symbol: str,
                           start_time: datetime,
                           end_time: datetime) -> List[Dict]:
        """
        Collect ticks for a time range.

        Args:
            symbol: Symbol name
            start_time: Start datetime
            end_time: End datetime

        Returns:
            List of tick dictionaries
        """
        if not self._init_mt5():
            return []

        try:
            ticks = mt5.copy_ticks_range(symbol, start_time, end_time, mt5.COPY_TICKS_ALL)

            if ticks is None or len(ticks) == 0:
                logger.warning(f"No ticks in range for {symbol}")
                return []

            processed_ticks = []
            for tick in ticks:
                tick_data = self._classify_tick(tick, symbol)
                processed_ticks.append(tick_data)

            logger.info(f"Collected {len(processed_ticks)} ticks for {symbol} ({start_time} to {end_time})")
            return processed_ticks

        except Exception as e:
            logger.error(f"Error collecting tick range for {symbol}: {e}")
            return []

    def _update_stats(self, symbol: str, tick_data: Dict):
        """Update statistics for a symbol."""
        stats = self._stats[symbol]

        stats['total_ticks'] += 1
        stats['total_volume'] += tick_data.get('volume', 0)
        stats['last_tick_time'] = tick_data['time']

        if stats['start_time'] is None:
            stats['start_time'] = tick_data['time']

        if tick_data.get('is_buy'):
            stats['buy_ticks'] += 1
            stats['buy_volume'] += tick_data.get('volume', 0)
        elif tick_data.get('is_sell'):
            stats['sell_ticks'] += 1
            stats['sell_volume'] += tick_data.get('volume', 0)

    def get_buffer(self, symbol: str) -> pd.DataFrame:
        """
        Get tick buffer as DataFrame.

        Args:
            symbol: Symbol name

        Returns:
            DataFrame with tick data
        """
        if symbol not in self._tick_buffers:
            return pd.DataFrame()

        ticks = list(self._tick_buffers[symbol])
        if not ticks:
            return pd.DataFrame()

        return pd.DataFrame(ticks)

    def get_recent_ticks(self, symbol: str, count: int = 1000) -> pd.DataFrame:
        """
        Get most recent ticks from buffer.

        Args:
            symbol: Symbol name
            count: Number of ticks

        Returns:
            DataFrame with recent ticks
        """
        df = self.get_buffer(symbol)
        if df.empty:
            # Try to collect from MT5
            self.collect_ticks(symbol, count)
            df = self.get_buffer(symbol)

        return df.tail(count) if not df.empty else df

    def get_stats(self, symbol: str) -> Dict[str, Any]:
        """Get collection statistics for a symbol."""
        stats = self._stats.get(symbol, {})

        # Calculate derived stats
        total_ticks = stats.get('total_ticks', 0)
        if total_ticks > 0:
            stats['buy_ratio'] = stats.get('buy_ticks', 0) / total_ticks
            stats['sell_ratio'] = stats.get('sell_ticks', 0) / total_ticks

            total_volume = stats.get('total_volume', 0)
            if total_volume > 0:
                stats['buy_volume_ratio'] = stats.get('buy_volume', 0) / total_volume
                stats['sell_volume_ratio'] = stats.get('sell_volume', 0) / total_volume
        else:
            stats['buy_ratio'] = 0.5
            stats['sell_ratio'] = 0.5
            stats['buy_volume_ratio'] = 0.5
            stats['sell_volume_ratio'] = 0.5

        return stats

    def start_collection(self, interval_ms: int = 100):
        """
        Start background tick collection.

        Args:
            interval_ms: Collection interval in milliseconds
        """
        if self._running:
            logger.warning("Collection already running")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._collection_loop,
            args=(interval_ms,),
            daemon=True
        )
        self._thread.start()
        logger.info(f"Started tick collection (interval: {interval_ms}ms)")

    def stop_collection(self):
        """Stop background tick collection."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        logger.info("Stopped tick collection")

    def _collection_loop(self, interval_ms: int):
        """Background collection loop."""
        interval_sec = interval_ms / 1000

        while self._running:
            for symbol in self.symbols:
                try:
                    self.collect_ticks(symbol, count=100)
                except Exception as e:
                    logger.error(f"Collection error for {symbol}: {e}")

            time.sleep(interval_sec)

    def save_to_disk(self, symbol: str, filename: Optional[str] = None):
        """Save tick buffer to disk."""
        df = self.get_buffer(symbol)
        if df.empty:
            logger.warning(f"No ticks to save for {symbol}")
            return

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{symbol}_ticks_{timestamp}.parquet"

        filepath = self.cache_dir / filename
        df.to_parquet(filepath)
        logger.info(f"Saved {len(df)} ticks to {filepath}")

    def load_from_disk(self, filepath: str) -> pd.DataFrame:
        """Load tick data from disk."""
        path = Path(filepath)
        if not path.exists():
            path = self.cache_dir / filepath

        if path.suffix == '.parquet':
            return pd.read_parquet(path)
        elif path.suffix == '.csv':
            return pd.read_csv(path, parse_dates=['time'])
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def clear_buffer(self, symbol: str = None):
        """Clear tick buffer(s)."""
        if symbol:
            if symbol in self._tick_buffers:
                self._tick_buffers[symbol].clear()
                self._stats[symbol] = {
                    'total_ticks': 0, 'buy_ticks': 0, 'sell_ticks': 0,
                    'total_volume': 0, 'buy_volume': 0, 'sell_volume': 0,
                    'start_time': None, 'last_tick_time': None
                }
        else:
            for sym in self.symbols:
                self.clear_buffer(sym)

    def shutdown(self):
        """Clean shutdown."""
        self.stop_collection()
        if self._mt5_initialized:
            mt5.shutdown()
            self._mt5_initialized = False
        logger.info("TickDataCollector shutdown complete")


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    collector = TickDataCollector(
        symbols=['EURUSD', 'GBPUSD'],
        buffer_size=10000
    )

    # Collect some ticks
    print("\n=== Collecting EURUSD ticks ===")
    ticks = collector.collect_ticks('EURUSD', count=1000)
    print(f"Collected: {len(ticks)} ticks")

    # Get stats
    print("\n=== Stats ===")
    stats = collector.get_stats('EURUSD')
    print(f"Total ticks: {stats['total_ticks']}")
    print(f"Buy ratio: {stats.get('buy_ratio', 0):.2%}")
    print(f"Sell ratio: {stats.get('sell_ratio', 0):.2%}")

    # Get DataFrame
    print("\n=== DataFrame ===")
    df = collector.get_recent_ticks('EURUSD', 10)
    print(df)

    collector.shutdown()
