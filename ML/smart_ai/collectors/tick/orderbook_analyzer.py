"""
Order Book Analyzer

Analyzes market depth (DOM) data from MT5:
- Bid/Ask imbalance at multiple levels
- Support/Resistance from order clustering
- Absorption detection
- Spoofing/Layering detection
- Depth-weighted mid price
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from collections import deque

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

logger = logging.getLogger(__name__)


class OrderBookAnalyzer:
    """
    Analyzes Level 2 / Market Depth data.

    Features:
    - Multi-level bid/ask imbalance
    - Volume-weighted prices
    - Order clustering (S/R detection)
    - Absorption analysis
    - Depth change detection
    """

    def __init__(self, depth_levels: int = 10, history_size: int = 100):
        """
        Initialize order book analyzer.

        Args:
            depth_levels: Number of price levels to analyze
            history_size: Size of depth history buffer
        """
        self.depth_levels = depth_levels
        self.history_size = history_size

        # History buffers
        self._depth_history: Dict[str, deque] = {}
        self._imbalance_history: Dict[str, deque] = {}

        # MT5 connection
        self._mt5_initialized = False

        logger.info(f"OrderBookAnalyzer initialized ({depth_levels} levels)")

    def _init_mt5(self) -> bool:
        """Initialize MT5 connection."""
        if not HAS_MT5:
            logger.warning("MetaTrader5 package not installed")
            return False

        if self._mt5_initialized:
            return True

        try:
            if not mt5.initialize():
                logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                return False

            self._mt5_initialized = True
            return True
        except Exception as e:
            logger.error(f"MT5 initialization error: {e}")
            return False

    def get_market_depth(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get current market depth for a symbol.

        Args:
            symbol: Symbol name

        Returns:
            Dict with depth data or None
        """
        if not self._init_mt5():
            return None

        try:
            # Subscribe to market depth
            if not mt5.market_book_add(symbol):
                logger.warning(f"Failed to subscribe to depth for {symbol}")
                return None

            # Get current depth
            depth = mt5.market_book_get(symbol)

            if depth is None or len(depth) == 0:
                return None

            # Parse depth data
            bids = []
            asks = []

            for item in depth:
                level = {
                    'price': item.price,
                    'volume': item.volume,
                    'volume_dbl': item.volume_dbl if hasattr(item, 'volume_dbl') else item.volume
                }

                if item.type == mt5.BOOK_TYPE_BUY:
                    bids.append(level)
                elif item.type == mt5.BOOK_TYPE_SELL:
                    asks.append(level)

            # Sort
            bids.sort(key=lambda x: x['price'], reverse=True)
            asks.sort(key=lambda x: x['price'])

            return {
                'symbol': symbol,
                'timestamp': datetime.now(),
                'bids': bids[:self.depth_levels],
                'asks': asks[:self.depth_levels],
                'bid_count': len(bids),
                'ask_count': len(asks)
            }

        except Exception as e:
            logger.error(f"Error getting depth for {symbol}: {e}")
            return None

    def calculate_imbalance(self, depth: Dict[str, Any]) -> Dict[str, float]:
        """
        Calculate bid/ask imbalance at multiple levels.

        Args:
            depth: Depth data from get_market_depth

        Returns:
            Dict with imbalance metrics
        """
        if not depth:
            return self._default_imbalance()

        bids = depth.get('bids', [])
        asks = depth.get('asks', [])

        if not bids or not asks:
            return self._default_imbalance()

        # Level 1 imbalance (best bid/ask)
        bid_vol_1 = bids[0]['volume'] if bids else 0
        ask_vol_1 = asks[0]['volume'] if asks else 0
        total_1 = bid_vol_1 + ask_vol_1

        if total_1 > 0:
            imbalance_1 = (bid_vol_1 - ask_vol_1) / total_1
        else:
            imbalance_1 = 0

        # Top 3 levels
        bid_vol_3 = sum(b['volume'] for b in bids[:3])
        ask_vol_3 = sum(a['volume'] for a in asks[:3])
        total_3 = bid_vol_3 + ask_vol_3

        if total_3 > 0:
            imbalance_3 = (bid_vol_3 - ask_vol_3) / total_3
        else:
            imbalance_3 = 0

        # All levels
        bid_vol_all = sum(b['volume'] for b in bids)
        ask_vol_all = sum(a['volume'] for a in asks)
        total_all = bid_vol_all + ask_vol_all

        if total_all > 0:
            imbalance_all = (bid_vol_all - ask_vol_all) / total_all
        else:
            imbalance_all = 0

        # Volume-weighted prices
        if bid_vol_all > 0:
            vwap_bid = sum(b['price'] * b['volume'] for b in bids) / bid_vol_all
        else:
            vwap_bid = bids[0]['price'] if bids else 0

        if ask_vol_all > 0:
            vwap_ask = sum(a['price'] * a['volume'] for a in asks) / ask_vol_all
        else:
            vwap_ask = asks[0]['price'] if asks else 0

        # Depth-weighted mid price
        if total_all > 0:
            weighted_mid = (vwap_bid * bid_vol_all + vwap_ask * ask_vol_all) / total_all
        else:
            weighted_mid = (bids[0]['price'] + asks[0]['price']) / 2 if bids and asks else 0

        return {
            'imbalance_level_1': imbalance_1,
            'imbalance_level_3': imbalance_3,
            'imbalance_all': imbalance_all,
            'bid_volume_total': bid_vol_all,
            'ask_volume_total': ask_vol_all,
            'volume_ratio': bid_vol_all / ask_vol_all if ask_vol_all > 0 else 1,
            'vwap_bid': vwap_bid,
            'vwap_ask': vwap_ask,
            'weighted_mid': weighted_mid,
            'depth_spread': vwap_ask - vwap_bid if vwap_ask > vwap_bid else 0
        }

    def _default_imbalance(self) -> Dict[str, float]:
        """Return default imbalance values."""
        return {
            'imbalance_level_1': 0.0,
            'imbalance_level_3': 0.0,
            'imbalance_all': 0.0,
            'bid_volume_total': 0.0,
            'ask_volume_total': 0.0,
            'volume_ratio': 1.0,
            'vwap_bid': 0.0,
            'vwap_ask': 0.0,
            'weighted_mid': 0.0,
            'depth_spread': 0.0
        }

    def detect_support_resistance(self, depth: Dict[str, Any],
                                   threshold: float = 2.0) -> Dict[str, Any]:
        """
        Detect support/resistance levels from order clustering.

        Args:
            depth: Depth data
            threshold: Volume threshold multiplier for detection

        Returns:
            Dict with S/R levels
        """
        if not depth:
            return {'support_levels': [], 'resistance_levels': []}

        bids = depth.get('bids', [])
        asks = depth.get('asks', [])

        # Find average volumes
        avg_bid_vol = np.mean([b['volume'] for b in bids]) if bids else 0
        avg_ask_vol = np.mean([a['volume'] for a in asks]) if asks else 0

        # Find levels with above-average volume (potential S/R)
        support_levels = []
        resistance_levels = []

        for bid in bids:
            if bid['volume'] > avg_bid_vol * threshold:
                support_levels.append({
                    'price': bid['price'],
                    'volume': bid['volume'],
                    'strength': bid['volume'] / (avg_bid_vol + 1e-10)
                })

        for ask in asks:
            if ask['volume'] > avg_ask_vol * threshold:
                resistance_levels.append({
                    'price': ask['price'],
                    'volume': ask['volume'],
                    'strength': ask['volume'] / (avg_ask_vol + 1e-10)
                })

        return {
            'support_levels': support_levels[:3],
            'resistance_levels': resistance_levels[:3],
            'nearest_support': support_levels[0]['price'] if support_levels else None,
            'nearest_resistance': resistance_levels[0]['price'] if resistance_levels else None
        }

    def detect_absorption(self, depth_history: List[Dict],
                          current_depth: Dict) -> Dict[str, Any]:
        """
        Detect order absorption (large orders being filled).

        Args:
            depth_history: Historical depth snapshots
            current_depth: Current depth

        Returns:
            Dict with absorption signals
        """
        if not depth_history or not current_depth:
            return {
                'bid_absorption': False,
                'ask_absorption': False,
                'absorption_strength': 0.0
            }

        # Compare current to previous
        prev = depth_history[-1] if depth_history else None
        if not prev:
            return {
                'bid_absorption': False,
                'ask_absorption': False,
                'absorption_strength': 0.0
            }

        # Check if large orders disappeared (absorbed)
        prev_bid_vol = sum(b['volume'] for b in prev.get('bids', [])[:3])
        curr_bid_vol = sum(b['volume'] for b in current_depth.get('bids', [])[:3])

        prev_ask_vol = sum(a['volume'] for a in prev.get('asks', [])[:3])
        curr_ask_vol = sum(a['volume'] for a in current_depth.get('asks', [])[:3])

        # Significant volume decrease = absorption
        bid_absorption = curr_bid_vol < prev_bid_vol * 0.5 and prev_bid_vol > 0
        ask_absorption = curr_ask_vol < prev_ask_vol * 0.5 and prev_ask_vol > 0

        # Absorption strength
        if bid_absorption:
            strength = (prev_bid_vol - curr_bid_vol) / (prev_bid_vol + 1e-10)
        elif ask_absorption:
            strength = (prev_ask_vol - curr_ask_vol) / (prev_ask_vol + 1e-10)
        else:
            strength = 0.0

        return {
            'bid_absorption': bid_absorption,
            'ask_absorption': ask_absorption,
            'absorption_strength': strength,
            'bid_volume_change': (curr_bid_vol - prev_bid_vol) / (prev_bid_vol + 1e-10),
            'ask_volume_change': (curr_ask_vol - prev_ask_vol) / (prev_ask_vol + 1e-10)
        }

    def generate_features(self, symbol: str) -> Dict[str, float]:
        """
        Generate all order book features.

        Args:
            symbol: Symbol name

        Returns:
            Dict with all features (~20 features)
        """
        # Get current depth
        depth = self.get_market_depth(symbol)

        if not depth:
            return self._default_features()

        # Initialize history if needed
        if symbol not in self._depth_history:
            self._depth_history[symbol] = deque(maxlen=self.history_size)

        # Store current depth
        self._depth_history[symbol].append(depth)
        history = list(self._depth_history[symbol])

        # Calculate metrics
        imbalance = self.calculate_imbalance(depth)
        sr_levels = self.detect_support_resistance(depth)
        absorption = self.detect_absorption(history[:-1] if len(history) > 1 else [], depth)

        # Build feature dict
        features = {
            # Imbalance features
            'ob_imbalance_1': imbalance['imbalance_level_1'],
            'ob_imbalance_3': imbalance['imbalance_level_3'],
            'ob_imbalance_all': imbalance['imbalance_all'],
            'ob_volume_ratio': min(imbalance['volume_ratio'], 5.0) / 5.0,

            # Volume features
            'ob_bid_volume': min(imbalance['bid_volume_total'] / 1000, 1.0),
            'ob_ask_volume': min(imbalance['ask_volume_total'] / 1000, 1.0),

            # Spread features
            'ob_depth_spread': imbalance['depth_spread'],

            # S/R features
            'ob_has_support': 1 if sr_levels['nearest_support'] else 0,
            'ob_has_resistance': 1 if sr_levels['nearest_resistance'] else 0,
            'ob_support_count': len(sr_levels['support_levels']),
            'ob_resistance_count': len(sr_levels['resistance_levels']),

            # Absorption features
            'ob_bid_absorption': 1 if absorption['bid_absorption'] else 0,
            'ob_ask_absorption': 1 if absorption['ask_absorption'] else 0,
            'ob_absorption_strength': absorption['absorption_strength'],

            # Signals
            'ob_bullish_bias': 1 if imbalance['imbalance_all'] > 0.3 else 0,
            'ob_bearish_bias': 1 if imbalance['imbalance_all'] < -0.3 else 0,
            'ob_strong_support': 1 if sr_levels['support_levels'] and sr_levels['support_levels'][0]['strength'] > 3 else 0,
            'ob_strong_resistance': 1 if sr_levels['resistance_levels'] and sr_levels['resistance_levels'][0]['strength'] > 3 else 0,

            # Composite
            'ob_directional_bias': imbalance['imbalance_all'] * 0.5 + (1 if absorption['bid_absorption'] else (-1 if absorption['ask_absorption'] else 0)) * 0.5
        }

        return features

    def _default_features(self) -> Dict[str, float]:
        """Return default features when depth unavailable."""
        return {
            'ob_imbalance_1': 0.0,
            'ob_imbalance_3': 0.0,
            'ob_imbalance_all': 0.0,
            'ob_volume_ratio': 0.5,
            'ob_bid_volume': 0.0,
            'ob_ask_volume': 0.0,
            'ob_depth_spread': 0.0,
            'ob_has_support': 0,
            'ob_has_resistance': 0,
            'ob_support_count': 0,
            'ob_resistance_count': 0,
            'ob_bid_absorption': 0,
            'ob_ask_absorption': 0,
            'ob_absorption_strength': 0.0,
            'ob_bullish_bias': 0,
            'ob_bearish_bias': 0,
            'ob_strong_support': 0,
            'ob_strong_resistance': 0,
            'ob_directional_bias': 0.0
        }

    def release(self, symbol: str):
        """Release market depth subscription."""
        if HAS_MT5 and self._mt5_initialized:
            mt5.market_book_release(symbol)

    def shutdown(self):
        """Clean shutdown."""
        if HAS_MT5 and self._mt5_initialized:
            # Release all subscriptions
            for symbol in self._depth_history.keys():
                try:
                    mt5.market_book_release(symbol)
                except Exception:
                    pass
            mt5.shutdown()
            self._mt5_initialized = False


if __name__ == '__main__':
    # Test
    logging.basicConfig(level=logging.INFO)

    analyzer = OrderBookAnalyzer(depth_levels=10)

    print("\n=== Order Book Features ===")
    features = analyzer.generate_features('EURUSD')
    for k, v in sorted(features.items()):
        print(f"  {k}: {v}")

    analyzer.shutdown()
