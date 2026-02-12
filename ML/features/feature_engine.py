"""
ProTrendEA ML - Feature Engineering Module
Transforms raw indicator data into ML-ready features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime


class FeatureEngine:
    """
    Creates 50+ derived features from raw indicator data for ML models.
    """

    # Raw feature names (from MQL5)
    RAW_FEATURES = [
        'ema_fast', 'ema_medium', 'ema_slow', 'ema_fast_prev', 'ema_medium_prev',
        'adx_value', 'adx_plus_di', 'adx_minus_di',
        'rsi_value', 'rsi_prev',
        'macd_main', 'macd_signal', 'macd_histogram', 'macd_hist_prev',
        'bb_upper', 'bb_middle', 'bb_lower',
        'atr_value', 'price_close', 'price_high', 'price_low'
    ]

    def __init__(self):
        self.feature_names = []
        self._build_feature_names()

    def _build_feature_names(self):
        """Build list of all feature names"""
        self.feature_names = self.RAW_FEATURES.copy()

        # Add derived feature names
        derived = [
            # EMA features
            'ema_fast_medium_diff', 'ema_medium_slow_diff', 'ema_fast_slow_diff',
            'price_above_ema_fast', 'price_above_ema_medium', 'price_above_ema_slow',
            'ema_alignment_score', 'ema_fast_slope', 'ema_medium_slope',

            # ADX features
            'adx_normalized', 'di_spread', 'di_ratio', 'adx_trend_strength',

            # RSI features
            'rsi_normalized', 'rsi_momentum', 'rsi_zone', 'rsi_oversold', 'rsi_overbought',

            # MACD features
            'macd_normalized', 'macd_histogram_momentum', 'macd_above_zero',
            'macd_cross_up', 'macd_cross_down',

            # Bollinger features
            'bb_width', 'bb_position', 'bb_squeeze', 'price_bb_upper_dist', 'price_bb_lower_dist',

            # Volatility features
            'atr_normalized', 'volatility_regime',

            # Price action features
            'candle_body', 'candle_range', 'candle_upper_wick', 'candle_lower_wick',

            # Time features
            'hour_sin', 'hour_cos', 'day_sin', 'day_cos',

            # Confluence features (from original system)
            'confluence_ema', 'confluence_adx', 'confluence_rsi', 'confluence_macd'
        ]

        self.feature_names.extend(derived)

    def create_features(self, raw_data: Dict[str, float],
                        timestamp: Optional[datetime] = None) -> np.ndarray:
        """
        Transform raw indicator data into ML features.

        Args:
            raw_data: Dictionary with raw indicator values
            timestamp: Optional timestamp for time features

        Returns:
            numpy array of features
        """
        features = {}

        # Copy raw features
        for name in self.RAW_FEATURES:
            features[name] = raw_data.get(name, 0.0)

        # Extract values for calculations
        ema_fast = features['ema_fast']
        ema_medium = features['ema_medium']
        ema_slow = features['ema_slow']
        ema_fast_prev = features['ema_fast_prev']
        ema_medium_prev = features['ema_medium_prev']

        adx = features['adx_value']
        plus_di = features['adx_plus_di']
        minus_di = features['adx_minus_di']

        rsi = features['rsi_value']
        rsi_prev = features['rsi_prev']

        macd_main = features['macd_main']
        macd_signal = features['macd_signal']
        macd_hist = features['macd_histogram']
        macd_hist_prev = features['macd_hist_prev']

        bb_upper = features['bb_upper']
        bb_middle = features['bb_middle']
        bb_lower = features['bb_lower']

        atr = features['atr_value']
        price = features['price_close']
        high = features['price_high']
        low = features['price_low']

        # Avoid division by zero
        atr = max(atr, 1e-10)
        price = max(price, 1e-10)
        bb_range = max(bb_upper - bb_lower, 1e-10)

        # ========== EMA Features ==========
        # EMA differences normalized by ATR
        features['ema_fast_medium_diff'] = (ema_fast - ema_medium) / atr
        features['ema_medium_slow_diff'] = (ema_medium - ema_slow) / atr
        features['ema_fast_slow_diff'] = (ema_fast - ema_slow) / atr

        # Price position relative to EMAs
        features['price_above_ema_fast'] = 1.0 if price > ema_fast else 0.0
        features['price_above_ema_medium'] = 1.0 if price > ema_medium else 0.0
        features['price_above_ema_slow'] = 1.0 if price > ema_slow else 0.0

        # EMA alignment score (-3 to +3)
        alignment = 0
        if ema_fast > ema_medium: alignment += 1
        if ema_medium > ema_slow: alignment += 1
        if price > ema_fast: alignment += 1
        if ema_fast < ema_medium: alignment -= 1
        if ema_medium < ema_slow: alignment -= 1
        if price < ema_fast: alignment -= 1
        features['ema_alignment_score'] = alignment / 3.0  # Normalize to [-1, 1]

        # EMA slopes
        features['ema_fast_slope'] = (ema_fast - ema_fast_prev) / atr
        features['ema_medium_slope'] = (ema_medium - ema_medium_prev) / atr

        # ========== ADX Features ==========
        features['adx_normalized'] = adx / 100.0
        features['di_spread'] = (plus_di - minus_di) / 100.0
        features['di_ratio'] = plus_di / max(minus_di, 1.0) if plus_di > minus_di else -minus_di / max(plus_di, 1.0)
        features['di_ratio'] = np.clip(features['di_ratio'], -5, 5) / 5.0  # Normalize
        features['adx_trend_strength'] = adx / 50.0  # >1 = strong trend

        # ========== RSI Features ==========
        features['rsi_normalized'] = (rsi - 50) / 50.0  # [-1, 1]
        features['rsi_momentum'] = (rsi - rsi_prev) / 100.0

        # RSI zone: -1 = oversold, 0 = neutral, 1 = overbought
        if rsi < 30:
            features['rsi_zone'] = -1.0
        elif rsi > 70:
            features['rsi_zone'] = 1.0
        else:
            features['rsi_zone'] = (rsi - 50) / 20.0  # Gradual between -1 and 1

        features['rsi_oversold'] = 1.0 if rsi < 30 else 0.0
        features['rsi_overbought'] = 1.0 if rsi > 70 else 0.0

        # ========== MACD Features ==========
        features['macd_normalized'] = macd_main / atr if atr > 0 else 0
        features['macd_histogram_momentum'] = (macd_hist - macd_hist_prev) / atr if atr > 0 else 0
        features['macd_above_zero'] = 1.0 if macd_main > 0 else 0.0
        features['macd_cross_up'] = 1.0 if (macd_hist > 0 and macd_hist_prev <= 0) else 0.0
        features['macd_cross_down'] = 1.0 if (macd_hist < 0 and macd_hist_prev >= 0) else 0.0

        # ========== Bollinger Features ==========
        features['bb_width'] = (bb_upper - bb_lower) / bb_middle if bb_middle > 0 else 0
        features['bb_position'] = (price - bb_lower) / bb_range  # 0 to 1
        features['bb_squeeze'] = 1.0 if features['bb_width'] < 0.02 else 0.0
        features['price_bb_upper_dist'] = (bb_upper - price) / atr
        features['price_bb_lower_dist'] = (price - bb_lower) / atr

        # ========== Volatility Features ==========
        features['atr_normalized'] = atr / price  # ATR as % of price
        features['volatility_regime'] = 1.0 if features['bb_width'] > 0.03 else (0.0 if features['bb_width'] < 0.015 else 0.5)

        # ========== Price Action Features ==========
        candle_open = raw_data.get('price_open', price)  # Fallback to close
        features['candle_body'] = (price - candle_open) / atr
        features['candle_range'] = (high - low) / atr
        features['candle_upper_wick'] = (high - max(price, candle_open)) / atr
        features['candle_lower_wick'] = (min(price, candle_open) - low) / atr

        # ========== Time Features ==========
        if timestamp is None:
            timestamp = datetime.now()

        hour = timestamp.hour
        day = timestamp.weekday()

        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        features['day_sin'] = np.sin(2 * np.pi * day / 7)
        features['day_cos'] = np.cos(2 * np.pi * day / 7)

        # ========== Confluence Features (matching MQL5 logic) ==========
        # EMA confluence
        if ema_fast > ema_medium > ema_slow:
            features['confluence_ema'] = 1.0
        elif ema_fast < ema_medium < ema_slow:
            features['confluence_ema'] = -1.0
        elif ema_fast > ema_medium:
            features['confluence_ema'] = 0.5
        elif ema_fast < ema_medium:
            features['confluence_ema'] = -0.5
        else:
            features['confluence_ema'] = 0.0

        # ADX confluence
        if adx > 25 and plus_di > minus_di:
            features['confluence_adx'] = 1.0
        elif adx > 25 and minus_di > plus_di:
            features['confluence_adx'] = -1.0
        elif adx > 20:
            features['confluence_adx'] = 0.5 if plus_di > minus_di else -0.5
        else:
            features['confluence_adx'] = 0.0

        # RSI confluence
        if 30 <= rsi <= 75:
            features['confluence_rsi'] = 0.5 if rsi > 50 else -0.5
        elif rsi < 30:
            features['confluence_rsi'] = -1.0  # Oversold
        else:
            features['confluence_rsi'] = 1.0  # Overbought

        # MACD confluence
        if macd_main > macd_signal and macd_hist > 0:
            features['confluence_macd'] = 1.0
        elif macd_main < macd_signal and macd_hist < 0:
            features['confluence_macd'] = -1.0
        else:
            features['confluence_macd'] = 0.0

        # Build feature vector
        feature_vector = [features.get(name, 0.0) for name in self.feature_names]

        return np.array(feature_vector, dtype=np.float32)

    def create_features_batch(self, raw_data_list: List[Dict[str, float]],
                              timestamps: Optional[List[datetime]] = None) -> np.ndarray:
        """
        Create features for multiple data points (for sequence models).

        Args:
            raw_data_list: List of raw indicator dictionaries
            timestamps: Optional list of timestamps

        Returns:
            2D numpy array of shape (n_samples, n_features)
        """
        if timestamps is None:
            timestamps = [None] * len(raw_data_list)

        features = []
        for raw_data, ts in zip(raw_data_list, timestamps):
            features.append(self.create_features(raw_data, ts))

        return np.array(features)

    def parse_mql5_features(self, feature_array: List[float]) -> Dict[str, float]:
        """
        Parse feature array received from MQL5 into dictionary.

        Args:
            feature_array: List of raw feature values from MQL5

        Returns:
            Dictionary mapping feature names to values
        """
        if len(feature_array) != len(self.RAW_FEATURES):
            raise ValueError(f"Expected {len(self.RAW_FEATURES)} features, got {len(feature_array)}")

        return dict(zip(self.RAW_FEATURES, feature_array))

    def get_feature_count(self) -> int:
        """Get total number of features"""
        return len(self.feature_names)

    def get_feature_names(self) -> List[str]:
        """Get list of all feature names"""
        return self.feature_names.copy()


class SequenceBuilder:
    """
    Builds sequences of features for LSTM and Transformer models.
    """

    def __init__(self, sequence_length: int = 60):
        self.sequence_length = sequence_length
        self.feature_engine = FeatureEngine()
        self.buffers: Dict[str, List[np.ndarray]] = {}

    def add_features(self, symbol: str, features: np.ndarray) -> bool:
        """
        Add features to buffer and check if sequence is ready.

        Args:
            symbol: Trading symbol
            features: Feature vector

        Returns:
            True if sequence is ready (buffer full)
        """
        if symbol not in self.buffers:
            self.buffers[symbol] = []

        self.buffers[symbol].append(features)

        # Keep only last sequence_length
        if len(self.buffers[symbol]) > self.sequence_length:
            self.buffers[symbol] = self.buffers[symbol][-self.sequence_length:]

        return len(self.buffers[symbol]) >= self.sequence_length

    def get_sequence(self, symbol: str) -> Optional[np.ndarray]:
        """
        Get sequence for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            3D numpy array of shape (1, sequence_length, n_features) or None
        """
        if symbol not in self.buffers or len(self.buffers[symbol]) < self.sequence_length:
            return None

        sequence = np.array(self.buffers[symbol][-self.sequence_length:])
        return sequence.reshape(1, self.sequence_length, -1)

    def get_current_features(self, symbol: str) -> Optional[np.ndarray]:
        """
        Get current (latest) features for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            2D numpy array of shape (1, n_features) or None
        """
        if symbol not in self.buffers or len(self.buffers[symbol]) == 0:
            return None

        return self.buffers[symbol][-1].reshape(1, -1)

    def clear_buffer(self, symbol: str):
        """Clear buffer for a symbol"""
        if symbol in self.buffers:
            self.buffers[symbol] = []

    def clear_all(self):
        """Clear all buffers"""
        self.buffers = {}
