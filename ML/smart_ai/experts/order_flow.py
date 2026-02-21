"""
Order Flow & Volume Profile Analyzer
====================================
Analyzes volume patterns and order flow:
- Volume Profile: POC, VAH, VAL
- Delta Volume: Buy vs Sell pressure
- Volume Climax: Exhaustion detection
- Absorption: Large orders absorbed
- Imbalance Detection: Supply/Demand imbalances
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class VolumeProfileLevel:
    """Volume at a specific price level."""
    price: float
    volume: float
    buy_volume: float
    sell_volume: float
    delta: float  # buy - sell


@dataclass
class VolumeProfile:
    """Complete volume profile."""
    poc: float  # Point of Control - highest volume price
    vah: float  # Value Area High
    val: float  # Value Area Low
    total_volume: float
    buy_volume: float
    sell_volume: float
    delta: float
    levels: List[VolumeProfileLevel]


@dataclass
class OrderFlowAnalysis:
    """Complete order flow analysis."""
    # Volume Profile
    poc: float
    vah: float
    val: float
    price_vs_poc: float  # Distance from POC in ATR
    in_value_area: bool

    # Delta Analysis
    cumulative_delta: float
    delta_divergence: bool  # Price up but delta down or vice versa
    delta_trend: str  # "bullish", "bearish", "neutral"

    # Volume Analysis
    volume_climax: bool
    volume_trend: str  # "increasing", "decreasing", "stable"
    relative_volume: float  # Current vs average

    # Absorption
    absorption_detected: bool
    absorption_direction: Optional[str]

    # Imbalance
    buy_imbalance: bool
    sell_imbalance: bool
    stacked_imbalances: int


class OrderFlowAnalyzer:
    """
    Order Flow and Volume Profile analyzer.
    Detects institutional activity through volume patterns.
    """

    def __init__(self, profile_lookback: int = 50,
                 num_levels: int = 20,
                 value_area_pct: float = 0.70):
        """
        Initialize Order Flow analyzer.

        Args:
            profile_lookback: Bars for volume profile calculation
            num_levels: Number of price levels in profile
            value_area_pct: Percentage of volume for value area (70%)
        """
        self.profile_lookback = profile_lookback
        self.num_levels = num_levels
        self.value_area_pct = value_area_pct

        # Storage
        self._profiles: Dict[str, VolumeProfile] = {}
        self._delta_history: Dict[str, List[float]] = defaultdict(list)

        logger.info("OrderFlowAnalyzer initialized")

    def analyze(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> OrderFlowAnalysis:
        """
        Perform complete order flow analysis.

        Args:
            df: OHLCV DataFrame with 'volume' column
            symbol: Trading symbol

        Returns:
            OrderFlowAnalysis with all components
        """
        if len(df) < 20:
            return self._empty_analysis()

        # Ensure volume column exists
        if 'volume' not in df.columns or df['volume'].sum() == 0:
            df = df.copy()
            df['volume'] = 1000  # Default volume if not available

        atr = self._calculate_atr(df)
        current_price = df['close'].iloc[-1]

        # 1. Build Volume Profile
        profile = self._build_volume_profile(df)
        self._profiles[symbol] = profile

        # 2. Calculate price vs POC
        price_vs_poc = (current_price - profile.poc) / atr if atr > 0 else 0

        # 3. Check if in value area
        in_va = profile.val <= current_price <= profile.vah

        # 4. Analyze delta
        cum_delta, delta_div, delta_trend = self._analyze_delta(df, symbol)

        # 5. Analyze volume
        vol_climax, vol_trend, rel_vol = self._analyze_volume(df)

        # 6. Detect absorption
        absorption, abs_dir = self._detect_absorption(df)

        # 7. Detect imbalances
        buy_imb, sell_imb, stacked = self._detect_imbalances(df)

        return OrderFlowAnalysis(
            poc=profile.poc,
            vah=profile.vah,
            val=profile.val,
            price_vs_poc=price_vs_poc,
            in_value_area=in_va,
            cumulative_delta=cum_delta,
            delta_divergence=delta_div,
            delta_trend=delta_trend,
            volume_climax=vol_climax,
            volume_trend=vol_trend,
            relative_volume=rel_vol,
            absorption_detected=absorption,
            absorption_direction=abs_dir,
            buy_imbalance=buy_imb,
            sell_imbalance=sell_imb,
            stacked_imbalances=stacked
        )

    def get_features(self, df: pd.DataFrame, symbol: str = 'EURUSD') -> Dict[str, float]:
        """
        Get order flow features for ML model.

        Returns:
            Dict with order flow features
        """
        analysis = self.analyze(df, symbol)

        return {
            # Volume Profile features
            'of_price_vs_poc': analysis.price_vs_poc,
            'of_in_value_area': 1.0 if analysis.in_value_area else 0.0,
            'of_above_vah': 1.0 if df['close'].iloc[-1] > analysis.vah else 0.0,
            'of_below_val': 1.0 if df['close'].iloc[-1] < analysis.val else 0.0,

            # Delta features
            'of_cumulative_delta': analysis.cumulative_delta,
            'of_delta_divergence': 1.0 if analysis.delta_divergence else 0.0,
            'of_delta_bullish': 1.0 if analysis.delta_trend == 'bullish' else 0.0,
            'of_delta_bearish': 1.0 if analysis.delta_trend == 'bearish' else 0.0,

            # Volume features
            'of_volume_climax': 1.0 if analysis.volume_climax else 0.0,
            'of_volume_increasing': 1.0 if analysis.volume_trend == 'increasing' else 0.0,
            'of_volume_decreasing': 1.0 if analysis.volume_trend == 'decreasing' else 0.0,
            'of_relative_volume': analysis.relative_volume,

            # Absorption features
            'of_absorption': 1.0 if analysis.absorption_detected else 0.0,
            'of_absorption_bullish': 1.0 if analysis.absorption_direction == 'bullish' else 0.0,
            'of_absorption_bearish': 1.0 if analysis.absorption_direction == 'bearish' else 0.0,

            # Imbalance features
            'of_buy_imbalance': 1.0 if analysis.buy_imbalance else 0.0,
            'of_sell_imbalance': 1.0 if analysis.sell_imbalance else 0.0,
            'of_stacked_imbalances': float(analysis.stacked_imbalances),

            # Composite features
            'of_bullish_pressure': (
                (1.0 if analysis.delta_trend == 'bullish' else 0.0) * 0.3 +
                (1.0 if analysis.buy_imbalance else 0.0) * 0.3 +
                (1.0 if analysis.absorption_direction == 'bullish' else 0.0) * 0.4
            ),
            'of_bearish_pressure': (
                (1.0 if analysis.delta_trend == 'bearish' else 0.0) * 0.3 +
                (1.0 if analysis.sell_imbalance else 0.0) * 0.3 +
                (1.0 if analysis.absorption_direction == 'bearish' else 0.0) * 0.4
            )
        }

    def _build_volume_profile(self, df: pd.DataFrame) -> VolumeProfile:
        """Build volume profile from OHLCV data."""
        lookback = min(self.profile_lookback, len(df))
        data = df.iloc[-lookback:]

        high = data['high'].max()
        low = data['low'].min()

        if high == low:
            high = low + 0.0001

        # Create price levels
        level_size = (high - low) / self.num_levels
        levels = []
        volume_by_level = {}

        for i in range(self.num_levels):
            level_low = low + i * level_size
            level_high = level_low + level_size
            level_price = (level_low + level_high) / 2
            volume_by_level[level_price] = {
                'total': 0, 'buy': 0, 'sell': 0
            }

        # Distribute volume to levels
        for _, row in data.iterrows():
            bar_high = row['high']
            bar_low = row['low']
            bar_close = row['close']
            bar_open = row['open']
            bar_volume = row.get('volume', 1000)

            # Determine buy/sell based on close vs open
            if bar_close > bar_open:
                buy_ratio = 0.6
            elif bar_close < bar_open:
                buy_ratio = 0.4
            else:
                buy_ratio = 0.5

            # Distribute volume across touched levels
            for level_price in volume_by_level:
                level_low = level_price - level_size / 2
                level_high = level_price + level_size / 2

                if bar_low <= level_high and bar_high >= level_low:
                    # Bar touches this level
                    overlap = min(bar_high, level_high) - max(bar_low, level_low)
                    bar_range = bar_high - bar_low if bar_high > bar_low else 0.0001
                    vol_share = bar_volume * (overlap / bar_range)

                    volume_by_level[level_price]['total'] += vol_share
                    volume_by_level[level_price]['buy'] += vol_share * buy_ratio
                    volume_by_level[level_price]['sell'] += vol_share * (1 - buy_ratio)

        # Build level objects
        for price, vol_data in volume_by_level.items():
            levels.append(VolumeProfileLevel(
                price=price,
                volume=vol_data['total'],
                buy_volume=vol_data['buy'],
                sell_volume=vol_data['sell'],
                delta=vol_data['buy'] - vol_data['sell']
            ))

        # Sort by price
        levels.sort(key=lambda x: x.price)

        # Find POC (highest volume level)
        poc_level = max(levels, key=lambda x: x.volume)
        poc = poc_level.price

        # Calculate Value Area (70% of volume)
        total_volume = sum(l.volume for l in levels)
        target_volume = total_volume * self.value_area_pct

        # Start from POC and expand
        poc_idx = levels.index(poc_level)
        va_volume = poc_level.volume
        low_idx = poc_idx
        high_idx = poc_idx

        while va_volume < target_volume and (low_idx > 0 or high_idx < len(levels) - 1):
            # Check which side to expand
            low_vol = levels[low_idx - 1].volume if low_idx > 0 else 0
            high_vol = levels[high_idx + 1].volume if high_idx < len(levels) - 1 else 0

            if low_vol >= high_vol and low_idx > 0:
                low_idx -= 1
                va_volume += levels[low_idx].volume
            elif high_idx < len(levels) - 1:
                high_idx += 1
                va_volume += levels[high_idx].volume
            else:
                break

        vah = levels[high_idx].price
        val = levels[low_idx].price

        # Calculate totals
        buy_vol = sum(l.buy_volume for l in levels)
        sell_vol = sum(l.sell_volume for l in levels)

        return VolumeProfile(
            poc=poc,
            vah=vah,
            val=val,
            total_volume=total_volume,
            buy_volume=buy_vol,
            sell_volume=sell_vol,
            delta=buy_vol - sell_vol,
            levels=levels
        )

    def _analyze_delta(self, df: pd.DataFrame, symbol: str) -> Tuple[float, bool, str]:
        """Analyze delta (buy vs sell volume)."""
        # Calculate per-bar delta
        deltas = []
        for i in range(len(df)):
            row = df.iloc[i]
            vol = row.get('volume', 1000)

            # Estimate delta based on candle direction and wicks
            body = row['close'] - row['open']
            range_size = row['high'] - row['low']

            if range_size > 0:
                body_ratio = abs(body) / range_size
                if body > 0:  # Bullish
                    delta = vol * (0.5 + body_ratio * 0.3)
                else:  # Bearish
                    delta = -vol * (0.5 + body_ratio * 0.3)
            else:
                delta = 0

            deltas.append(delta)

        # Cumulative delta
        cum_delta = sum(deltas[-20:]) / max(df['volume'].iloc[-20:].mean(), 1)

        # Store history
        self._delta_history[symbol].append(cum_delta)
        if len(self._delta_history[symbol]) > 100:
            self._delta_history[symbol] = self._delta_history[symbol][-100:]

        # Delta divergence: price going one way, delta going other
        price_change = df['close'].iloc[-1] - df['close'].iloc[-10]
        delta_change = sum(deltas[-10:])

        divergence = (price_change > 0 and delta_change < 0) or \
                    (price_change < 0 and delta_change > 0)

        # Delta trend
        recent_delta = sum(deltas[-5:])
        if recent_delta > df['volume'].iloc[-5:].mean() * 0.1:
            trend = 'bullish'
        elif recent_delta < -df['volume'].iloc[-5:].mean() * 0.1:
            trend = 'bearish'
        else:
            trend = 'neutral'

        return cum_delta, divergence, trend

    def _analyze_volume(self, df: pd.DataFrame) -> Tuple[bool, str, float]:
        """Analyze volume patterns."""
        if 'volume' not in df.columns:
            return False, 'stable', 1.0

        volumes = df['volume'].values
        avg_volume = np.mean(volumes[-20:])
        current_volume = volumes[-1]

        # Relative volume
        rel_vol = current_volume / avg_volume if avg_volume > 0 else 1.0

        # Volume climax (extreme volume)
        vol_std = np.std(volumes[-20:])
        climax = current_volume > avg_volume + 2 * vol_std

        # Volume trend
        recent_avg = np.mean(volumes[-5:])
        older_avg = np.mean(volumes[-20:-5])

        if recent_avg > older_avg * 1.2:
            trend = 'increasing'
        elif recent_avg < older_avg * 0.8:
            trend = 'decreasing'
        else:
            trend = 'stable'

        return climax, trend, rel_vol

    def _detect_absorption(self, df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        """Detect absorption (large orders absorbed without price move)."""
        if len(df) < 10 or 'volume' not in df.columns:
            return False, None

        # Look at recent bars
        recent = df.iloc[-5:]

        # High volume but small price change = absorption
        high_volume = recent['volume'].mean() > df['volume'].iloc[-20:].mean() * 1.5
        small_move = abs(recent['close'].iloc[-1] - recent['open'].iloc[0]) < \
                    (recent['high'].max() - recent['low'].min()) * 0.3

        if high_volume and small_move:
            # Determine direction based on where absorption happened
            if recent['low'].min() < df['low'].iloc[-10:-5].min():
                return True, 'bullish'  # Absorption at lows = bullish
            elif recent['high'].max() > df['high'].iloc[-10:-5].max():
                return True, 'bearish'  # Absorption at highs = bearish

        return False, None

    def _detect_imbalances(self, df: pd.DataFrame) -> Tuple[bool, bool, int]:
        """Detect buy/sell imbalances."""
        if len(df) < 5:
            return False, False, 0

        recent = df.iloc[-5:]
        buy_count = 0
        sell_count = 0

        for _, row in recent.iterrows():
            body = row['close'] - row['open']
            range_size = row['high'] - row['low']

            if range_size > 0:
                body_ratio = body / range_size
                if body_ratio > 0.6:  # Strong bullish
                    buy_count += 1
                elif body_ratio < -0.6:  # Strong bearish
                    sell_count += 1

        buy_imbalance = buy_count >= 3
        sell_imbalance = sell_count >= 3
        stacked = max(buy_count, sell_count) if buy_count >= 3 or sell_count >= 3 else 0

        return buy_imbalance, sell_imbalance, stacked

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """Calculate ATR."""
        if len(df) < period:
            return df['high'].iloc[-1] - df['low'].iloc[-1]

        high = df['high'].values
        low = df['low'].values
        close = df['close'].values

        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(abs(high[1:] - close[:-1]),
                                 abs(low[1:] - close[:-1])))

        return np.mean(tr[-period:])

    def _empty_analysis(self) -> OrderFlowAnalysis:
        """Return empty analysis."""
        return OrderFlowAnalysis(
            poc=0.0,
            vah=0.0,
            val=0.0,
            price_vs_poc=0.0,
            in_value_area=True,
            cumulative_delta=0.0,
            delta_divergence=False,
            delta_trend='neutral',
            volume_climax=False,
            volume_trend='stable',
            relative_volume=1.0,
            absorption_detected=False,
            absorption_direction=None,
            buy_imbalance=False,
            sell_imbalance=False,
            stacked_imbalances=0
        )
