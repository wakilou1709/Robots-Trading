"""
Elite Labeling System - Professional ICT/SMC Trading Strategies
===============================================================
Advanced labeling based on Inner Circle Trader (ICT) and Smart Money Concepts.

Key features:
- Killzones (London Open, NY Open, Asia session)
- Optimal Trade Entry (OTE) zones (61.8%-78.6% Fibonacci)
- Breaker Blocks and Mitigation Blocks
- Premium/Discount zones
- Liquidity sweep detection
- Order Flow imbalances
- Institutional candle patterns

Author: ProTrendEA Elite Trading System
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MarketBias(Enum):
    """Market bias based on higher timeframe structure."""
    BULLISH = 1
    BEARISH = -1
    NEUTRAL = 0


class SessionType(Enum):
    """Trading session types."""
    ASIAN = "asian"
    LONDON = "london"
    NEW_YORK = "ny"
    LONDON_NY_OVERLAP = "overlap"
    OFF_HOURS = "off"


@dataclass
class KillzoneConfig:
    """ICT Killzone configuration."""
    # UTC times
    ASIAN_START = 0
    ASIAN_END = 8
    LONDON_OPEN_START = 7
    LONDON_OPEN_END = 10
    LONDON_CLOSE_START = 15
    LONDON_CLOSE_END = 17
    NY_OPEN_START = 12
    NY_OPEN_END = 15
    NY_LUNCH_START = 16
    NY_LUNCH_END = 18


class EliteLabeler:
    """
    Elite labeling system using ICT concepts.

    Generates high-probability trade setups based on:
    1. Killzone timing (trade only during optimal hours)
    2. Displacement + Fair Value Gap (FVG)
    3. Order Block reaction
    4. Liquidity sweep before entry
    5. Optimal Trade Entry (OTE) zone
    6. Premium/Discount zones
    """

    def __init__(self,
                 min_rr: float = 2.5,
                 killzone_only: bool = True,
                 require_liquidity_sweep: bool = True,
                 ote_zone: Tuple[float, float] = (0.618, 0.786),
                 atr_period: int = 14):
        """
        Initialize Elite Labeler.

        Args:
            min_rr: Minimum Risk/Reward ratio (ICT recommends 2.5-3.0)
            killzone_only: Only label trades during killzones
            require_liquidity_sweep: Require liquidity grab before entry
            ote_zone: Fibonacci retracement zone for OTE (default 61.8%-78.6%)
            atr_period: ATR calculation period
        """
        self.min_rr = min_rr
        self.killzone_only = killzone_only
        self.require_liquidity_sweep = require_liquidity_sweep
        self.ote_zone = ote_zone
        self.atr_period = atr_period

    def create_elite_labels(self, df: pd.DataFrame,
                           forward_periods: int = 15,
                           pair: str = "EURUSD") -> pd.DataFrame:
        """
        Create elite labels using ICT methodology.

        Args:
            df: DataFrame with OHLCV data
            forward_periods: Bars to look ahead for trade outcome
            pair: Currency pair (affects session quality)

        Returns:
            DataFrame with elite labels and features
        """
        df = df.copy()
        logger.info(f"Creating elite labels for {pair}...")

        # Step 1: Calculate ATR
        df['atr'] = self._calculate_atr(df)

        # Step 2: Add ICT features
        df = self._add_killzones(df)
        df = self._add_market_structure(df)
        df = self._add_order_blocks(df)
        df = self._add_fair_value_gaps(df)
        df = self._add_liquidity_levels(df)
        df = self._add_premium_discount_zones(df)
        df = self._add_ote_zones(df)
        df = self._add_breaker_blocks(df)
        df = self._add_institutional_candles(df)
        df = self._add_displacement(df)

        # Step 3: Identify high-probability setups
        df = self._identify_elite_setups(df, forward_periods)

        # Step 4: Create final labels based on RR
        df = self._create_rr_labels(df, forward_periods)

        # Step 5: Apply killzone filter if enabled
        if self.killzone_only:
            df = self._apply_killzone_filter(df)

        # Log statistics
        self._log_label_stats(df)

        return df

    def _calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Calculate ATR."""
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)

        tr = pd.concat([
            high - low,
            (high - close).abs(),
            (low - close).abs()
        ], axis=1).max(axis=1)

        return tr.rolling(self.atr_period).mean()

    def _add_killzones(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ICT Killzone detection."""
        if not hasattr(df.index, 'hour'):
            try:
                df.index = pd.to_datetime(df.index)
            except:
                df['killzone'] = 'off'
                df['killzone_quality'] = 0.3
                return df

        hours = df.index.hour

        # Killzone classification
        df['killzone'] = 'off'
        df['killzone_quality'] = 0.3

        # Asian session
        asian = (hours >= KillzoneConfig.ASIAN_START) & (hours < KillzoneConfig.ASIAN_END)
        df.loc[asian, 'killzone'] = 'asian'
        df.loc[asian, 'killzone_quality'] = 0.5

        # London Open Killzone (highest probability)
        london_open = (hours >= KillzoneConfig.LONDON_OPEN_START) & (hours < KillzoneConfig.LONDON_OPEN_END)
        df.loc[london_open, 'killzone'] = 'london_open'
        df.loc[london_open, 'killzone_quality'] = 1.0

        # London Close
        london_close = (hours >= KillzoneConfig.LONDON_CLOSE_START) & (hours < KillzoneConfig.LONDON_CLOSE_END)
        df.loc[london_close, 'killzone'] = 'london_close'
        df.loc[london_close, 'killzone_quality'] = 0.7

        # NY Open Killzone (high probability)
        ny_open = (hours >= KillzoneConfig.NY_OPEN_START) & (hours < KillzoneConfig.NY_OPEN_END)
        df.loc[ny_open, 'killzone'] = 'ny_open'
        df.loc[ny_open, 'killzone_quality'] = 0.95

        # NY Lunch (avoid)
        ny_lunch = (hours >= KillzoneConfig.NY_LUNCH_START) & (hours < KillzoneConfig.NY_LUNCH_END)
        df.loc[ny_lunch, 'killzone'] = 'ny_lunch'
        df.loc[ny_lunch, 'killzone_quality'] = 0.2

        return df

    def _add_market_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add advanced market structure analysis.

        Identifies:
        - Swing Highs/Lows
        - Break of Structure (BOS)
        - Change of Character (CHoCH)
        - Market structure shift
        """
        lookback = 5

        # Swing points
        df['swing_high'] = 0.0
        df['swing_low'] = 0.0

        for i in range(lookback, len(df) - lookback):
            # Swing High
            if df.iloc[i]['high'] == df.iloc[i-lookback:i+lookback+1]['high'].max():
                df.iloc[i, df.columns.get_loc('swing_high')] = df.iloc[i]['high']
            # Swing Low
            if df.iloc[i]['low'] == df.iloc[i-lookback:i+lookback+1]['low'].min():
                df.iloc[i, df.columns.get_loc('swing_low')] = df.iloc[i]['low']

        # Market Structure
        df['ms_bias'] = 0  # 1=bullish, -1=bearish, 0=neutral
        df['bos_bull'] = 0.0
        df['bos_bear'] = 0.0
        df['choch'] = 0.0

        last_swing_high = df['high'].iloc[0]
        last_swing_low = df['low'].iloc[0]
        prev_swing_high = last_swing_high
        prev_swing_low = last_swing_low
        current_bias = 0

        for i in range(lookback, len(df)):
            # Update swing points
            if df.iloc[i]['swing_high'] > 0:
                prev_swing_high = last_swing_high
                last_swing_high = df.iloc[i]['swing_high']
            if df.iloc[i]['swing_low'] > 0:
                prev_swing_low = last_swing_low
                last_swing_low = df.iloc[i]['swing_low']

            # Break of Structure - Bullish
            if df.iloc[i]['close'] > last_swing_high:
                df.iloc[i, df.columns.get_loc('bos_bull')] = 1.0
                if current_bias == -1:  # Was bearish
                    df.iloc[i, df.columns.get_loc('choch')] = 1.0  # Change of character
                current_bias = 1

            # Break of Structure - Bearish
            if df.iloc[i]['close'] < last_swing_low:
                df.iloc[i, df.columns.get_loc('bos_bear')] = 1.0
                if current_bias == 1:  # Was bullish
                    df.iloc[i, df.columns.get_loc('choch')] = -1.0  # Change of character
                current_bias = -1

            df.iloc[i, df.columns.get_loc('ms_bias')] = current_bias

        # Higher Highs / Lower Lows
        df['hh'] = (df['swing_high'] > df['swing_high'].shift(1).where(df['swing_high'].shift(1) > 0).ffill()).astype(float)
        df['ll'] = (df['swing_low'] < df['swing_low'].shift(1).where(df['swing_low'].shift(1) > 0).ffill()).astype(float)
        df['hl'] = (df['swing_low'] > df['swing_low'].shift(1).where(df['swing_low'].shift(1) > 0).ffill()).astype(float)
        df['lh'] = (df['swing_high'] < df['swing_high'].shift(1).where(df['swing_high'].shift(1) > 0).ffill()).astype(float)

        return df

    def _add_order_blocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add ICT Order Block detection.

        Bullish OB: Last bearish candle before displacement up
        Bearish OB: Last bullish candle before displacement down
        """
        atr = df['atr']
        df['bullish_ob'] = 0.0
        df['bearish_ob'] = 0.0
        df['ob_in_play_bull'] = 0.0
        df['ob_in_play_bear'] = 0.0
        df['ob_strength'] = 0.0

        # Detect candle direction
        bullish_candle = df['close'] > df['open']
        bearish_candle = df['close'] < df['open']

        for i in range(3, len(df) - 3):
            current_atr = atr.iloc[i]
            if current_atr == 0 or pd.isna(current_atr):
                continue

            # Displacement detection (strong move > 2 ATR in 3 candles)
            move_up = df.iloc[i+1:i+4]['close'].max() - df.iloc[i]['close']
            move_down = df.iloc[i]['close'] - df.iloc[i+1:i+4]['close'].min()

            # Bullish Order Block
            if bearish_candle.iloc[i] and move_up > 2 * current_atr:
                df.iloc[i, df.columns.get_loc('bullish_ob')] = df.iloc[i]['low']
                df.iloc[i, df.columns.get_loc('ob_strength')] = min(move_up / current_atr, 5.0)

            # Bearish Order Block
            if bullish_candle.iloc[i] and move_down > 2 * current_atr:
                df.iloc[i, df.columns.get_loc('bearish_ob')] = df.iloc[i]['high']
                df.iloc[i, df.columns.get_loc('ob_strength')] = -min(move_down / current_atr, 5.0)

        # Mark OBs that are still "in play" (price hasn't returned yet)
        last_bull_ob = 0
        last_bear_ob = float('inf')

        for i in range(len(df)):
            if df.iloc[i]['bullish_ob'] > 0:
                last_bull_ob = df.iloc[i]['bullish_ob']
            if df.iloc[i]['bearish_ob'] > 0:
                last_bear_ob = df.iloc[i]['bearish_ob']

            # Check if OB is still valid
            if last_bull_ob > 0 and df.iloc[i]['low'] > last_bull_ob * 0.999:
                df.iloc[i, df.columns.get_loc('ob_in_play_bull')] = 1.0
            if last_bear_ob < float('inf') and df.iloc[i]['high'] < last_bear_ob * 1.001:
                df.iloc[i, df.columns.get_loc('ob_in_play_bear')] = 1.0

        return df

    def _add_fair_value_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Fair Value Gap (FVG) / Imbalance detection.

        Bullish FVG: Gap between candle[i-2].high and candle[i].low
        Bearish FVG: Gap between candle[i-2].low and candle[i].high
        """
        atr = df['atr']
        df['bullish_fvg'] = 0.0
        df['bearish_fvg'] = 0.0
        df['fvg_size'] = 0.0
        df['in_fvg_zone'] = 0.0

        for i in range(2, len(df)):
            current_atr = atr.iloc[i]
            if current_atr == 0 or pd.isna(current_atr):
                continue

            # Bullish FVG
            gap_up = df.iloc[i]['low'] - df.iloc[i-2]['high']
            if gap_up > current_atr * 0.3:  # Significant gap
                df.iloc[i, df.columns.get_loc('bullish_fvg')] = 1.0
                df.iloc[i, df.columns.get_loc('fvg_size')] = gap_up / current_atr

            # Bearish FVG
            gap_down = df.iloc[i-2]['low'] - df.iloc[i]['high']
            if gap_down > current_atr * 0.3:
                df.iloc[i, df.columns.get_loc('bearish_fvg')] = 1.0
                df.iloc[i, df.columns.get_loc('fvg_size')] = -gap_down / current_atr

        # Check if price is currently in FVG zone
        for i in range(10, len(df)):
            recent_bull_fvg = df.iloc[i-10:i]['bullish_fvg'].sum() > 0
            recent_bear_fvg = df.iloc[i-10:i]['bearish_fvg'].sum() > 0

            if recent_bull_fvg or recent_bear_fvg:
                df.iloc[i, df.columns.get_loc('in_fvg_zone')] = 1.0 if recent_bull_fvg else -1.0

        return df

    def _add_liquidity_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add liquidity level detection.

        Identifies:
        - Equal highs/lows (liquidity pools)
        - Previous day/week high/low
        - Liquidity sweeps (stop hunts)
        """
        atr = df['atr']
        df['equal_highs'] = 0.0
        df['equal_lows'] = 0.0
        df['liquidity_above'] = 0.0
        df['liquidity_below'] = 0.0
        df['liquidity_swept'] = 0.0

        lookback = 30
        tolerance_mult = 0.3  # Tolerance in ATR

        for i in range(lookback, len(df)):
            current_atr = atr.iloc[i]
            if current_atr == 0 or pd.isna(current_atr):
                continue

            tolerance = current_atr * tolerance_mult
            recent_highs = df.iloc[i-lookback:i]['high']
            recent_lows = df.iloc[i-lookback:i]['low']

            # Equal Highs detection
            max_high = recent_highs.max()
            equal_high_count = ((recent_highs - max_high).abs() < tolerance).sum()
            if equal_high_count >= 2:
                df.iloc[i, df.columns.get_loc('equal_highs')] = equal_high_count
                df.iloc[i, df.columns.get_loc('liquidity_above')] = (max_high - df.iloc[i]['close']) / current_atr

            # Equal Lows detection
            min_low = recent_lows.min()
            equal_low_count = ((recent_lows - min_low).abs() < tolerance).sum()
            if equal_low_count >= 2:
                df.iloc[i, df.columns.get_loc('equal_lows')] = equal_low_count
                df.iloc[i, df.columns.get_loc('liquidity_below')] = (df.iloc[i]['close'] - min_low) / current_atr

            # Liquidity Sweep detection
            if i > 0:
                # Swept above (took out equal highs and reversed)
                if df.iloc[i-1]['high'] > max_high and df.iloc[i]['close'] < max_high:
                    df.iloc[i, df.columns.get_loc('liquidity_swept')] = 1.0  # Bearish after sweep
                # Swept below
                if df.iloc[i-1]['low'] < min_low and df.iloc[i]['close'] > min_low:
                    df.iloc[i, df.columns.get_loc('liquidity_swept')] = -1.0  # Bullish after sweep

        return df

    def _add_premium_discount_zones(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Premium/Discount zone calculation.

        Premium: Above 50% of range (sell zone)
        Discount: Below 50% of range (buy zone)
        """
        lookback = 50

        df['range_high'] = df['high'].rolling(lookback).max()
        df['range_low'] = df['low'].rolling(lookback).min()
        df['range_equilibrium'] = (df['range_high'] + df['range_low']) / 2

        # Premium/Discount position (0 = equilibrium, 1 = premium, -1 = discount)
        range_size = df['range_high'] - df['range_low']
        df['pd_zone'] = (df['close'] - df['range_equilibrium']) / (range_size / 2).replace(0, np.nan)
        df['pd_zone'] = df['pd_zone'].fillna(0).clip(-1, 1)

        # Binary flags
        df['in_premium'] = (df['pd_zone'] > 0.5).astype(float)
        df['in_discount'] = (df['pd_zone'] < -0.5).astype(float)
        df['at_equilibrium'] = (df['pd_zone'].abs() < 0.2).astype(float)

        return df

    def _add_ote_zones(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Optimal Trade Entry (OTE) zone detection.

        OTE is the 61.8%-78.6% Fibonacci retracement zone.
        """
        lookback = 20

        df['ote_bull'] = 0.0
        df['ote_bear'] = 0.0
        df['fib_level'] = 0.0

        for i in range(lookback, len(df)):
            window = df.iloc[i-lookback:i+1]
            high = window['high'].max()
            low = window['low'].min()
            range_size = high - low

            if range_size == 0:
                continue

            current_price = df.iloc[i]['close']

            # Calculate Fibonacci levels
            fib_382 = high - range_size * 0.382
            fib_50 = high - range_size * 0.5
            fib_618 = high - range_size * 0.618
            fib_786 = high - range_size * 0.786

            # Check if in OTE zone for bullish setup (buying in discount)
            if fib_786 <= current_price <= fib_618:
                df.iloc[i, df.columns.get_loc('ote_bull')] = 1.0

            # Check if in OTE zone for bearish setup (selling in premium)
            fib_618_up = low + range_size * 0.618
            fib_786_up = low + range_size * 0.786
            if fib_618_up <= current_price <= fib_786_up:
                df.iloc[i, df.columns.get_loc('ote_bear')] = 1.0

            # Store current Fibonacci level
            fib_level = (high - current_price) / range_size
            df.iloc[i, df.columns.get_loc('fib_level')] = fib_level

        return df

    def _add_breaker_blocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Breaker Block detection.

        Breaker Block: Order Block that failed and got broken through.
        When price returns to it, it acts as support/resistance.
        """
        df['breaker_bull'] = 0.0
        df['breaker_bear'] = 0.0

        # Find failed Order Blocks
        for i in range(10, len(df)):
            # Bullish breaker: previous bearish OB that got broken to upside
            if df.iloc[i-5:i]['bearish_ob'].sum() > 0:
                ob_level = df.iloc[i-5:i][df.iloc[i-5:i]['bearish_ob'] > 0]['bearish_ob'].iloc[-1]
                if df.iloc[i]['close'] > ob_level:
                    df.iloc[i, df.columns.get_loc('breaker_bull')] = 1.0

            # Bearish breaker: previous bullish OB that got broken to downside
            if df.iloc[i-5:i]['bullish_ob'].sum() > 0:
                ob_level = df.iloc[i-5:i][df.iloc[i-5:i]['bullish_ob'] > 0]['bullish_ob'].iloc[-1]
                if df.iloc[i]['close'] < ob_level:
                    df.iloc[i, df.columns.get_loc('breaker_bear')] = 1.0

        return df

    def _add_institutional_candles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add institutional candle patterns.

        Detects:
        - Large range candles (institutional participation)
        - Rejection wicks
        - Engulfing patterns
        - Inside bars
        """
        atr = df['atr']

        body = (df['close'] - df['open']).abs()
        full_range = df['high'] - df['low']
        upper_wick = df['high'] - df[['close', 'open']].max(axis=1)
        lower_wick = df[['close', 'open']].min(axis=1) - df['low']

        # Body ratio
        df['body_ratio'] = body / full_range.replace(0, np.nan)
        df['body_ratio'] = df['body_ratio'].fillna(0.5)

        # Large range candle (institutional)
        df['large_range'] = (full_range > 1.5 * atr).astype(float)

        # Rejection wicks
        df['bull_rejection'] = ((lower_wick > 2 * body) & (df['body_ratio'] < 0.3)).astype(float)
        df['bear_rejection'] = ((upper_wick > 2 * body) & (df['body_ratio'] < 0.3)).astype(float)

        # Engulfing
        prev_body = (df['close'].shift(1) - df['open'].shift(1))
        curr_body = df['close'] - df['open']

        df['bullish_engulfing'] = (
            (prev_body < 0) & (curr_body > 0) &
            (df['open'] < df['close'].shift(1)) & (df['close'] > df['open'].shift(1))
        ).astype(float)

        df['bearish_engulfing'] = (
            (prev_body > 0) & (curr_body < 0) &
            (df['open'] > df['close'].shift(1)) & (df['close'] < df['open'].shift(1))
        ).astype(float)

        # Inside bar
        df['inside_bar'] = (
            (df['high'] < df['high'].shift(1)) & (df['low'] > df['low'].shift(1))
        ).astype(float)

        return df

    def _add_displacement(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add displacement detection.

        Displacement: Strong, fast move showing institutional activity.
        """
        atr = df['atr']

        # 3-bar displacement
        move_3 = df['close'] - df['close'].shift(3)
        df['displacement_bull'] = (move_3 > 2 * atr).astype(float)
        df['displacement_bear'] = (move_3 < -2 * atr).astype(float)

        # Displacement strength (ATR multiple)
        df['displacement_strength'] = (move_3 / atr.replace(0, np.nan)).fillna(0).clip(-5, 5)

        return df

    def _identify_elite_setups(self, df: pd.DataFrame, forward_periods: int) -> pd.DataFrame:
        """
        Identify high-probability elite setups.

        Elite setup requires:
        1. Killzone timing
        2. Clear market structure bias
        3. Order Block OR Fair Value Gap
        4. Premium/Discount zone alignment
        5. Optional: Liquidity sweep
        """
        df['elite_setup_bull'] = 0.0
        df['elite_setup_bear'] = 0.0
        df['setup_quality'] = 0.0

        for i in range(10, len(df)):
            quality = 0.0
            bull_setup = False
            bear_setup = False

            # Killzone quality
            kz_quality = df.iloc[i]['killzone_quality']
            quality += kz_quality * 0.2

            # Market structure bias
            ms_bias = df.iloc[i]['ms_bias']
            if ms_bias == 1:  # Bullish bias
                bull_setup = True
                quality += 0.15
            elif ms_bias == -1:  # Bearish bias
                bear_setup = True
                quality += 0.15

            # Order Block in play
            if df.iloc[i]['ob_in_play_bull'] > 0 and bull_setup:
                quality += 0.2
            if df.iloc[i]['ob_in_play_bear'] > 0 and bear_setup:
                quality += 0.2

            # Fair Value Gap
            if df.iloc[i]['in_fvg_zone'] > 0 and bull_setup:
                quality += 0.15
            if df.iloc[i]['in_fvg_zone'] < 0 and bear_setup:
                quality += 0.15

            # Premium/Discount alignment
            if df.iloc[i]['in_discount'] > 0 and bull_setup:
                quality += 0.15
            if df.iloc[i]['in_premium'] > 0 and bear_setup:
                quality += 0.15

            # OTE zone
            if df.iloc[i]['ote_bull'] > 0 and bull_setup:
                quality += 0.1
            if df.iloc[i]['ote_bear'] > 0 and bear_setup:
                quality += 0.1

            # Liquidity sweep (bonus)
            if df.iloc[i]['liquidity_swept'] < 0 and bull_setup:  # Swept lows, then reversed
                quality += 0.15
            if df.iloc[i]['liquidity_swept'] > 0 and bear_setup:  # Swept highs, then reversed
                quality += 0.15

            # Store setup
            if bull_setup and quality >= 0.4:
                df.iloc[i, df.columns.get_loc('elite_setup_bull')] = 1.0
            if bear_setup and quality >= 0.4:
                df.iloc[i, df.columns.get_loc('elite_setup_bear')] = 1.0

            df.iloc[i, df.columns.get_loc('setup_quality')] = quality

        return df

    def _create_rr_labels(self, df: pd.DataFrame, forward_periods: int) -> pd.DataFrame:
        """
        Create labels based on achievable Risk/Reward.
        """
        df['label'] = 1  # Default: HOLD
        df['achieved_rr'] = 0.0

        atr = df['atr']

        for i in range(len(df) - forward_periods):
            if df.iloc[i]['elite_setup_bull'] == 0 and df.iloc[i]['elite_setup_bear'] == 0:
                continue

            current_price = df.iloc[i]['close']
            current_atr = atr.iloc[i]

            if current_atr == 0 or pd.isna(current_atr):
                continue

            # Realistic SL based on structure
            sl_distance = current_atr * 1.5
            tp_distance = sl_distance * self.min_rr

            future_data = df.iloc[i+1:i+forward_periods+1]
            future_highs = future_data['high']
            future_lows = future_data['low']

            # Check BUY (if bullish setup)
            if df.iloc[i]['elite_setup_bull'] > 0:
                buy_sl = current_price - sl_distance
                buy_tp = current_price + tp_distance

                tp_hit = (future_highs >= buy_tp).any()
                sl_hit = (future_lows <= buy_sl).any()

                if tp_hit:
                    if sl_hit:
                        tp_idx = future_highs[future_highs >= buy_tp].index[0]
                        sl_idx = future_lows[future_lows <= buy_sl].index[0]
                        if tp_idx < sl_idx:
                            df.iloc[i, df.columns.get_loc('label')] = 2  # BUY
                            df.iloc[i, df.columns.get_loc('achieved_rr')] = self.min_rr
                    else:
                        df.iloc[i, df.columns.get_loc('label')] = 2  # BUY
                        df.iloc[i, df.columns.get_loc('achieved_rr')] = self.min_rr

            # Check SELL (if bearish setup)
            if df.iloc[i]['elite_setup_bear'] > 0 and df.iloc[i]['label'] == 1:
                sell_sl = current_price + sl_distance
                sell_tp = current_price - tp_distance

                tp_hit = (future_lows <= sell_tp).any()
                sl_hit = (future_highs >= sell_sl).any()

                if tp_hit:
                    if sl_hit:
                        tp_idx = future_lows[future_lows <= sell_tp].index[0]
                        sl_idx = future_highs[future_highs >= sell_sl].index[0]
                        if tp_idx < sl_idx:
                            df.iloc[i, df.columns.get_loc('label')] = 0  # SELL
                            df.iloc[i, df.columns.get_loc('achieved_rr')] = -self.min_rr
                    else:
                        df.iloc[i, df.columns.get_loc('label')] = 0  # SELL
                        df.iloc[i, df.columns.get_loc('achieved_rr')] = -self.min_rr

        return df

    def _apply_killzone_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply killzone filter - only keep high-quality killzone trades."""
        # Downgrade trades outside good killzones to HOLD
        low_quality_kz = df['killzone_quality'] < 0.5
        df.loc[low_quality_kz & (df['label'] != 1), 'label'] = 1
        return df

    def _log_label_stats(self, df: pd.DataFrame):
        """Log label statistics."""
        total = len(df)
        buy_count = (df['label'] == 2).sum()
        sell_count = (df['label'] == 0).sum()
        hold_count = (df['label'] == 1).sum()

        logger.info(f"Label Distribution:")
        logger.info(f"  BUY:  {buy_count:5d} ({100*buy_count/total:.1f}%)")
        logger.info(f"  SELL: {sell_count:5d} ({100*sell_count/total:.1f}%)")
        logger.info(f"  HOLD: {hold_count:5d} ({100*hold_count/total:.1f}%)")

        if 'setup_quality' in df.columns:
            avg_quality = df[df['label'] != 1]['setup_quality'].mean()
            logger.info(f"  Average Setup Quality: {avg_quality:.2f}")


def create_elite_labels(df: pd.DataFrame, pair: str = "EURUSD") -> pd.DataFrame:
    """Convenience function to create elite labels."""
    labeler = EliteLabeler(
        min_rr=2.5,
        killzone_only=True,
        require_liquidity_sweep=False
    )
    return labeler.create_elite_labels(df, pair=pair)
