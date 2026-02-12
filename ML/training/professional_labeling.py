"""
ProTrendEA ML - Professional Labeling System
Inspired by institutional traders and Smart Money Concepts

Based on strategies from:
- ICT (Inner Circle Trader) - Smart Money Concepts
- Wyckoff Method - Supply/Demand zones
- Institutional Order Flow analysis
- Professional risk management (1:2+ RR minimum)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ProfessionalLabeler:
    """
    Creates high-quality labels based on institutional trading strategies.

    Key principles:
    1. Only label high-probability setups
    2. Require minimum 1:2 Risk/Reward ratio
    3. Use Smart Money Concepts for entry validation
    4. Filter by market structure
    5. Avoid ranging/choppy markets
    """

    def __init__(self,
                 min_rr_ratio: float = 2.0,
                 swing_lookback: int = 20,
                 fvg_threshold: float = 0.5,
                 order_block_lookback: int = 10,
                 atr_period: int = 14):
        """
        Initialize professional labeler.

        Args:
            min_rr_ratio: Minimum Risk/Reward ratio (institutional standard: 2.0+)
            swing_lookback: Bars to look back for swing highs/lows
            fvg_threshold: ATR multiplier for Fair Value Gap detection
            order_block_lookback: Bars to look back for Order Blocks
            atr_period: ATR calculation period
        """
        self.min_rr_ratio = min_rr_ratio
        self.swing_lookback = swing_lookback
        self.fvg_threshold = fvg_threshold
        self.order_block_lookback = order_block_lookback
        self.atr_period = atr_period

    def create_professional_labels(self, df: pd.DataFrame,
                                   forward_periods: int = 10) -> pd.DataFrame:
        """
        Create labels using institutional trading criteria.

        Args:
            df: DataFrame with OHLCV and indicators
            forward_periods: Maximum periods to look ahead for trade outcome

        Returns:
            DataFrame with professional labels and SMC features
        """
        df = df.copy()

        logger.info("Calculating Smart Money features...")

        # Calculate ATR if not present
        if 'atr_value' not in df.columns:
            df['atr_value'] = self._calculate_atr(df)

        # Smart Money Concepts features
        df = self._add_market_structure(df)
        df = self._add_order_blocks(df)
        df = self._add_fair_value_gaps(df)
        df = self._add_liquidity_levels(df)
        df = self._add_session_filter(df)
        df = self._add_momentum_quality(df)

        logger.info("Creating institutional labels...")

        # Create labels based on actual profitable trades with min RR
        df = self._create_rr_based_labels(df, forward_periods)

        # Filter by institutional criteria
        df = self._apply_institutional_filters(df)

        # Balance classes (prevent HOLD dominance)
        df = self._balance_labels(df)

        logger.info(f"Final label distribution:")
        logger.info(f"  SELL (0): {(df['label'] == 0).sum()}")
        logger.info(f"  HOLD (1): {(df['label'] == 1).sum()}")
        logger.info(f"  BUY (2): {(df['label'] == 2).sum()}")

        return df

    def _calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Average True Range"""
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)

        tr = pd.concat([
            high - low,
            (high - close).abs(),
            (low - close).abs()
        ], axis=1).max(axis=1)

        return tr.rolling(self.atr_period).mean()

    def _add_market_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add market structure analysis (Wyckoff/ICT style).

        - Higher Highs (HH) / Higher Lows (HL) = Bullish
        - Lower Highs (LH) / Lower Lows (LL) = Bearish
        """
        # Find swing highs and lows
        df['swing_high'] = df['high'].rolling(
            window=self.swing_lookback, center=True
        ).max() == df['high']

        df['swing_low'] = df['low'].rolling(
            window=self.swing_lookback, center=True
        ).min() == df['low']

        # Market structure score (-1 to 1)
        df['ms_bullish'] = 0.0
        df['ms_bearish'] = 0.0

        # Check for Higher Highs / Higher Lows (bullish structure)
        for i in range(self.swing_lookback * 2, len(df)):
            recent_highs = df.iloc[i-self.swing_lookback*2:i]['high']
            recent_lows = df.iloc[i-self.swing_lookback*2:i]['low']

            # Bullish: recent high > previous high, recent low > previous low
            half = self.swing_lookback
            if (recent_highs.iloc[-half:].max() > recent_highs.iloc[:half].max() and
                recent_lows.iloc[-half:].min() > recent_lows.iloc[:half].min()):
                df.iloc[i, df.columns.get_loc('ms_bullish')] = 1.0

            # Bearish: recent high < previous high, recent low < previous low
            if (recent_highs.iloc[-half:].max() < recent_highs.iloc[:half].max() and
                recent_lows.iloc[-half:].min() < recent_lows.iloc[:half].min()):
                df.iloc[i, df.columns.get_loc('ms_bearish')] = 1.0

        # Combined market structure score
        df['market_structure'] = df['ms_bullish'] - df['ms_bearish']

        return df

    def _add_order_blocks(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify Order Blocks (ICT concept).

        Bullish OB: Last down candle before strong up move
        Bearish OB: Last up candle before strong down move
        """
        df['bullish_ob'] = 0.0
        df['bearish_ob'] = 0.0
        df['ob_strength'] = 0.0

        atr = df['atr_value']

        for i in range(self.order_block_lookback, len(df) - 3):
            # Check for bullish OB: bearish candle followed by strong bullish move
            candle_body = df.iloc[i]['close'] - df.iloc[i]['open']
            next_move = df.iloc[i+1:i+4]['close'].max() - df.iloc[i]['close']

            if candle_body < 0 and next_move > atr.iloc[i] * 1.5:
                df.iloc[i, df.columns.get_loc('bullish_ob')] = 1.0
                df.iloc[i, df.columns.get_loc('ob_strength')] = min(next_move / atr.iloc[i], 3.0)

            # Check for bearish OB: bullish candle followed by strong bearish move
            next_move_down = df.iloc[i]['close'] - df.iloc[i+1:i+4]['close'].min()

            if candle_body > 0 and next_move_down > atr.iloc[i] * 1.5:
                df.iloc[i, df.columns.get_loc('bearish_ob')] = 1.0
                df.iloc[i, df.columns.get_loc('ob_strength')] = -min(next_move_down / atr.iloc[i], 3.0)

        # Propagate OB zones (they remain valid for several bars)
        df['bullish_ob_zone'] = df['bullish_ob'].rolling(10).max().fillna(0)
        df['bearish_ob_zone'] = df['bearish_ob'].rolling(10).max().fillna(0)

        return df

    def _add_fair_value_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify Fair Value Gaps (FVG) - ICT concept.

        Bullish FVG: Gap between candle 1 high and candle 3 low
        Bearish FVG: Gap between candle 1 low and candle 3 high
        """
        df['bullish_fvg'] = 0.0
        df['bearish_fvg'] = 0.0
        df['fvg_size'] = 0.0

        atr = df['atr_value']

        for i in range(2, len(df)):
            # Bullish FVG: high[i-2] < low[i]
            gap_up = df.iloc[i]['low'] - df.iloc[i-2]['high']
            if gap_up > atr.iloc[i] * self.fvg_threshold:
                df.iloc[i, df.columns.get_loc('bullish_fvg')] = 1.0
                df.iloc[i, df.columns.get_loc('fvg_size')] = gap_up / atr.iloc[i]

            # Bearish FVG: low[i-2] > high[i]
            gap_down = df.iloc[i-2]['low'] - df.iloc[i]['high']
            if gap_down > atr.iloc[i] * self.fvg_threshold:
                df.iloc[i, df.columns.get_loc('bearish_fvg')] = 1.0
                df.iloc[i, df.columns.get_loc('fvg_size')] = -gap_down / atr.iloc[i]

        return df

    def _add_liquidity_levels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify liquidity levels (stop hunt zones).

        Equal highs/lows indicate liquidity pools that institutions target.
        """
        df['liquidity_above'] = 0.0
        df['liquidity_below'] = 0.0

        lookback = 50
        tolerance = df['atr_value'] * 0.3

        for i in range(lookback, len(df)):
            recent_highs = df.iloc[i-lookback:i]['high']
            recent_lows = df.iloc[i-lookback:i]['low']
            current_tol = tolerance.iloc[i]

            # Count equal highs (liquidity above)
            max_high = recent_highs.max()
            equal_highs = ((recent_highs - max_high).abs() < current_tol).sum()
            if equal_highs >= 2:
                df.iloc[i, df.columns.get_loc('liquidity_above')] = min(equal_highs / 3, 1.0)

            # Count equal lows (liquidity below)
            min_low = recent_lows.min()
            equal_lows = ((recent_lows - min_low).abs() < current_tol).sum()
            if equal_lows >= 2:
                df.iloc[i, df.columns.get_loc('liquidity_below')] = min(equal_lows / 3, 1.0)

        return df

    def _add_session_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add trading session quality filter.

        Best trading times: London (8-17 UTC) and NY (13-22 UTC) sessions.
        Avoid Asian session lows and market opens.
        """
        if df.index.dtype == 'datetime64[ns]' or hasattr(df.index, 'hour'):
            hours = df.index.hour
        else:
            hours = pd.to_datetime(df.index).hour

        # Session quality score
        df['session_quality'] = 0.5  # Default: acceptable

        # London session (8-16 UTC) - High quality
        london = (hours >= 8) & (hours < 16)
        df.loc[london, 'session_quality'] = 1.0

        # NY session overlap (13-16 UTC) - Highest quality
        overlap = (hours >= 13) & (hours < 16)
        df.loc[overlap, 'session_quality'] = 1.0

        # NY session (13-21 UTC) - High quality
        ny = (hours >= 13) & (hours < 21)
        df.loc[ny, 'session_quality'] = np.maximum(
            df.loc[ny, 'session_quality'], 0.9
        )

        # Asian session (0-7 UTC) - Lower quality
        asian = (hours >= 0) & (hours < 7)
        df.loc[asian, 'session_quality'] = 0.3

        return df

    def _add_momentum_quality(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add momentum quality indicators.

        Professional traders avoid choppy/ranging markets.
        """
        # ADX-based trend quality
        if 'adx_value' in df.columns:
            df['trend_quality'] = np.clip(df['adx_value'] / 25, 0, 2)
        else:
            df['trend_quality'] = 1.0

        # Volatility regime (avoid extremes)
        atr = df['atr_value']
        atr_sma = atr.rolling(50).mean()
        df['volatility_ratio'] = atr / atr_sma
        df['volatility_ok'] = ((df['volatility_ratio'] > 0.5) &
                               (df['volatility_ratio'] < 2.0)).astype(float)

        # Momentum consistency
        if 'macd_histogram' in df.columns:
            macd_sign_changes = (df['macd_histogram'] *
                                df['macd_histogram'].shift(1) < 0).rolling(10).sum()
            df['momentum_consistency'] = 1 - (macd_sign_changes / 10)
        else:
            df['momentum_consistency'] = 1.0

        return df

    def _create_rr_based_labels(self, df: pd.DataFrame,
                                forward_periods: int) -> pd.DataFrame:
        """
        Create labels based on achievable Risk/Reward trades.

        Only label as BUY/SELL if a trade with minimum RR would be profitable.
        """
        df['label'] = 1  # Default: HOLD
        df['achieved_rr'] = 0.0

        atr = df['atr_value']

        for i in range(len(df) - forward_periods):
            current_price = df.iloc[i]['close']
            current_atr = atr.iloc[i]

            # Define realistic stop loss (1.5 ATR)
            sl_distance = current_atr * 1.5

            # Define take profit based on min RR
            tp_distance = sl_distance * self.min_rr_ratio

            # Look at future prices
            future_highs = df.iloc[i+1:i+forward_periods+1]['high']
            future_lows = df.iloc[i+1:i+forward_periods+1]['low']

            # Check BUY scenario
            buy_sl = current_price - sl_distance
            buy_tp = current_price + tp_distance

            # Did price hit TP before SL?
            buy_tp_hit = (future_highs >= buy_tp).any()
            buy_sl_hit = (future_lows <= buy_sl).any()

            if buy_tp_hit:
                tp_idx = (future_highs >= buy_tp).idxmax()
                if buy_sl_hit:
                    sl_idx = (future_lows <= buy_sl).idxmax()
                    if tp_idx < sl_idx:  # TP hit first
                        df.iloc[i, df.columns.get_loc('label')] = 2
                        df.iloc[i, df.columns.get_loc('achieved_rr')] = self.min_rr_ratio
                else:
                    df.iloc[i, df.columns.get_loc('label')] = 2
                    df.iloc[i, df.columns.get_loc('achieved_rr')] = self.min_rr_ratio

            # Check SELL scenario (only if not already labeled BUY)
            if df.iloc[i]['label'] == 1:
                sell_sl = current_price + sl_distance
                sell_tp = current_price - tp_distance

                sell_tp_hit = (future_lows <= sell_tp).any()
                sell_sl_hit = (future_highs >= sell_sl).any()

                if sell_tp_hit:
                    tp_idx = (future_lows <= sell_tp).idxmax()
                    if sell_sl_hit:
                        sl_idx = (future_highs >= sell_sl).idxmax()
                        if tp_idx < sl_idx:  # TP hit first
                            df.iloc[i, df.columns.get_loc('label')] = 0
                            df.iloc[i, df.columns.get_loc('achieved_rr')] = -self.min_rr_ratio
                    else:
                        df.iloc[i, df.columns.get_loc('label')] = 0
                        df.iloc[i, df.columns.get_loc('achieved_rr')] = -self.min_rr_ratio

        return df

    def _apply_institutional_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply institutional quality filters.

        Only keep signals that meet professional criteria.
        """
        # Calculate setup quality score
        df['setup_quality'] = 0.0

        # Market structure confirmation
        buy_signals = df['label'] == 2
        sell_signals = df['label'] == 0

        # BUY requires bullish structure or bullish OB/FVG
        buy_quality = (
            (df['market_structure'] > 0) * 0.3 +
            (df['bullish_ob_zone'] > 0) * 0.25 +
            (df['bullish_fvg'] > 0) * 0.15 +
            (df['trend_quality'] > 0.8) * 0.15 +
            (df['session_quality'] > 0.7) * 0.15
        )

        # SELL requires bearish structure or bearish OB/FVG
        sell_quality = (
            (df['market_structure'] < 0) * 0.3 +
            (df['bearish_ob_zone'] > 0) * 0.25 +
            (df['bearish_fvg'] > 0) * 0.15 +
            (df['trend_quality'] > 0.8) * 0.15 +
            (df['session_quality'] > 0.7) * 0.15
        )

        df.loc[buy_signals, 'setup_quality'] = buy_quality[buy_signals]
        df.loc[sell_signals, 'setup_quality'] = sell_quality[sell_signals]

        # Downgrade low-quality signals to HOLD
        min_quality = 0.3
        df.loc[(df['label'] != 1) & (df['setup_quality'] < min_quality), 'label'] = 1

        return df

    def _balance_labels(self, df: pd.DataFrame, max_hold_ratio: float = 0.5) -> pd.DataFrame:
        """
        Balance labels to prevent HOLD dominance.

        Professional traders focus on quality over quantity.
        """
        buy_count = (df['label'] == 2).sum()
        sell_count = (df['label'] == 0).sum()
        hold_count = (df['label'] == 1).sum()
        total = len(df)

        # Target: max 50% HOLD, rest split between BUY/SELL
        target_hold = int(total * max_hold_ratio)

        if hold_count > target_hold:
            # Keep HOLDs with worst setup quality
            hold_mask = df['label'] == 1
            holds_df = df[hold_mask].copy()

            # Sort by setup quality and keep top ones as potential trades
            holds_df = holds_df.sort_values('setup_quality', ascending=False)

            n_to_convert = hold_count - target_hold
            if n_to_convert > 0:
                # These become the new BUY/SELL candidates
                # Based on market structure
                top_holds = holds_df.head(n_to_convert)

                for idx in top_holds.index:
                    if df.loc[idx, 'market_structure'] > 0.3:
                        df.loc[idx, 'label'] = 2
                    elif df.loc[idx, 'market_structure'] < -0.3:
                        df.loc[idx, 'label'] = 0

        return df


def enhance_data_with_smc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience function to add all Smart Money features to existing data.

    Args:
        df: DataFrame with OHLCV and basic indicators

    Returns:
        DataFrame with SMC features added
    """
    labeler = ProfessionalLabeler()
    return labeler.create_professional_labels(df)
