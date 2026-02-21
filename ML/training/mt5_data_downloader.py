"""
mt5_data_downloader.py - Download Historical Data from MetaTrader 5
===================================================================
Downloads M1, M5, M15, H1 data for training binary and forex models.

Requirements:
    - MetaTrader 5 terminal installed and running
    - pip install MetaTrader5

Usage:
    python mt5_data_downloader.py --symbols EURUSD GBPUSD --timeframes M1 M5 --days 60
"""

import os
import sys
import logging
import argparse
from datetime import datetime, timedelta
from typing import List, Optional, Dict
import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'data')


def initialize_mt5() -> bool:
    """Initialize MetaTrader 5 connection."""
    try:
        import MetaTrader5 as mt5

        if not mt5.initialize():
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        terminal_info = mt5.terminal_info()
        if terminal_info:
            logger.info(f"Connected to MT5: {terminal_info.name}")
            logger.info(f"  Path: {terminal_info.path}")
            logger.info(f"  Data path: {terminal_info.data_path}")

        account_info = mt5.account_info()
        if account_info:
            logger.info(f"  Account: {account_info.login}")
            logger.info(f"  Server: {account_info.server}")

        return True

    except ImportError:
        logger.error("MetaTrader5 package not installed. Run: pip install MetaTrader5")
        return False
    except Exception as e:
        logger.error(f"MT5 error: {e}")
        return False


def get_timeframe(tf_str: str):
    """Convert timeframe string to MT5 constant."""
    import MetaTrader5 as mt5

    tf_map = {
        'M1': mt5.TIMEFRAME_M1,
        'M5': mt5.TIMEFRAME_M5,
        'M15': mt5.TIMEFRAME_M15,
        'M30': mt5.TIMEFRAME_M30,
        'H1': mt5.TIMEFRAME_H1,
        'H4': mt5.TIMEFRAME_H4,
        'D1': mt5.TIMEFRAME_D1,
    }

    return tf_map.get(tf_str.upper(), mt5.TIMEFRAME_H1)


def download_symbol_data(symbol: str, timeframe: str, days: int = 30,
                         end_date: datetime = None) -> Optional[pd.DataFrame]:
    """
    Download historical data for a symbol.

    Args:
        symbol: Trading symbol (e.g., 'EURUSD')
        timeframe: Timeframe string (e.g., 'M1', 'H1')
        days: Number of days to download
        end_date: End date (default: now)

    Returns:
        DataFrame with OHLCV data
    """
    import MetaTrader5 as mt5

    # Check if symbol is available
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        logger.warning(f"Symbol {symbol} not found. Trying to add...")
        if not mt5.symbol_select(symbol, True):
            logger.error(f"Failed to add symbol {symbol}")
            return None

    # Calculate bars needed
    tf = get_timeframe(timeframe)
    tf_minutes = {
        'M1': 1, 'M5': 5, 'M15': 15, 'M30': 30,
        'H1': 60, 'H4': 240, 'D1': 1440
    }
    minutes_per_bar = tf_minutes.get(timeframe.upper(), 60)
    bars_per_day = int(24 * 60 / minutes_per_bar)
    total_bars = days * bars_per_day

    # Limit to MT5 maximum
    total_bars = min(total_bars, 100000)

    # Download data
    if end_date is None:
        end_date = datetime.now()

    rates = mt5.copy_rates_from(symbol, tf, end_date, total_bars)

    if rates is None or len(rates) == 0:
        logger.error(f"No data returned for {symbol} {timeframe}")
        error = mt5.last_error()
        if error:
            logger.error(f"MT5 error: {error}")
        return None

    # Convert to DataFrame
    df = pd.DataFrame(rates)
    df['datetime'] = pd.to_datetime(df['time'], unit='s')
    df = df.set_index('datetime')

    # Select and rename columns
    df = df[['open', 'high', 'low', 'close', 'tick_volume', 'spread']]
    df.columns = ['open', 'high', 'low', 'close', 'volume', 'spread']

    logger.info(f"Downloaded {symbol} {timeframe}: {len(df)} bars")
    logger.info(f"  Range: {df.index[0]} to {df.index[-1]}")
    logger.info(f"  Price range: {df['close'].min():.5f} - {df['close'].max():.5f}")

    return df


def download_multiple_timeframes(symbol: str, timeframes: List[str],
                                  days: int = 30) -> Dict[str, pd.DataFrame]:
    """
    Download multiple timeframes for a symbol.

    Args:
        symbol: Trading symbol
        timeframes: List of timeframes
        days: Days of data

    Returns:
        Dict of timeframe -> DataFrame
    """
    data = {}

    for tf in timeframes:
        df = download_symbol_data(symbol, tf, days)
        if df is not None:
            data[tf] = df

    return data


def save_data(df: pd.DataFrame, symbol: str, timeframe: str,
              output_dir: str = None):
    """Save downloaded data to CSV."""
    if output_dir is None:
        if timeframe in ['M1', 'M5']:
            output_dir = os.path.join(DATA_DIR, 'binary')
        else:
            output_dir = DATA_DIR

    os.makedirs(output_dir, exist_ok=True)

    filename = f"{symbol}_{timeframe.lower()}.csv"
    filepath = os.path.join(output_dir, filename)

    # Reset index for saving
    df_save = df.reset_index()
    df_save.to_csv(filepath, index=False)

    logger.info(f"Saved to {filepath}")
    return filepath


def download_all_symbols(symbols: List[str], timeframes: List[str],
                         days: int = 30) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Download data for all symbols and timeframes.

    Args:
        symbols: List of symbols
        timeframes: List of timeframes
        days: Days of data

    Returns:
        Nested dict of symbol -> timeframe -> DataFrame
    """
    all_data = {}

    for symbol in symbols:
        logger.info(f"\n{'='*40}")
        logger.info(f"Downloading {symbol}")
        logger.info(f"{'='*40}")

        symbol_data = download_multiple_timeframes(symbol, timeframes, days)
        all_data[symbol] = symbol_data

        # Save each timeframe
        for tf, df in symbol_data.items():
            save_data(df, symbol, tf)

    return all_data


def create_multi_timeframe_features(m1_df: pd.DataFrame,
                                    m5_df: pd.DataFrame = None,
                                    m15_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Create multi-timeframe features for M1 data.

    Adds aggregated features from higher timeframes.
    """
    features = m1_df.copy()

    # M5 aggregation (if available)
    if m5_df is not None:
        # Resample M1 to M5
        m5_resampled = features.resample('5T').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })

        # Calculate M5 indicators
        m5_rsi = calculate_rsi(m5_resampled['close'], 14)
        m5_ma = m5_resampled['close'].rolling(20).mean()

        # Merge back to M1 (forward fill)
        features['m5_rsi'] = m5_rsi.reindex(features.index, method='ffill')
        features['m5_ma'] = m5_ma.reindex(features.index, method='ffill')
        features['m5_trend'] = (features['close'] > features['m5_ma']).astype(float)

    # M15 aggregation
    if m15_df is not None:
        m15_resampled = features.resample('15T').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })

        m15_rsi = calculate_rsi(m15_resampled['close'], 14)
        m15_ma = m15_resampled['close'].rolling(20).mean()

        features['m15_rsi'] = m15_rsi.reindex(features.index, method='ffill')
        features['m15_ma'] = m15_ma.reindex(features.index, method='ffill')
        features['m15_trend'] = (features['close'] > features['m15_ma']).astype(float)

    return features


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def generate_synthetic_minute_data(symbol: str, days: int = 30,
                                   base_h1_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Generate synthetic M1 data from H1 data.

    Uses realistic intraday patterns to interpolate.
    """
    logger.info(f"Generating synthetic M1 data for {symbol}")

    if base_h1_df is None:
        # Generate from scratch
        n_hours = days * 24
        dates = pd.date_range(end=datetime.now(), periods=n_hours, freq='1h')

        if 'JPY' in symbol:
            base_price = 150.0
            volatility = 0.0003
        elif 'XAU' in symbol:
            base_price = 2000.0
            volatility = 0.0005
        else:
            base_price = 1.10
            volatility = 0.00015

        np.random.seed(42)
        returns = np.random.normal(0, volatility, n_hours)
        prices = base_price * np.exp(np.cumsum(returns))

        base_h1_df = pd.DataFrame({
            'open': prices,
            'high': prices * (1 + np.abs(np.random.normal(0, volatility, n_hours))),
            'low': prices * (1 - np.abs(np.random.normal(0, volatility, n_hours))),
            'close': prices,
            'volume': np.random.uniform(1000, 5000, n_hours)
        }, index=dates)

    # Interpolate to M1
    m1_data = []

    for i, (idx, row) in enumerate(base_h1_df.iterrows()):
        h_open = row['open']
        h_high = row['high']
        h_low = row['low']
        h_close = row['close']
        h_volume = row['volume']

        # Generate 60 M1 bars within this hour
        for minute in range(60):
            progress = minute / 60

            # Interpolate price with some randomness
            if progress < 0.5:
                base_price = h_open + (h_high - h_open) * progress * 2
            else:
                base_price = h_high - (h_high - h_close) * (progress - 0.5) * 2

            noise = np.random.normal(0, (h_high - h_low) * 0.1)
            m_close = np.clip(base_price + noise, h_low, h_high)

            m_high = m_close * (1 + abs(np.random.normal(0, 0.0001)))
            m_low = m_close * (1 - abs(np.random.normal(0, 0.0001)))
            m_open = m_close + np.random.normal(0, (h_high - h_low) * 0.05)

            # Volume distribution (higher at session opens)
            hour = idx.hour
            if 8 <= hour <= 9 or 13 <= hour <= 14:
                vol_mult = 1.5
            else:
                vol_mult = 1.0

            m_volume = h_volume / 60 * vol_mult * (1 + np.random.uniform(-0.3, 0.3))

            m1_data.append({
                'datetime': idx + timedelta(minutes=minute),
                'open': m_open,
                'high': max(m_open, m_close, m_high),
                'low': min(m_open, m_close, m_low),
                'close': m_close,
                'volume': int(m_volume)
            })

    df = pd.DataFrame(m1_data)
    df = df.set_index('datetime')

    logger.info(f"Generated {len(df)} M1 bars")

    return df


def main():
    parser = argparse.ArgumentParser(description='Download MT5 Historical Data')
    parser.add_argument('--symbols', nargs='+',
                        default=['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD'],
                        help='Symbols to download')
    parser.add_argument('--timeframes', nargs='+',
                        default=['M1', 'M5', 'H1'],
                        help='Timeframes to download')
    parser.add_argument('--days', type=int, default=60,
                        help='Days of history to download')
    parser.add_argument('--synthetic', action='store_true',
                        help='Generate synthetic data if MT5 unavailable')

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("MT5 DATA DOWNLOADER")
    logger.info("=" * 60)
    logger.info(f"Symbols: {args.symbols}")
    logger.info(f"Timeframes: {args.timeframes}")
    logger.info(f"Days: {args.days}")

    # Try to initialize MT5
    if initialize_mt5():
        # Download real data
        all_data = download_all_symbols(args.symbols, args.timeframes, args.days)

        import MetaTrader5 as mt5
        mt5.shutdown()

        logger.info("\n" + "=" * 60)
        logger.info("DOWNLOAD COMPLETE!")
        logger.info("=" * 60)

    elif args.synthetic:
        # Generate synthetic data
        logger.info("MT5 not available - generating synthetic data")

        for symbol in args.symbols:
            for tf in args.timeframes:
                if tf == 'M1':
                    # Load H1 data if available
                    h1_path = os.path.join(DATA_DIR, f'{symbol}_data.csv')
                    if os.path.exists(h1_path):
                        h1_df = pd.read_csv(h1_path)
                        h1_df.columns = [c.lower() for c in h1_df.columns]
                        if 'datetime' in h1_df.columns:
                            h1_df['datetime'] = pd.to_datetime(h1_df['datetime'])
                            h1_df = h1_df.set_index('datetime')
                        df = generate_synthetic_minute_data(symbol, args.days, h1_df)
                    else:
                        df = generate_synthetic_minute_data(symbol, args.days)

                    save_data(df, symbol, tf, os.path.join(DATA_DIR, 'binary'))

        logger.info("\nSynthetic data generated!")

    else:
        logger.error("MT5 not available and --synthetic not specified")
        logger.info("Run with --synthetic to generate synthetic data")


if __name__ == "__main__":
    main()
