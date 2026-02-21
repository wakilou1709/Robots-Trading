"""
Crypto Data Collection
======================
Collects cryptocurrency data from MT5 for backtesting.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 package not installed")
    sys.exit(1)


# Crypto symbols to collect
CRYPTO_SYMBOLS = [
    'BTCUSD',    # Bitcoin
    'ETHUSD',    # Ethereum
    'XRPUSD',    # Ripple
    'LTCUSD',    # Litecoin
    'BCHUSD',    # Bitcoin Cash
    # Alternative names some brokers use
    'BTCUSDm',
    'ETHUSDm',
    'BTCUSD.i',
    'ETHUSD.i',
]

TIMEFRAMES = {
    'M15': mt5.TIMEFRAME_M15,
    'H1': mt5.TIMEFRAME_H1,
    'H4': mt5.TIMEFRAME_H4,
    'D1': mt5.TIMEFRAME_D1,
}


def connect_mt5():
    """Connect to MetaTrader 5."""
    if not mt5.initialize():
        logger.error(f"MT5 initialization failed: {mt5.last_error()}")
        return False

    account_info = mt5.account_info()
    if account_info:
        logger.info(f"Connected to MT5")
        logger.info(f"  Account: {account_info.login}")
        logger.info(f"  Balance: ${account_info.balance:.2f}")
    return True


def get_available_crypto():
    """Find available crypto symbols on broker."""
    available = []
    all_symbols = mt5.symbols_get()

    if all_symbols is None:
        return available

    for symbol in all_symbols:
        name = symbol.name.upper()
        # Check if it's a crypto symbol
        if any(crypto in name for crypto in ['BTC', 'ETH', 'XRP', 'LTC', 'BCH', 'CRYPTO']):
            available.append(symbol.name)
            logger.info(f"Found crypto: {symbol.name}")

    return available


def collect_crypto_data(symbols, timeframes, years=3):
    """
    Collect crypto data from MT5.

    Args:
        symbols: List of crypto symbols
        timeframes: Dict of timeframe names to MT5 constants
        years: Years of history to collect

    Returns:
        Dict of DataFrames
    """
    data = {}
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * years)

    for symbol in symbols:
        # Check if symbol exists
        symbol_info = mt5.symbol_info(symbol)
        if symbol_info is None:
            logger.warning(f"Symbol {symbol} not found, skipping")
            continue

        # Enable symbol
        if not symbol_info.visible:
            mt5.symbol_select(symbol, True)

        for tf_name, tf_value in timeframes.items():
            logger.info(f"Collecting {symbol} {tf_name}...")

            rates = mt5.copy_rates_range(symbol, tf_value, start_date, end_date)

            if rates is None or len(rates) == 0:
                logger.warning(f"No data for {symbol} {tf_name}")
                continue

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df = df.set_index('time')
            df = df.rename(columns={
                'open': 'open',
                'high': 'high',
                'low': 'low',
                'close': 'close',
                'tick_volume': 'tick_volume',
                'spread': 'spread',
                'real_volume': 'real_volume'
            })

            # Add basic features
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            df['range'] = df['high'] - df['low']
            df['body'] = df['close'] - df['open']

            key = f"{symbol}_{tf_name}"
            data[key] = df

            logger.info(f"  Collected {len(df)} bars for {key}")

    return data


def save_data(data, output_dir):
    """Save collected data to parquet files."""
    os.makedirs(output_dir, exist_ok=True)

    for key, df in data.items():
        filepath = os.path.join(output_dir, f"{key}.parquet")
        df.to_parquet(filepath)
        logger.info(f"Saved {filepath}")


def main():
    """Main entry point."""
    print("=" * 60)
    print("CRYPTO DATA COLLECTION")
    print("=" * 60)

    if not connect_mt5():
        print("\nERROR: Could not connect to MT5")
        return

    try:
        # Find available crypto symbols
        print("\nSearching for crypto symbols...")
        available_crypto = get_available_crypto()

        if not available_crypto:
            print("\nNo crypto symbols found on your broker.")
            print("Your broker may not offer crypto trading.")
            print("\nChecking for alternative symbols...")

            # Try common variations
            for symbol in CRYPTO_SYMBOLS:
                info = mt5.symbol_info(symbol)
                if info:
                    available_crypto.append(symbol)
                    print(f"  Found: {symbol}")

        if not available_crypto:
            print("\nNo crypto symbols available.")
            print("Creating synthetic data for testing...")

            # Create synthetic crypto data for testing
            create_synthetic_crypto()
            return

        print(f"\nFound {len(available_crypto)} crypto symbols")

        # Collect data
        data = collect_crypto_data(available_crypto, TIMEFRAMES, years=3)

        if not data:
            print("\nNo data collected. Creating synthetic data...")
            create_synthetic_crypto()
            return

        # Save data
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'data', 'crypto'
        )
        save_data(data, output_dir)

        print(f"\nCollected {len(data)} datasets")
        print(f"Saved to: {output_dir}")

    finally:
        mt5.shutdown()


def create_synthetic_crypto():
    """Create synthetic crypto data for testing when real data unavailable."""
    print("\nCreating synthetic BTCUSD and ETHUSD data...")

    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'crypto'
    )
    os.makedirs(output_dir, exist_ok=True)

    # Generate 3 years of H1 data
    periods = 365 * 24 * 3  # 3 years of hourly data

    for symbol, base_price, volatility in [
        ('BTCUSD', 40000, 0.03),
        ('ETHUSD', 2500, 0.035),
    ]:
        np.random.seed(42 if symbol == 'BTCUSD' else 43)

        dates = pd.date_range(end=datetime.now(), periods=periods, freq='H')

        # Generate price with random walk + trend
        returns = np.random.normal(0.0001, volatility, periods)
        prices = base_price * np.exp(np.cumsum(returns))

        # Generate OHLC
        df = pd.DataFrame(index=dates)
        df['close'] = prices
        df['open'] = df['close'].shift(1).fillna(base_price)
        df['high'] = df[['open', 'close']].max(axis=1) * (1 + np.abs(np.random.normal(0, 0.005, periods)))
        df['low'] = df[['open', 'close']].min(axis=1) * (1 - np.abs(np.random.normal(0, 0.005, periods)))
        df['tick_volume'] = np.random.randint(1000, 100000, periods)
        df['spread'] = np.random.randint(10, 100, periods)
        df['real_volume'] = df['tick_volume'] * 10

        # Add features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['range'] = df['high'] - df['low']
        df['body'] = df['close'] - df['open']

        # Save
        filepath = os.path.join(output_dir, f"{symbol}_H1.parquet")
        df.to_parquet(filepath)
        print(f"Created {filepath} ({len(df)} bars)")

    print(f"\nSynthetic data saved to: {output_dir}")


if __name__ == '__main__':
    main()
