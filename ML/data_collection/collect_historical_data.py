"""
Historical Data Collection Script
=================================
Collects 5 years of OHLCV data from MetaTrader 5 for training ML models.
Supports multiple timeframes and symbols.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import logging
import json
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import MetaTrader5
try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    logger.warning("MetaTrader5 package not installed. Install with: pip install MetaTrader5")

# Configuration
CONFIG = {
    'symbols': [
        'EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD',
        'USDCAD', 'NZDUSD', 'EURJPY', 'GBPJPY', 'EURGBP'
    ],
    'timeframes': {
        'M1': mt5.TIMEFRAME_M1 if MT5_AVAILABLE else 1,
        'M5': mt5.TIMEFRAME_M5 if MT5_AVAILABLE else 5,
        'M15': mt5.TIMEFRAME_M15 if MT5_AVAILABLE else 15,
        'M30': mt5.TIMEFRAME_M30 if MT5_AVAILABLE else 30,
        'H1': mt5.TIMEFRAME_H1 if MT5_AVAILABLE else 60,
        'H4': mt5.TIMEFRAME_H4 if MT5_AVAILABLE else 240,
        'D1': mt5.TIMEFRAME_D1 if MT5_AVAILABLE else 1440,
    },
    'years_of_data': 5,
    'output_dir': os.path.join(os.path.dirname(__file__), '..', 'data', 'historical'),
}


class MT5DataCollector:
    """Collects historical data from MetaTrader 5."""

    def __init__(self, output_dir: str = None):
        """
        Initialize collector.

        Args:
            output_dir: Directory to save data files
        """
        self.output_dir = output_dir or CONFIG['output_dir']
        os.makedirs(self.output_dir, exist_ok=True)

        self.connected = False
        self.collection_stats = {
            'symbols_collected': 0,
            'total_bars': 0,
            'errors': [],
            'start_time': None,
            'end_time': None
        }

    def connect(self) -> bool:
        """Connect to MetaTrader 5 terminal."""
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 package not available")
            return False

        if not mt5.initialize():
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        # Get terminal info
        terminal_info = mt5.terminal_info()
        if terminal_info is None:
            logger.error("Failed to get terminal info")
            return False

        logger.info(f"Connected to MT5: {terminal_info.name}")
        logger.info(f"Account: {mt5.account_info().login}")

        self.connected = True
        return True

    def disconnect(self):
        """Disconnect from MetaTrader 5."""
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")

    def collect_symbol_data(self, symbol: str, timeframe: str,
                           years: int = 5) -> Optional[pd.DataFrame]:
        """
        Collect historical data for a single symbol/timeframe.

        Args:
            symbol: Trading symbol (e.g., 'EURUSD')
            timeframe: Timeframe string (e.g., 'H1')
            years: Years of data to collect

        Returns:
            DataFrame with OHLCV data or None on error
        """
        if not self.connected:
            logger.error("Not connected to MT5")
            return None

        # Get timeframe constant
        tf_constant = CONFIG['timeframes'].get(timeframe)
        if tf_constant is None:
            logger.error(f"Invalid timeframe: {timeframe}")
            return None

        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)

        logger.info(f"Collecting {symbol} {timeframe} from {start_date.date()} to {end_date.date()}")

        # Fetch data
        try:
            rates = mt5.copy_rates_range(symbol, tf_constant, start_date, end_date)

            if rates is None or len(rates) == 0:
                error = mt5.last_error()
                logger.warning(f"No data for {symbol} {timeframe}: {error}")
                return None

            # Convert to DataFrame
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)

            # Rename columns to standard format
            df.columns = ['open', 'high', 'low', 'close', 'tick_volume', 'spread', 'real_volume']

            # Add derived columns
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
            df['range'] = df['high'] - df['low']
            df['body'] = abs(df['close'] - df['open'])
            df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
            df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']

            logger.info(f"Collected {len(df)} bars for {symbol} {timeframe}")

            return df

        except Exception as e:
            logger.error(f"Error collecting {symbol} {timeframe}: {e}")
            self.collection_stats['errors'].append({
                'symbol': symbol,
                'timeframe': timeframe,
                'error': str(e)
            })
            return None

    def collect_all(self, symbols: List[str] = None,
                   timeframes: List[str] = None,
                   years: int = 5) -> Dict[str, Dict[str, pd.DataFrame]]:
        """
        Collect data for all symbols and timeframes.

        Args:
            symbols: List of symbols (default: CONFIG symbols)
            timeframes: List of timeframes (default: H1, H4, D1)
            years: Years of data

        Returns:
            Nested dict: {symbol: {timeframe: DataFrame}}
        """
        symbols = symbols or CONFIG['symbols']
        timeframes = timeframes or ['H1', 'H4', 'D1']

        self.collection_stats['start_time'] = datetime.now()
        all_data = {}

        for symbol in symbols:
            all_data[symbol] = {}

            for tf in timeframes:
                df = self.collect_symbol_data(symbol, tf, years)

                if df is not None:
                    all_data[symbol][tf] = df
                    self.collection_stats['total_bars'] += len(df)

                    # Save to file
                    self._save_data(df, symbol, tf)

                # Small delay to avoid overwhelming MT5
                time.sleep(0.1)

            self.collection_stats['symbols_collected'] += 1
            logger.info(f"Progress: {self.collection_stats['symbols_collected']}/{len(symbols)} symbols")

        self.collection_stats['end_time'] = datetime.now()
        self._save_collection_report()

        return all_data

    def _save_data(self, df: pd.DataFrame, symbol: str, timeframe: str):
        """Save DataFrame to parquet file."""
        filename = f"{symbol}_{timeframe}.parquet"
        filepath = os.path.join(self.output_dir, filename)

        df.to_parquet(filepath, compression='snappy')
        logger.info(f"Saved {filepath}")

    def _save_collection_report(self):
        """Save collection statistics report."""
        report = {
            'collection_date': datetime.now().isoformat(),
            'duration_seconds': (
                self.collection_stats['end_time'] -
                self.collection_stats['start_time']
            ).total_seconds() if self.collection_stats['end_time'] else 0,
            'symbols_collected': self.collection_stats['symbols_collected'],
            'total_bars': self.collection_stats['total_bars'],
            'errors': self.collection_stats['errors']
        }

        report_path = os.path.join(self.output_dir, 'collection_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        logger.info(f"Collection report saved to {report_path}")

    def load_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load previously collected data."""
        filename = f"{symbol}_{timeframe}.parquet"
        filepath = os.path.join(self.output_dir, filename)

        if os.path.exists(filepath):
            return pd.read_parquet(filepath)
        return None

    def get_available_data(self) -> List[Tuple[str, str]]:
        """Get list of available data files."""
        available = []
        for filename in os.listdir(self.output_dir):
            if filename.endswith('.parquet'):
                parts = filename.replace('.parquet', '').split('_')
                if len(parts) == 2:
                    available.append((parts[0], parts[1]))
        return available


def main():
    """Main collection routine."""
    print("=" * 60)
    print("MT5 Historical Data Collection")
    print("=" * 60)

    if not MT5_AVAILABLE:
        print("\nERROR: MetaTrader5 package not installed!")
        print("Install with: pip install MetaTrader5")
        print("\nAlternatively, you can use the CSV import method.")
        return

    collector = MT5DataCollector()

    # Connect to MT5
    print("\nConnecting to MetaTrader 5...")
    if not collector.connect():
        print("Failed to connect. Make sure MT5 is running and logged in.")
        return

    try:
        # Collect data
        print("\nStarting data collection...")
        print(f"Symbols: {CONFIG['symbols']}")
        print(f"Timeframes: H1, H4, D1")
        print(f"Years: {CONFIG['years_of_data']}")
        print()

        data = collector.collect_all(
            symbols=CONFIG['symbols'],
            timeframes=['H1', 'H4', 'D1'],
            years=CONFIG['years_of_data']
        )

        # Summary
        print("\n" + "=" * 60)
        print("Collection Summary")
        print("=" * 60)
        print(f"Symbols collected: {collector.collection_stats['symbols_collected']}")
        print(f"Total bars: {collector.collection_stats['total_bars']:,}")
        print(f"Errors: {len(collector.collection_stats['errors'])}")
        print(f"Output directory: {collector.output_dir}")

        if collector.collection_stats['errors']:
            print("\nErrors encountered:")
            for err in collector.collection_stats['errors']:
                print(f"  - {err['symbol']} {err['timeframe']}: {err['error']}")

    finally:
        collector.disconnect()

    print("\nData collection complete!")


if __name__ == '__main__':
    main()
