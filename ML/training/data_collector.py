"""
ProTrendEA ML - Data Collector
Collects historical data from MT5 for model training
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import os
import logging

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("Warning: MetaTrader5 library not available")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollector:
    """
    Collects and processes historical trading data from MT5.
    """

    SYMBOLS = ['EURUSD', 'GBPUSD', 'USDJPY', 'USDCHF', 'AUDUSD', 'USDCAD', 'NZDUSD']

    TIMEFRAMES = {
        'M1': mt5.TIMEFRAME_M1 if MT5_AVAILABLE else 1,
        'M5': mt5.TIMEFRAME_M5 if MT5_AVAILABLE else 5,
        'M15': mt5.TIMEFRAME_M15 if MT5_AVAILABLE else 15,
        'M30': mt5.TIMEFRAME_M30 if MT5_AVAILABLE else 30,
        'H1': mt5.TIMEFRAME_H1 if MT5_AVAILABLE else 60,
        'H4': mt5.TIMEFRAME_H4 if MT5_AVAILABLE else 240,
        'D1': mt5.TIMEFRAME_D1 if MT5_AVAILABLE else 1440
    }

    def __init__(self, symbols: Optional[List[str]] = None):
        """
        Initialize data collector.

        Args:
            symbols: List of symbols to collect data for
        """
        self.symbols = symbols or self.SYMBOLS
        self.connected = False

    def connect(self) -> bool:
        """Connect to MT5 terminal"""
        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 library not available")
            return False

        if not mt5.initialize():
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        self.connected = True
        logger.info("Connected to MT5")
        return True

    def disconnect(self):
        """Disconnect from MT5"""
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            logger.info("Disconnected from MT5")

    def collect_ohlcv(self, symbol: str, timeframe: str = 'H1',
                      start_date: Optional[datetime] = None,
                      end_date: Optional[datetime] = None,
                      bars: int = 50000) -> Optional[pd.DataFrame]:
        """
        Collect OHLCV data for a symbol.

        Args:
            symbol: Trading symbol
            timeframe: Timeframe string (H1, H4, D1, etc.)
            start_date: Start date
            end_date: End date (default: now)
            bars: Number of bars if dates not specified

        Returns:
            DataFrame with OHLCV data
        """
        if not MT5_AVAILABLE:
            logger.warning("Using dummy data - MT5 not available")
            return self._generate_dummy_data(bars)

        if not self.connected:
            if not self.connect():
                return None

        tf = self.TIMEFRAMES.get(timeframe, mt5.TIMEFRAME_H1)

        if start_date and end_date:
            rates = mt5.copy_rates_range(symbol, tf, start_date, end_date)
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, bars)

        if rates is None or len(rates) == 0:
            logger.error(f"Failed to get data for {symbol}: {mt5.last_error()}")
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)

        logger.info(f"Collected {len(df)} bars for {symbol}")
        return df

    def calculate_indicators(self, df: pd.DataFrame,
                            ema_periods: Tuple[int, int, int] = (9, 21, 50),
                            adx_period: int = 14,
                            rsi_period: int = 14,
                            atr_period: int = 14) -> pd.DataFrame:
        """
        Calculate technical indicators.

        Args:
            df: DataFrame with OHLCV data
            ema_periods: EMA periods (fast, medium, slow)
            adx_period: ADX period
            rsi_period: RSI period
            atr_period: ATR period

        Returns:
            DataFrame with indicators
        """
        df = df.copy()

        # EMAs
        df['ema_fast'] = df['close'].ewm(span=ema_periods[0], adjust=False).mean()
        df['ema_medium'] = df['close'].ewm(span=ema_periods[1], adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=ema_periods[2], adjust=False).mean()

        # Previous EMAs
        df['ema_fast_prev'] = df['ema_fast'].shift(1)
        df['ema_medium_prev'] = df['ema_medium'].shift(1)

        # RSI
        df['rsi_value'] = self._calculate_rsi(df['close'], rsi_period)
        df['rsi_prev'] = df['rsi_value'].shift(1)

        # ATR
        df['atr_value'] = self._calculate_atr(df, atr_period)

        # ADX
        df['adx_value'], df['adx_plus_di'], df['adx_minus_di'] = self._calculate_adx(df, adx_period)

        # MACD
        df['macd_main'], df['macd_signal'], df['macd_histogram'] = self._calculate_macd(df['close'])
        df['macd_hist_prev'] = df['macd_histogram'].shift(1)

        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + 2 * bb_std
        df['bb_lower'] = df['bb_middle'] - 2 * bb_std

        # Price columns
        df['price_close'] = df['close']
        df['price_high'] = df['high']
        df['price_low'] = df['low']
        df['price_open'] = df['open']

        # Drop only rows where essential indicators are NaN
        essential_cols = ['ema_fast', 'ema_slow', 'rsi_value', 'atr_value', 'adx_value']
        df = df.dropna(subset=essential_cols)

        return df

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ATR"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr

    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate ADX with +DI and -DI"""
        high = df['high']
        low = df['low']
        close = df['close']

        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Directional Movement
        up_move = high - high.shift()
        down_move = low.shift() - low

        # Create Series with proper index
        plus_dm = pd.Series(
            np.where((up_move > down_move) & (up_move > 0), up_move, 0),
            index=df.index
        )
        minus_dm = pd.Series(
            np.where((down_move > up_move) & (down_move > 0), down_move, 0),
            index=df.index
        )

        # Smooth with Wilder's smoothing
        atr = tr.ewm(span=period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr
        minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr

        # ADX - handle division by zero
        di_sum = plus_di + minus_di
        di_sum = di_sum.replace(0, np.nan)
        dx = 100 * abs(plus_di - minus_di) / di_sum
        adx = dx.ewm(span=period, adjust=False).mean()

        return adx, plus_di, minus_di

    def _calculate_macd(self, prices: pd.Series,
                        fast: int = 12, slow: int = 26,
                        signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calculate MACD"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()

        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    def _generate_dummy_data(self, bars: int) -> pd.DataFrame:
        """Generate dummy data for testing without MT5"""
        dates = pd.date_range(end=datetime.now(), periods=bars, freq='H')
        np.random.seed(42)

        price = 1.1000
        data = []

        for i in range(bars):
            change = np.random.randn() * 0.001
            price += change

            high = price + abs(np.random.randn() * 0.0005)
            low = price - abs(np.random.randn() * 0.0005)

            data.append({
                'open': price - change / 2,
                'high': high,
                'low': low,
                'close': price,
                'tick_volume': np.random.randint(100, 10000),
                'spread': np.random.randint(1, 5),
                'real_volume': 0
            })

        df = pd.DataFrame(data, index=dates)
        return df

    def create_labels(self, df: pd.DataFrame, forward_periods: int = 5,
                      min_profit_atr: float = 1.0) -> pd.DataFrame:
        """
        Create target labels for training.

        Args:
            df: DataFrame with indicators
            forward_periods: Periods to look ahead
            min_profit_atr: Minimum profit in ATR units for BUY/SELL label

        Returns:
            DataFrame with labels
        """
        df = df.copy()

        # Forward return
        df['forward_return'] = df['close'].shift(-forward_periods) / df['close'] - 1

        # ATR-normalized forward move
        df['forward_atr'] = df['forward_return'] / (df['atr_value'] / df['close'])

        # Labels: 0=SELL, 1=HOLD, 2=BUY
        conditions = [
            df['forward_atr'] > min_profit_atr,   # BUY would be profitable
            df['forward_atr'] < -min_profit_atr   # SELL would be profitable
        ]
        choices = [2, 0]
        df['label'] = np.select(conditions, choices, default=1)

        # Remove rows without forward data
        df = df.iloc[:-forward_periods]

        return df

    def collect_all_symbols(self, timeframe: str = 'H1',
                           years_back: float = 2) -> Dict[str, pd.DataFrame]:
        """
        Collect data for all symbols.

        Args:
            timeframe: Timeframe
            years_back: Years of historical data

        Returns:
            Dictionary of DataFrames per symbol
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=int(years_back * 365))

        all_data = {}

        for symbol in self.symbols:
            logger.info(f"Collecting {symbol}...")

            df = self.collect_ohlcv(symbol, timeframe, start_date, end_date)

            if df is not None and len(df) > 0:
                logger.info(f"  Raw data: {len(df)} rows")

                # Calculate indicators
                df = self.calculate_indicators(df)
                logger.info(f"  After indicators: {len(df)} rows")

                # Create labels
                if len(df) > 10:  # Need enough data for labels
                    df = self.create_labels(df)
                    logger.info(f"  After labels: {len(df)} rows")

                    if len(df) > 0:
                        df['symbol'] = symbol
                        all_data[symbol] = df
                    else:
                        logger.warning(f"  No data left after labeling for {symbol}")
                else:
                    logger.warning(f"  Not enough data for {symbol}")

        return all_data

    def save_data(self, data: Dict[str, pd.DataFrame], path: str):
        """Save collected data to disk (only if data is not empty)"""
        if not data:
            logger.warning("No data to save")
            return

        os.makedirs(path, exist_ok=True)

        for symbol, df in data.items():
            if len(df) > 0:
                file_path = os.path.join(path, f'{symbol}_data.csv')
                df.to_csv(file_path)
                logger.info(f"Saved {len(df)} rows to {file_path}")
            else:
                logger.warning(f"Skipping {symbol} - no data")

    def load_data(self, path: str) -> Dict[str, pd.DataFrame]:
        """Load data from disk"""
        data = {}

        for file in os.listdir(path):
            if file.endswith('_data.csv'):
                symbol = file.replace('_data.csv', '')
                file_path = os.path.join(path, file)
                df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                data[symbol] = df
                logger.info(f"Loaded {len(df)} rows from {file_path}")

        return data
