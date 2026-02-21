"""
Paper Trading System
=====================
Runs live predictions on demo account without real execution.
Logs all signals and tracks hypothetical performance.

Usage:
    python paper_trader.py --symbol EURUSD --interval 60
"""

import os
import sys
import time
import json
import logging
import argparse
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np
import joblib

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.train_models import FeatureEngineering

try:
    import MetaTrader5 as mt5
except ImportError:
    print("ERROR: MetaTrader5 package not installed")
    print("Install with: pip install MetaTrader5")
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('paper_trading.log')
    ]
)
logger = logging.getLogger(__name__)


class PaperTrader:
    """
    Paper trading system that generates live ML predictions
    without executing real trades.
    """

    def __init__(self, model_dir: str):
        """
        Initialize paper trader.

        Args:
            model_dir: Directory containing trained models
        """
        self.model_dir = model_dir
        self.models_loaded = False

        # Load models
        self._load_models()

        # Paper trading state
        self.signals_history = []
        self.paper_positions = {}  # symbol -> position info
        self.paper_equity = 10000.0
        self.initial_equity = 10000.0

        # Signal log file
        self.signal_log = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'signal_log.json'
        )

    def _load_models(self):
        """Load trained ML models."""
        try:
            self.direction_model = joblib.load(
                os.path.join(self.model_dir, 'direction_predictor.joblib')
            )
            self.quality_model = joblib.load(
                os.path.join(self.model_dir, 'quality_scorer.joblib')
            )
            self.regime_model = joblib.load(
                os.path.join(self.model_dir, 'regime_classifier.joblib')
            )
            self.scaler = joblib.load(
                os.path.join(self.model_dir, 'scaler.joblib')
            )
            self.models_loaded = True
            logger.info("Models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            self.models_loaded = False

    def connect_mt5(self) -> bool:
        """Connect to MetaTrader 5."""
        if not mt5.initialize():
            logger.error(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        account_info = mt5.account_info()
        if account_info is None:
            logger.error("Failed to get account info")
            return False

        logger.info(f"Connected to MT5")
        logger.info(f"  Account: {account_info.login}")
        logger.info(f"  Server: {account_info.server}")
        logger.info(f"  Balance: ${account_info.balance:.2f}")
        logger.info(f"  Demo: {account_info.trade_mode == 0}")

        return True

    def get_latest_data(self, symbol: str, timeframe: int = mt5.TIMEFRAME_H1,
                        bars: int = 100) -> Optional[pd.DataFrame]:
        """
        Get latest OHLCV data from MT5.

        Args:
            symbol: Trading symbol
            timeframe: MT5 timeframe constant
            bars: Number of bars to fetch

        Returns:
            DataFrame with OHLCV data
        """
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)

        if rates is None or len(rates) == 0:
            logger.error(f"Failed to get rates for {symbol}")
            return None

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

        return df

    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators needed for features."""
        df = df.copy()

        # ATR
        high_low = df['high'] - df['low']
        high_close = abs(df['high'] - df['close'].shift())
        low_close = abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=14).mean()

        # ADX
        plus_dm = df['high'].diff()
        minus_dm = df['low'].diff().abs() * -1
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        minus_dm = minus_dm.abs()
        atr = tr.rolling(14).mean()
        plus_di = 100 * (plus_dm.rolling(14).mean() / (atr + 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).mean() / (atr + 1e-10))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.rolling(14).mean()

        return df

    def generate_prediction(self, df: pd.DataFrame) -> Dict:
        """
        Generate ML prediction from latest data.

        Args:
            df: DataFrame with OHLCV and indicators

        Returns:
            Dictionary with prediction results
        """
        if not self.models_loaded:
            return {"error": "Models not loaded"}

        # Reset index for feature generation
        df_reset = df.reset_index(drop=True)

        # Generate features
        features_df, feature_names = FeatureEngineering.create_features(df_reset)

        # Get last valid row
        if len(features_df) == 0:
            return {"error": "No valid features generated"}

        last_features = features_df.iloc[-1:].values

        # Check for NaN
        if np.isnan(last_features).any():
            return {"error": "Features contain NaN values"}

        # Scale features
        X = self.scaler.transform(last_features)

        # Predict
        direction = int(self.direction_model.predict(X)[0])
        quality = float(self.quality_model.predict(X)[0])
        regime = int(self.regime_model.predict(X)[0])

        # Map direction to string
        direction_map = {0: "SELL", 1: "HOLD", 2: "BUY"}
        regime_map = {
            0: "TREND_STRONG",
            1: "TREND_WEAK",
            2: "RANGING",
            3: "HIGH_VOLATILITY",
            4: "CHOPPY"
        }

        # Get direction probabilities if available
        try:
            direction_proba = self.direction_model.predict_proba(X)[0]
            confidence = float(max(direction_proba))
        except Exception:
            confidence = 0.5

        # Determine if we should trade
        min_quality = 50
        allowed_regimes = [0, 1, 2]  # Exclude HIGH_VOLATILITY and CHOPPY
        should_trade = (
            quality >= min_quality and
            regime in allowed_regimes and
            direction != 1  # Not HOLD
        )

        result = {
            "timestamp": datetime.now().isoformat(),
            "direction": direction_map[direction],
            "direction_code": direction,
            "confidence": round(confidence, 4),
            "quality": round(quality, 2),
            "regime": regime_map[regime],
            "regime_code": regime,
            "should_trade": should_trade,
            "current_price": float(df['close'].iloc[-1]),
            "current_atr": float(df['atr'].iloc[-1]) if 'atr' in df.columns else 0
        }

        return result

    def log_signal(self, symbol: str, prediction: Dict):
        """Log signal to file."""
        signal = {
            "symbol": symbol,
            **prediction
        }
        self.signals_history.append(signal)

        # Save to file
        try:
            existing = []
            if os.path.exists(self.signal_log):
                with open(self.signal_log, 'r') as f:
                    existing = json.load(f)

            existing.append(signal)

            # Keep last 1000 signals
            existing = existing[-1000:]

            with open(self.signal_log, 'w') as f:
                json.dump(existing, f, indent=2)

        except Exception as e:
            logger.error(f"Failed to save signal log: {e}")

    def run_once(self, symbol: str) -> Dict:
        """
        Run one prediction cycle.

        Args:
            symbol: Trading symbol

        Returns:
            Prediction dictionary
        """
        # Get latest data
        df = self.get_latest_data(symbol, mt5.TIMEFRAME_H1, 100)
        if df is None:
            return {"error": "Failed to get data"}

        # Add indicators
        df = self.add_indicators(df)

        # Generate prediction
        prediction = self.generate_prediction(df)

        # Log signal
        if "error" not in prediction:
            self.log_signal(symbol, prediction)

        return prediction

    def run_loop(self, symbol: str, interval_seconds: int = 60):
        """
        Run continuous prediction loop.

        Args:
            symbol: Trading symbol
            interval_seconds: Seconds between predictions
        """
        logger.info(f"Starting paper trading loop for {symbol}")
        logger.info(f"Prediction interval: {interval_seconds} seconds")
        logger.info("Press Ctrl+C to stop")

        last_bar_time = None

        while True:
            try:
                # Get latest data
                df = self.get_latest_data(symbol, mt5.TIMEFRAME_H1, 100)
                if df is None:
                    time.sleep(interval_seconds)
                    continue

                current_bar_time = df.index[-1]

                # Only predict on new bars
                if last_bar_time is not None and current_bar_time == last_bar_time:
                    time.sleep(interval_seconds)
                    continue

                last_bar_time = current_bar_time

                # Add indicators
                df = self.add_indicators(df)

                # Generate prediction
                prediction = self.generate_prediction(df)

                if "error" in prediction:
                    logger.warning(f"Prediction error: {prediction['error']}")
                else:
                    # Log signal
                    self.log_signal(symbol, prediction)

                    # Display
                    self._display_prediction(symbol, prediction)

                time.sleep(interval_seconds)

            except KeyboardInterrupt:
                logger.info("Paper trading stopped by user")
                break
            except Exception as e:
                logger.error(f"Error in loop: {e}")
                time.sleep(interval_seconds)

    def _display_prediction(self, symbol: str, prediction: Dict):
        """Display prediction in console."""
        print("\n" + "=" * 60)
        print(f"SIGNAL: {symbol} @ {prediction['timestamp']}")
        print("=" * 60)
        print(f"Direction: {prediction['direction']} "
              f"(confidence: {prediction['confidence']:.2%})")
        print(f"Quality: {prediction['quality']:.1f}/100")
        print(f"Regime: {prediction['regime']}")
        print(f"Current Price: {prediction['current_price']:.5f}")
        print(f"ATR: {prediction['current_atr']:.5f}")
        print("-" * 60)

        if prediction['should_trade']:
            print(f"ACTION: {prediction['direction']} signal!")
        else:
            reasons = []
            if prediction['quality'] < 50:
                reasons.append(f"quality too low ({prediction['quality']:.1f}<50)")
            if prediction['regime_code'] in [3, 4]:
                reasons.append(f"bad regime ({prediction['regime']})")
            if prediction['direction'] == "HOLD":
                reasons.append("direction is HOLD")
            print(f"ACTION: NO TRADE - {', '.join(reasons)}")

        print("=" * 60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Paper Trading System')
    parser.add_argument('--symbol', type=str, default='EURUSD',
                        help='Trading symbol (default: EURUSD)')
    parser.add_argument('--interval', type=int, default=60,
                        help='Seconds between checks (default: 60)')
    parser.add_argument('--once', action='store_true',
                        help='Run once and exit')

    args = parser.parse_args()

    # Find model directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(base_dir, 'saved_models', 'smart_ai')

    if not os.path.exists(model_dir):
        print(f"ERROR: Models not found in {model_dir}")
        print("Please run training first: python training/train_models.py")
        return

    print("=" * 60)
    print("PAPER TRADING SYSTEM")
    print("=" * 60)

    # Initialize
    trader = PaperTrader(model_dir)

    # Connect to MT5
    if not trader.connect_mt5():
        print("\nERROR: Could not connect to MT5")
        print("Make sure MT5 is running and you are logged in.")
        return

    try:
        if args.once:
            # Single prediction
            prediction = trader.run_once(args.symbol)
            if "error" in prediction:
                print(f"Error: {prediction['error']}")
            else:
                trader._display_prediction(args.symbol, prediction)
        else:
            # Continuous loop
            trader.run_loop(args.symbol, args.interval)
    finally:
        mt5.shutdown()
        print("\nPaper trading ended")


if __name__ == '__main__':
    main()
