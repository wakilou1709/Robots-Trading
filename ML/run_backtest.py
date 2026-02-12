"""
run_backtest.py - Backtest Runner for Trained Models
=====================================================
Tests the backtesting system with crypto and forex models.
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from backtesting.strategy import MLStrategy, StrategyConfig, RiskMode, BALANCED_CONFIG

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelWrapper:
    """Wrapper to load and use trained models for backtesting."""

    def __init__(self, model_dir: str, model_type: str = 'lightgbm'):
        """
        Load a trained model.

        Args:
            model_dir: Directory containing the model files
            model_type: 'lightgbm', 'xgboost', or 'neural_network'
        """
        self.model_dir = model_dir
        self.model_type = model_type
        self.model = None
        self.scaler = None
        self.feature_names = None

        self._load_model()

    def _load_model(self):
        """Load model files."""
        # Load scaler
        scaler_path = os.path.join(self.model_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            logger.info(f"Loaded scaler from {scaler_path}")

        # Load feature names
        feature_path = os.path.join(self.model_dir, 'feature_names.json')
        if os.path.exists(feature_path):
            with open(feature_path, 'r') as f:
                self.feature_names = json.load(f)
            logger.info(f"Loaded {len(self.feature_names)} feature names")

        # Load model based on type
        if self.model_type == 'lightgbm':
            import lightgbm as lgb
            model_path = os.path.join(self.model_dir, 'lightgbm_model.txt')
            if os.path.exists(model_path):
                self.model = lgb.Booster(model_file=model_path)
                logger.info(f"Loaded LightGBM model")

        elif self.model_type == 'xgboost':
            import xgboost as xgb
            model_path = os.path.join(self.model_dir, 'xgboost_model.json')
            if os.path.exists(model_path):
                self.model = xgb.Booster()
                self.model.load_model(model_path)
                logger.info(f"Loaded XGBoost model")

        elif self.model_type == 'neural_network':
            from tensorflow import keras
            model_path = os.path.join(self.model_dir, 'nn_model.keras')
            if os.path.exists(model_path):
                self.model = keras.models.load_model(model_path)
                logger.info(f"Loaded Neural Network model")

    def predict(self, features: np.ndarray) -> dict:
        """
        Make prediction.

        Args:
            features: Feature array (1, n_features)

        Returns:
            Dict with direction, confidence, etc.
        """
        if self.model is None:
            return {'direction': 'HOLD', 'confidence': 0.0}

        # Scale features
        if self.scaler is not None:
            features = self.scaler.transform(features)

        # Get prediction
        if self.model_type == 'lightgbm':
            prob = self.model.predict(features)[0]
        elif self.model_type == 'xgboost':
            import xgboost as xgb
            dmatrix = xgb.DMatrix(features)
            prob = self.model.predict(dmatrix)[0]
        else:  # neural_network
            prob = self.model.predict(features, verbose=0)[0][0]

        # Convert to direction
        if prob > 0.55:
            direction = 'LONG'
            confidence = prob
        elif prob < 0.45:
            direction = 'SHORT'
            confidence = 1 - prob
        else:
            direction = 'HOLD'
            confidence = 0.5

        return {
            'direction': direction,
            'confidence': float(confidence),
            'raw_prob': float(prob),
            'quality_score': float(confidence * 100),
            'no_trade': direction == 'HOLD',
            'regime': 'TREND_WEAK'  # Default
        }


def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate technical features for backtesting."""
    features = pd.DataFrame(index=df.index)

    close = df['close']
    high = df['high']
    low = df['low']
    volume = df['volume'] if 'volume' in df.columns else pd.Series(1, index=df.index)

    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    features['rsi_14'] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    features['macd'] = ema12 - ema26
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    features['macd_hist'] = features['macd'] - features['macd_signal']

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    features['bb_upper'] = sma20 + 2 * std20
    features['bb_lower'] = sma20 - 2 * std20
    features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / sma20
    features['bb_position'] = (close - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'] + 1e-10)

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    features['atr_14'] = tr.rolling(14).mean()

    # ADX
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    plus_di = 100 * (plus_dm.rolling(14).mean() / (features['atr_14'] + 1e-10))
    minus_di = 100 * (minus_dm.rolling(14).mean() / (features['atr_14'] + 1e-10))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    features['adx_14'] = dx.rolling(14).mean()

    # Returns
    features['returns_1'] = close.pct_change()
    features['returns_5'] = close.pct_change(5)
    features['returns_10'] = close.pct_change(10)

    # Volatility
    features['volatility_20'] = close.pct_change().rolling(20).std()

    # Moving averages
    features['sma_10'] = close.rolling(10).mean()
    features['sma_20'] = close.rolling(20).mean()
    features['sma_50'] = close.rolling(50).mean()
    features['ema_10'] = close.ewm(span=10).mean()
    features['ema_20'] = close.ewm(span=20).mean()

    # MA crossovers
    features['ma_cross_10_20'] = (features['sma_10'] > features['sma_20']).astype(float)
    features['ma_cross_20_50'] = (features['sma_20'] > features['sma_50']).astype(float)

    # Price position
    features['price_vs_sma20'] = (close - features['sma_20']) / features['sma_20']
    features['price_vs_sma50'] = (close - features['sma_50']) / features['sma_50']

    # High/Low range
    features['hl_range'] = (high - low) / close
    features['close_position'] = (close - low) / (high - low + 1e-10)

    # Volume features
    features['volume_sma'] = volume.rolling(20).mean()
    features['volume_ratio'] = volume / (features['volume_sma'] + 1e-10)

    # Momentum
    features['momentum_10'] = close / close.shift(10) - 1
    features['momentum_20'] = close / close.shift(20) - 1

    # Stochastic
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    features['stoch_k'] = 100 * (close - low_14) / (high_14 - low_14 + 1e-10)
    features['stoch_d'] = features['stoch_k'].rolling(3).mean()

    # Williams %R
    features['williams_r'] = -100 * (high_14 - close) / (high_14 - low_14 + 1e-10)

    # CCI
    typical_price = (high + low + close) / 3
    sma_tp = typical_price.rolling(20).mean()
    mad = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
    features['cci_20'] = (typical_price - sma_tp) / (0.015 * mad + 1e-10)

    # Clean up
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.ffill().fillna(0)

    return features


def run_backtest(symbol: str, model_dir: str, model_type: str = 'lightgbm',
                 start_date: str = None, end_date: str = None):
    """
    Run backtest for a symbol.

    Args:
        symbol: Trading pair
        model_dir: Directory with trained model
        model_type: Model type to use
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
    """
    logger.info(f"=" * 60)
    logger.info(f"Running backtest for {symbol}")
    logger.info(f"Model: {model_dir}")
    logger.info(f"=" * 60)

    # Load data
    data_paths = [
        os.path.join(SCRIPT_DIR, 'data', f'{symbol}_data.csv'),
        os.path.join(SCRIPT_DIR, 'data', 'crypto', f'{symbol}_15m.csv'),
        os.path.join(SCRIPT_DIR, 'data', 'binary', f'{symbol}_1h.csv'),
    ]

    df = None
    for path in data_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            logger.info(f"Loaded data from {path}")
            break

    if df is None:
        logger.error(f"No data found for {symbol}")
        return None

    # Prepare data
    df.columns = [c.lower() for c in df.columns]

    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.set_index('datetime')
    elif 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'])
        df = df.set_index('datetime')
    elif 'time' in df.columns:
        df['datetime'] = pd.to_datetime(df['time'])
        df = df.set_index('datetime')

    # Filter by date
    if start_date:
        df = df[df.index >= start_date]
    if end_date:
        df = df[df.index <= end_date]

    logger.info(f"Data range: {df.index[0]} to {df.index[-1]}")
    logger.info(f"Total bars: {len(df)}")

    # Calculate features
    features_df = calculate_features(df)

    # Load model
    model = ModelWrapper(model_dir, model_type)

    # Setup backtest parameters
    initial_capital = 10000.0
    risk_per_trade = 0.02
    spread_pips = 1.5
    commission_per_trade = 0.0002  # Approximate commission as price fraction

    # Strategy config
    strategy_config = StrategyConfig(
        name=f"ML_{symbol}",
        risk_mode=RiskMode.AGGRESSIVE,
        min_confidence=0.50,  # Lower threshold
        min_quality_score=0,  # No quality filter
        max_positions=3
    )

    strategy = MLStrategy(strategy_config)

    # Debug: track prediction statistics
    pred_stats = {'LONG': 0, 'SHORT': 0, 'HOLD': 0}

    # Prepare combined data
    combined = pd.concat([df[['open', 'high', 'low', 'close']], features_df], axis=1)
    combined = combined.dropna()

    # Skip warmup
    combined = combined.iloc[50:]

    logger.info(f"Running backtest with {len(combined)} bars...")

    # Simulate trades
    trades = []
    position = None
    equity = [initial_capital]

    feature_cols = [c for c in features_df.columns if c in combined.columns]

    for i in range(1, len(combined)):
        current_bar = combined.iloc[i]
        prev_bar = combined.iloc[i-1]

        current_price = current_bar['close']

        # Get features
        features = prev_bar[feature_cols].values.reshape(1, -1)

        # Get prediction
        try:
            prediction = model.predict(features)
            pred_stats[prediction['direction']] += 1
        except Exception as e:
            prediction = {'direction': 'HOLD', 'confidence': 0.0}
            pred_stats['HOLD'] += 1

        # Check for exit if in position
        if position is not None:
            exit_trade = False
            exit_reason = ""

            # Check stop loss
            if position['direction'] == 'LONG':
                if current_bar['low'] <= position['stop_loss']:
                    exit_trade = True
                    exit_reason = "Stop Loss"
                    exit_price = position['stop_loss']
                elif current_bar['high'] >= position['take_profit']:
                    exit_trade = True
                    exit_reason = "Take Profit"
                    exit_price = position['take_profit']
            else:  # SHORT
                if current_bar['high'] >= position['stop_loss']:
                    exit_trade = True
                    exit_reason = "Stop Loss"
                    exit_price = position['stop_loss']
                elif current_bar['low'] <= position['take_profit']:
                    exit_trade = True
                    exit_reason = "Take Profit"
                    exit_price = position['take_profit']

            # Time-based exit (max 20 bars)
            if not exit_trade and i - position['entry_bar'] >= 20:
                exit_trade = True
                exit_reason = "Time Exit"
                exit_price = current_price

            if exit_trade:
                # Calculate PnL
                if position['direction'] == 'LONG':
                    pnl = (exit_price - position['entry_price']) * position['size']
                else:
                    pnl = (position['entry_price'] - exit_price) * position['size']

                pnl -= commission_per_trade * position['size'] * 2  # Entry + exit

                trades.append({
                    'entry_time': position['entry_time'],
                    'exit_time': combined.index[i],
                    'direction': position['direction'],
                    'entry_price': position['entry_price'],
                    'exit_price': exit_price,
                    'size': position['size'],
                    'pnl': pnl,
                    'exit_reason': exit_reason
                })

                equity.append(equity[-1] + pnl)
                position = None

        # Check for entry if no position
        if position is None and prediction['direction'] in ['LONG', 'SHORT']:
            decision = strategy.should_trade(symbol, dict(prev_bar), prediction)

            if decision['trade']:
                # Calculate position size
                atr = prev_bar.get('atr_14', current_price * 0.01)

                if decision['direction'] == 'LONG':
                    stop_loss = current_price - 2 * atr
                    take_profit = current_price + 3 * atr
                else:
                    stop_loss = current_price + 2 * atr
                    take_profit = current_price - 3 * atr

                size = strategy.calculate_position_size(
                    equity[-1], current_price, stop_loss,
                    decision.get('risk_adjustment', 1.0)
                )

                position = {
                    'direction': decision['direction'],
                    'entry_price': current_price,
                    'entry_time': combined.index[i],
                    'entry_bar': i,
                    'stop_loss': stop_loss,
                    'take_profit': take_profit,
                    'size': size
                }

        # Update equity if no trade
        if len(equity) <= i:
            equity.append(equity[-1])

    # Close any remaining position
    if position is not None:
        exit_price = combined.iloc[-1]['close']
        if position['direction'] == 'LONG':
            pnl = (exit_price - position['entry_price']) * position['size']
        else:
            pnl = (position['entry_price'] - exit_price) * position['size']

        trades.append({
            'entry_time': position['entry_time'],
            'exit_time': combined.index[-1],
            'direction': position['direction'],
            'entry_price': position['entry_price'],
            'exit_price': exit_price,
            'size': position['size'],
            'pnl': pnl,
            'exit_reason': 'End of Data'
        })
        equity.append(equity[-1] + pnl)

    # Log prediction stats
    logger.info(f"Prediction stats: LONG={pred_stats['LONG']}, SHORT={pred_stats['SHORT']}, HOLD={pred_stats['HOLD']}")

    # Calculate metrics
    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()

    if len(trades_df) > 0:
        total_trades = len(trades_df)
        winning_trades = len(trades_df[trades_df['pnl'] > 0])
        losing_trades = len(trades_df[trades_df['pnl'] < 0])
        win_rate = winning_trades / total_trades * 100

        total_pnl = trades_df['pnl'].sum()
        avg_win = trades_df[trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0

        profit_factor = abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum() /
                          (trades_df[trades_df['pnl'] < 0]['pnl'].sum() + 1e-10))

        # Calculate max drawdown
        equity_series = pd.Series(equity)
        rolling_max = equity_series.cummax()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = drawdown.min() * 100

        # Calculate Sharpe
        returns = pd.Series(equity).pct_change().dropna()
        sharpe = returns.mean() / (returns.std() + 1e-10) * np.sqrt(252)

        results = {
            'symbol': symbol,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe,
            'final_equity': equity[-1],
            'return_pct': (equity[-1] - initial_capital) / initial_capital * 100
        }

        # Print results
        logger.info("\n" + "=" * 60)
        logger.info("BACKTEST RESULTS")
        logger.info("=" * 60)
        logger.info(f"Symbol: {symbol}")
        logger.info(f"Total Trades: {total_trades}")
        logger.info(f"Win Rate: {win_rate:.1f}%")
        logger.info(f"Profit Factor: {profit_factor:.2f}")
        logger.info(f"Total PnL: ${total_pnl:.2f}")
        logger.info(f"Max Drawdown: {max_drawdown:.1f}%")
        logger.info(f"Sharpe Ratio: {sharpe:.2f}")
        logger.info(f"Final Equity: ${equity[-1]:.2f}")
        logger.info(f"Return: {results['return_pct']:.1f}%")
        logger.info("=" * 60)

        return results
    else:
        logger.warning("No trades generated!")
        return {'symbol': symbol, 'total_trades': 0}


def main():
    parser = argparse.ArgumentParser(description='Run ML Model Backtest')
    parser.add_argument('--symbol', type=str, default='EURUSD',
                        help='Symbol to backtest')
    parser.add_argument('--model-type', type=str, default='forex_expert',
                        choices=['forex_expert', 'crypto_expert', 'crypto_integrated',
                                'binary_improved', 'binary_integrated'],
                        help='Model type to use')
    parser.add_argument('--algorithm', type=str, default='lightgbm',
                        choices=['lightgbm', 'xgboost', 'neural_network'],
                        help='Algorithm to use')
    parser.add_argument('--start-date', type=str, default=None,
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                        help='End date (YYYY-MM-DD)')
    parser.add_argument('--all', action='store_true',
                        help='Run backtest for all available symbols')

    args = parser.parse_args()

    # Model directories
    model_dirs = {
        'forex_expert': os.path.join(SCRIPT_DIR, 'saved_models', 'forex_expert'),
        'crypto_expert': os.path.join(SCRIPT_DIR, 'saved_models', 'crypto_expert'),
        'crypto_integrated': os.path.join(SCRIPT_DIR, 'saved_models', 'crypto_integrated'),
        'binary_improved': os.path.join(SCRIPT_DIR, 'saved_models', 'binary_improved'),
        'binary_integrated': os.path.join(SCRIPT_DIR, 'saved_models', 'binary_integrated'),
    }

    model_dir = model_dirs.get(args.model_type)

    if not os.path.exists(model_dir):
        logger.error(f"Model directory not found: {model_dir}")
        return

    if args.all:
        # Run for all available symbols
        symbols = {
            'forex_expert': ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD'],
            'crypto_expert': ['BTCUSDT', 'ETHUSDT'],
            'crypto_integrated': ['BTCUSDT', 'ETHUSDT'],
            'binary_improved': ['EURUSD', 'GBPUSD', 'USDJPY'],
            'binary_integrated': ['EURUSD', 'GBPUSD', 'USDJPY'],
        }

        all_results = []
        for symbol in symbols.get(args.model_type, [args.symbol]):
            result = run_backtest(symbol, model_dir, args.algorithm,
                                 args.start_date, args.end_date)
            if result:
                all_results.append(result)

        # Summary
        if all_results:
            print("\n" + "=" * 60)
            print("SUMMARY - ALL SYMBOLS")
            print("=" * 60)
            for r in all_results:
                print(f"{r['symbol']}: {r['total_trades']} trades, "
                      f"Win Rate: {r.get('win_rate', 0):.1f}%, "
                      f"Return: {r.get('return_pct', 0):.1f}%")
    else:
        run_backtest(args.symbol, model_dir, args.algorithm,
                    args.start_date, args.end_date)


if __name__ == "__main__":
    main()
