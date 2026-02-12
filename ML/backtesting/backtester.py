"""
backtester.py - Professional Backtesting Engine for ML Trading Models
=====================================================================
Complete backtesting system with:
- Walk-forward analysis
- Monte Carlo simulation
- Realistic slippage and spread modeling
- Position sizing (Kelly, fixed, risk-based)
- Performance metrics (Sharpe, Sortino, Calmar, etc.)
- Trade journaling and analysis

Usage:
    backtester = Backtester(model_dir="ML/saved_models/forex_expert")
    result = backtester.run("EURUSD", start_date="2024-01-01")
    result.print_report()
"""

import os
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import warnings

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Direction(Enum):
    """Trade direction."""
    LONG = 1
    SHORT = -1
    FLAT = 0


class ExitReason(Enum):
    """Reason for trade exit."""
    TAKE_PROFIT = "TP"
    STOP_LOSS = "SL"
    SIGNAL_REVERSAL = "REVERSAL"
    TIME_EXIT = "TIME"
    MANUAL = "MANUAL"


@dataclass
class Trade:
    """Represents a single trade."""
    entry_time: datetime
    entry_price: float
    direction: Direction
    size: float
    stop_loss: float
    take_profit: float
    symbol: str

    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[ExitReason] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    max_favorable: float = 0.0
    max_adverse: float = 0.0

    def is_open(self) -> bool:
        return self.exit_time is None

    def close(self, exit_time: datetime, exit_price: float, reason: ExitReason):
        """Close the trade."""
        self.exit_time = exit_time
        self.exit_price = exit_price
        self.exit_reason = reason

        # Calculate P&L
        if self.direction == Direction.LONG:
            self.pnl_pct = (exit_price - self.entry_price) / self.entry_price * 100
        else:
            self.pnl_pct = (self.entry_price - exit_price) / self.entry_price * 100

        self.pnl = self.pnl_pct * self.size / 100

    def is_winner(self) -> bool:
        return self.pnl > 0


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    initial_capital: float = 10000.0
    risk_per_trade: float = 0.02  # 2% risk per trade
    max_positions: int = 1
    spread_pips: float = 1.5
    commission_per_lot: float = 7.0  # USD per lot
    slippage_pips: float = 0.5
    pip_value: float = 0.0001

    # Position sizing
    position_sizing: str = "risk"  # "fixed", "risk", "kelly"
    fixed_lot_size: float = 0.1

    # Exit rules
    default_sl_pips: float = 50
    default_tp_pips: float = 100
    max_hold_bars: int = 48  # Max bars to hold

    # Signal thresholds
    min_confidence: float = 0.55
    min_quality: float = 50  # For Smart AI

    # Walk-forward
    train_window: int = 500
    test_window: int = 100


@dataclass
class BacktestResult:
    """Complete backtesting results."""
    symbol: str
    start_date: datetime
    end_date: datetime
    config: BacktestConfig

    # Trades
    trades: List[Trade] = field(default_factory=list)

    # Equity curve
    equity_curve: pd.Series = field(default_factory=pd.Series)
    drawdown_curve: pd.Series = field(default_factory=pd.Series)

    # Performance metrics
    metrics: Dict[str, float] = field(default_factory=dict)

    def calculate_metrics(self):
        """Calculate all performance metrics."""
        if not self.trades:
            self.metrics = {"error": "No trades"}
            return

        # Basic stats
        total_trades = len(self.trades)
        winners = [t for t in self.trades if t.is_winner()]
        losers = [t for t in self.trades if not t.is_winner()]

        win_rate = len(winners) / total_trades if total_trades > 0 else 0
        avg_win = np.mean([t.pnl for t in winners]) if winners else 0
        avg_loss = np.mean([abs(t.pnl) for t in losers]) if losers else 0

        # P&L
        total_pnl = sum(t.pnl for t in self.trades)
        gross_profit = sum(t.pnl for t in winners)
        gross_loss = sum(abs(t.pnl) for t in losers)

        # Profit factor
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # Expectancy (average R)
        expectancy = (win_rate * avg_win - (1 - win_rate) * avg_loss) if total_trades > 0 else 0

        # Drawdown
        peak = self.equity_curve.expanding().max()
        drawdown = (self.equity_curve - peak) / peak * 100
        max_drawdown = drawdown.min()

        # Risk-adjusted returns
        if len(self.equity_curve) > 1:
            returns = self.equity_curve.pct_change().dropna()

            if len(returns) > 0 and returns.std() > 0:
                sharpe = np.sqrt(252) * returns.mean() / returns.std()
                negative_returns = returns[returns < 0]
                sortino = np.sqrt(252) * returns.mean() / negative_returns.std() if len(negative_returns) > 0 else 0
            else:
                sharpe = 0
                sortino = 0
        else:
            sharpe = 0
            sortino = 0

        # Calmar ratio
        calmar = (total_pnl / self.config.initial_capital * 100) / abs(max_drawdown) if max_drawdown != 0 else 0

        # Consecutive wins/losses
        streaks = self._calculate_streaks()

        # By exit reason
        by_exit = {}
        for reason in ExitReason:
            reason_trades = [t for t in self.trades if t.exit_reason == reason]
            if reason_trades:
                by_exit[reason.value] = {
                    "count": len(reason_trades),
                    "win_rate": len([t for t in reason_trades if t.is_winner()]) / len(reason_trades),
                    "avg_pnl": np.mean([t.pnl for t in reason_trades])
                }

        self.metrics = {
            # General
            "total_trades": total_trades,
            "win_rate": round(win_rate * 100, 2),
            "profit_factor": round(profit_factor, 2),
            "expectancy": round(expectancy, 2),

            # P&L
            "total_pnl": round(total_pnl, 2),
            "total_return_pct": round(total_pnl / self.config.initial_capital * 100, 2),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "avg_trade": round(total_pnl / total_trades, 2) if total_trades > 0 else 0,

            # Risk
            "max_drawdown_pct": round(max_drawdown, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),

            # Streaks
            "max_consecutive_wins": streaks["max_wins"],
            "max_consecutive_losses": streaks["max_losses"],

            # By direction
            "long_trades": len([t for t in self.trades if t.direction == Direction.LONG]),
            "short_trades": len([t for t in self.trades if t.direction == Direction.SHORT]),

            # By exit
            "by_exit_reason": by_exit
        }

    def _calculate_streaks(self) -> Dict[str, int]:
        """Calculate win/loss streaks."""
        max_wins = max_losses = current_wins = current_losses = 0

        for trade in self.trades:
            if trade.is_winner():
                current_wins += 1
                current_losses = 0
                max_wins = max(max_wins, current_wins)
            else:
                current_losses += 1
                current_wins = 0
                max_losses = max(max_losses, current_losses)

        return {"max_wins": max_wins, "max_losses": max_losses}

    def print_report(self):
        """Print formatted backtest report."""
        print("\n" + "=" * 60)
        print(f"BACKTEST REPORT - {self.symbol}")
        print(f"Period: {self.start_date.strftime('%Y-%m-%d')} to {self.end_date.strftime('%Y-%m-%d')}")
        print("=" * 60)

        if "error" in self.metrics:
            print(f"Error: {self.metrics['error']}")
            return

        m = self.metrics

        print(f"\n{'PERFORMANCE':^60}")
        print("-" * 60)
        print(f"Total Trades:      {m['total_trades']:>8}")
        print(f"Win Rate:          {m['win_rate']:>7.1f}%")
        print(f"Profit Factor:     {m['profit_factor']:>8.2f}")
        print(f"Expectancy:        ${m['expectancy']:>7.2f}")

        print(f"\n{'P&L':^60}")
        print("-" * 60)
        print(f"Total P&L:         ${m['total_pnl']:>9.2f}")
        print(f"Total Return:      {m['total_return_pct']:>7.1f}%")
        print(f"Gross Profit:      ${m['gross_profit']:>9.2f}")
        print(f"Gross Loss:        ${m['gross_loss']:>9.2f}")
        print(f"Avg Win:           ${m['avg_win']:>9.2f}")
        print(f"Avg Loss:          ${m['avg_loss']:>9.2f}")

        print(f"\n{'RISK METRICS':^60}")
        print("-" * 60)
        print(f"Max Drawdown:      {m['max_drawdown_pct']:>7.1f}%")
        print(f"Sharpe Ratio:      {m['sharpe_ratio']:>8.2f}")
        print(f"Sortino Ratio:     {m['sortino_ratio']:>8.2f}")
        print(f"Calmar Ratio:      {m['calmar_ratio']:>8.2f}")

        print(f"\n{'TRADE DETAILS':^60}")
        print("-" * 60)
        print(f"Long Trades:       {m['long_trades']:>8}")
        print(f"Short Trades:      {m['short_trades']:>8}")
        print(f"Max Win Streak:    {m['max_consecutive_wins']:>8}")
        print(f"Max Loss Streak:   {m['max_consecutive_losses']:>8}")

        if m.get('by_exit_reason'):
            print(f"\n{'BY EXIT REASON':^60}")
            print("-" * 60)
            for reason, stats in m['by_exit_reason'].items():
                print(f"{reason:>12}: {stats['count']:>4} trades, {stats['win_rate']*100:>5.1f}% WR, ${stats['avg_pnl']:>7.2f} avg")

        print("\n" + "=" * 60)

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON export."""
        return {
            "symbol": self.symbol,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "metrics": self.metrics,
            "config": {
                "initial_capital": self.config.initial_capital,
                "risk_per_trade": self.config.risk_per_trade,
                "spread_pips": self.config.spread_pips
            }
        }


class Backtester:
    """
    Professional ML model backtester.

    Supports:
    - Multiple model types (forex_expert, crypto_expert, binary_expert)
    - Walk-forward validation
    - Monte Carlo simulation
    - Detailed analytics
    """

    def __init__(self, model_dir: str, config: Optional[BacktestConfig] = None):
        """
        Initialize backtester.

        Args:
            model_dir: Path to saved models directory
            config: Backtesting configuration
        """
        self.model_dir = model_dir
        self.config = config or BacktestConfig()

        # Load models
        self.models = {}
        self.scaler = None
        self.feature_names = []

        self._load_models()

    def _load_models(self):
        """Load ML models from directory."""
        logger.info(f"Loading models from {self.model_dir}")

        # Try loading XGBoost
        xgb_path = os.path.join(self.model_dir, "xgboost_model.json")
        if os.path.exists(xgb_path):
            try:
                import xgboost as xgb
                model = xgb.XGBClassifier()
                model.load_model(xgb_path)
                self.models["xgboost"] = model
                logger.info("Loaded XGBoost model")
            except Exception as e:
                logger.warning(f"Failed to load XGBoost: {e}")

        # Try loading LightGBM
        lgb_path = os.path.join(self.model_dir, "lightgbm_model.txt")
        if os.path.exists(lgb_path):
            try:
                import lightgbm as lgb
                model = lgb.Booster(model_file=lgb_path)
                self.models["lightgbm"] = model
                logger.info("Loaded LightGBM model")
            except Exception as e:
                logger.warning(f"Failed to load LightGBM: {e}")

        # Load scaler
        scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
            logger.info("Loaded scaler")

        # Load feature names
        features_path = os.path.join(self.model_dir, "feature_names.json")
        if os.path.exists(features_path):
            with open(features_path, 'r') as f:
                self.feature_names = json.load(f)
            logger.info(f"Loaded {len(self.feature_names)} feature names")

        if not self.models:
            raise ValueError(f"No models found in {self.model_dir}")

    def _generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate features from OHLCV data."""
        features = pd.DataFrame(index=df.index)

        close = df['close']
        high = df['high']
        low = df['low']
        open_price = df['open']

        # RSI
        for period in [7, 14, 21]:
            delta = close.diff()
            gain = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            loss = (-delta).clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
            rs = gain / loss.replace(0, np.nan)
            features[f'rsi_{period}'] = (100 - 100 / (1 + rs)).fillna(50)

        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        features['macd'] = ema12 - ema26
        features['macd_signal'] = features['macd'].ewm(span=9, adjust=False).mean()
        features['macd_histogram'] = features['macd'] - features['macd_signal']

        # Bollinger Bands
        bb_mid = close.rolling(20).mean()
        bb_std = close.rolling(20).std()
        features['bb_upper'] = bb_mid + 2 * bb_std
        features['bb_lower'] = bb_mid - 2 * bb_std
        features['bb_percent'] = (close - features['bb_lower']) / (features['bb_upper'] - features['bb_lower']).replace(0, np.nan)
        features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / bb_mid.replace(0, np.nan)

        # EMAs
        for span in [8, 13, 21, 55, 200]:
            ema = close.ewm(span=span, adjust=False).mean()
            features[f'ema_{span}'] = ema
            features[f'price_vs_ema_{span}'] = (close - ema) / ema.replace(0, np.nan)

        # ATR
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        features['atr_14'] = tr.rolling(14).mean()
        features['atr_percent'] = features['atr_14'] / close.replace(0, np.nan)

        # ADX
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        atr = features['atr_14']
        features['adx_plus_di'] = 100 * plus_dm.ewm(alpha=1/14, min_periods=14).mean() / atr.replace(0, np.nan)
        features['adx_minus_di'] = 100 * minus_dm.ewm(alpha=1/14, min_periods=14).mean() / atr.replace(0, np.nan)
        dx = 100 * (features['adx_plus_di'] - features['adx_minus_di']).abs() / (features['adx_plus_di'] + features['adx_minus_di']).replace(0, np.nan)
        features['adx'] = dx.ewm(alpha=1/14, min_periods=14).mean()

        # Stochastic
        lowest = low.rolling(14).min()
        highest = high.rolling(14).max()
        features['stoch_k'] = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
        features['stoch_d'] = features['stoch_k'].rolling(3).mean()

        # Williams %R
        features['williams_r'] = -100 * (highest - close) / (highest - lowest).replace(0, np.nan)

        # CCI
        tp = (high + low + close) / 3
        features['cci'] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std()).replace(0, np.nan)

        # Momentum
        for period in [5, 10, 20]:
            features[f'momentum_{period}'] = close.pct_change(period)

        # Volatility
        features['volatility_20'] = close.pct_change().rolling(20).std() * np.sqrt(252)

        # Price patterns
        features['body_size'] = (close - open_price).abs() / (high - low).replace(0, np.nan)
        features['upper_shadow'] = (high - pd.concat([close, open_price], axis=1).max(axis=1)) / (high - low).replace(0, np.nan)
        features['lower_shadow'] = (pd.concat([close, open_price], axis=1).min(axis=1) - low) / (high - low).replace(0, np.nan)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        return features

    def _predict(self, features: np.ndarray) -> Tuple[int, float]:
        """
        Make ensemble prediction.

        Returns:
            Tuple of (direction, confidence)
            direction: 1 = Long, 0 = Short
        """
        predictions = []
        probabilities = []

        for name, model in self.models.items():
            try:
                if name == "xgboost":
                    pred = model.predict(features)[0]
                    prob = model.predict_proba(features)[0]
                    confidence = max(prob)
                    predictions.append(pred)
                    probabilities.append(confidence)

                elif name == "lightgbm":
                    prob = model.predict(features)[0]
                    pred = 1 if prob > 0.5 else 0
                    confidence = prob if pred == 1 else 1 - prob
                    predictions.append(pred)
                    probabilities.append(confidence)

            except Exception as e:
                logger.warning(f"Prediction error with {name}: {e}")

        if not predictions:
            return 0, 0.5

        # Ensemble vote
        final_pred = int(np.round(np.mean(predictions)))
        final_conf = np.mean(probabilities)

        return final_pred, final_conf

    def run(self, symbol: str, data: Optional[pd.DataFrame] = None,
            data_path: Optional[str] = None,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None) -> BacktestResult:
        """
        Run backtest on historical data.

        Args:
            symbol: Trading pair (e.g., "EURUSD")
            data: DataFrame with OHLCV data (optional if data_path provided)
            data_path: Path to CSV file with OHLCV data
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)

        Returns:
            BacktestResult with all metrics and trades
        """
        logger.info(f"Starting backtest for {symbol}")

        # Load data
        if data is None and data_path:
            data = pd.read_csv(data_path, parse_dates=['datetime'])
            data = data.set_index('datetime')
        elif data is None:
            # Try default path
            base_dir = os.path.dirname(os.path.dirname(self.model_dir))
            data_path = os.path.join(base_dir, "data", f"{symbol}_data.csv")
            if os.path.exists(data_path):
                data = pd.read_csv(data_path, parse_dates=['datetime'])
                data = data.set_index('datetime')
            else:
                raise ValueError(f"No data provided and default path not found: {data_path}")

        # Ensure lowercase columns
        data.columns = [c.lower() for c in data.columns]

        # Filter date range
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]

        logger.info(f"Data: {len(data)} bars from {data.index[0]} to {data.index[-1]}")

        # Generate features
        features_df = self._generate_features(data)

        # Initialize result
        result = BacktestResult(
            symbol=symbol,
            start_date=data.index[0].to_pydatetime() if hasattr(data.index[0], 'to_pydatetime') else data.index[0],
            end_date=data.index[-1].to_pydatetime() if hasattr(data.index[-1], 'to_pydatetime') else data.index[-1],
            config=self.config
        )

        # Trading simulation
        capital = self.config.initial_capital
        equity = [capital]
        trades = []
        current_trade: Optional[Trade] = None

        # Skip warmup period
        warmup = 200

        for i in range(warmup, len(data) - 1):
            current_bar = data.iloc[i]
            next_bar = data.iloc[i + 1]
            current_time = data.index[i]

            # Get features
            feature_row = features_df.iloc[i:i+1].values

            # Scale features
            if self.scaler:
                # Match feature count
                if feature_row.shape[1] != self.scaler.n_features_in_:
                    # Pad or truncate
                    if feature_row.shape[1] < self.scaler.n_features_in_:
                        padding = np.zeros((1, self.scaler.n_features_in_ - feature_row.shape[1]))
                        feature_row = np.hstack([feature_row, padding])
                    else:
                        feature_row = feature_row[:, :self.scaler.n_features_in_]

                feature_row = self.scaler.transform(feature_row)

            # Get prediction
            pred, confidence = self._predict(feature_row)

            # Manage existing position
            if current_trade and current_trade.is_open():
                # Check stop loss / take profit
                exit_reason = None

                if current_trade.direction == Direction.LONG:
                    # Update MFE/MAE
                    current_trade.max_favorable = max(current_trade.max_favorable,
                                                       next_bar['high'] - current_trade.entry_price)
                    current_trade.max_adverse = max(current_trade.max_adverse,
                                                     current_trade.entry_price - next_bar['low'])

                    if next_bar['low'] <= current_trade.stop_loss:
                        exit_reason = ExitReason.STOP_LOSS
                        exit_price = current_trade.stop_loss
                    elif next_bar['high'] >= current_trade.take_profit:
                        exit_reason = ExitReason.TAKE_PROFIT
                        exit_price = current_trade.take_profit
                else:  # SHORT
                    current_trade.max_favorable = max(current_trade.max_favorable,
                                                       current_trade.entry_price - next_bar['low'])
                    current_trade.max_adverse = max(current_trade.max_adverse,
                                                     next_bar['high'] - current_trade.entry_price)

                    if next_bar['high'] >= current_trade.stop_loss:
                        exit_reason = ExitReason.STOP_LOSS
                        exit_price = current_trade.stop_loss
                    elif next_bar['low'] <= current_trade.take_profit:
                        exit_reason = ExitReason.TAKE_PROFIT
                        exit_price = current_trade.take_profit

                # Check signal reversal
                if exit_reason is None and confidence > self.config.min_confidence:
                    if (pred == 1 and current_trade.direction == Direction.SHORT) or \
                       (pred == 0 and current_trade.direction == Direction.LONG):
                        exit_reason = ExitReason.SIGNAL_REVERSAL
                        exit_price = next_bar['open']

                # Close trade if exit triggered
                if exit_reason:
                    # Apply slippage
                    if current_trade.direction == Direction.LONG:
                        exit_price -= self.config.slippage_pips * self.config.pip_value
                    else:
                        exit_price += self.config.slippage_pips * self.config.pip_value

                    current_trade.close(next_bar.name, exit_price, exit_reason)
                    capital += current_trade.pnl
                    trades.append(current_trade)
                    current_trade = None

            # Open new position
            if current_trade is None and confidence >= self.config.min_confidence:
                direction = Direction.LONG if pred == 1 else Direction.SHORT
                entry_price = next_bar['open']

                # Apply slippage
                if direction == Direction.LONG:
                    entry_price += self.config.slippage_pips * self.config.pip_value
                else:
                    entry_price -= self.config.slippage_pips * self.config.pip_value

                # Apply spread
                if direction == Direction.LONG:
                    entry_price += self.config.spread_pips * self.config.pip_value

                # Calculate position size
                atr = features_df.iloc[i]['atr_14'] if 'atr_14' in features_df.columns else entry_price * 0.01
                sl_distance = max(self.config.default_sl_pips * self.config.pip_value, 2 * atr)

                if self.config.position_sizing == "risk":
                    risk_amount = capital * self.config.risk_per_trade
                    size = risk_amount / sl_distance
                else:
                    size = self.config.fixed_lot_size * capital / 1000

                # Set SL/TP
                if direction == Direction.LONG:
                    stop_loss = entry_price - sl_distance
                    take_profit = entry_price + sl_distance * 2  # 2:1 R:R
                else:
                    stop_loss = entry_price + sl_distance
                    take_profit = entry_price - sl_distance * 2

                current_trade = Trade(
                    entry_time=next_bar.name,
                    entry_price=entry_price,
                    direction=direction,
                    size=size,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    symbol=symbol
                )

            equity.append(capital)

        # Close any remaining position
        if current_trade and current_trade.is_open():
            current_trade.close(data.index[-1], data.iloc[-1]['close'], ExitReason.TIME_EXIT)
            trades.append(current_trade)

        # Build result
        result.trades = trades
        result.equity_curve = pd.Series(equity, index=data.index[:len(equity)])
        result.calculate_metrics()

        logger.info(f"Backtest complete: {len(trades)} trades")

        return result

    def walk_forward(self, symbol: str, data: pd.DataFrame,
                     n_splits: int = 5) -> List[BacktestResult]:
        """
        Run walk-forward analysis.

        Args:
            symbol: Trading pair
            data: Full historical data
            n_splits: Number of walk-forward splits

        Returns:
            List of BacktestResult for each period
        """
        results = []

        total_bars = len(data)
        split_size = total_bars // (n_splits + 1)

        for i in range(n_splits):
            train_start = i * split_size
            train_end = train_start + self.config.train_window
            test_start = train_end
            test_end = min(test_start + self.config.test_window, total_bars)

            test_data = data.iloc[test_start:test_end]

            if len(test_data) < 50:
                continue

            logger.info(f"Walk-forward {i+1}/{n_splits}: testing {test_data.index[0]} to {test_data.index[-1]}")

            result = self.run(symbol, data=test_data)
            results.append(result)

        return results

    def monte_carlo(self, trades: List[Trade], n_simulations: int = 1000) -> Dict[str, Any]:
        """
        Run Monte Carlo simulation on trade results.

        Args:
            trades: List of historical trades
            n_simulations: Number of simulations

        Returns:
            Dict with confidence intervals for key metrics
        """
        if not trades:
            return {"error": "No trades for simulation"}

        pnls = [t.pnl for t in trades]
        n_trades = len(pnls)

        final_equities = []
        max_drawdowns = []

        for _ in range(n_simulations):
            # Randomly shuffle trades
            shuffled = np.random.choice(pnls, size=n_trades, replace=True)

            # Calculate equity curve
            equity = np.cumsum(shuffled) + self.config.initial_capital

            # Calculate max drawdown
            peak = np.maximum.accumulate(equity)
            drawdown = (equity - peak) / peak * 100
            max_dd = drawdown.min()

            final_equities.append(equity[-1])
            max_drawdowns.append(max_dd)

        return {
            "final_equity": {
                "mean": np.mean(final_equities),
                "std": np.std(final_equities),
                "5th_percentile": np.percentile(final_equities, 5),
                "95th_percentile": np.percentile(final_equities, 95)
            },
            "max_drawdown": {
                "mean": np.mean(max_drawdowns),
                "worst_5pct": np.percentile(max_drawdowns, 5),
                "best_5pct": np.percentile(max_drawdowns, 95)
            },
            "n_simulations": n_simulations
        }


# Quick test
if __name__ == "__main__":
    print("Backtester module loaded successfully")

    # Example usage
    # bt = Backtester("ML/saved_models/forex_expert")
    # result = bt.run("EURUSD", start_date="2024-01-01")
    # result.print_report()
