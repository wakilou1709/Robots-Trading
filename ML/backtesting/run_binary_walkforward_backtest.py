"""
Binary Options Walk-Forward Backtest
======================================
Expanding-window walk-forward backtest for binary options on forex pairs.

Uses the proven forex feature engine (142 features) and stacking ensemble,
but with binary-specific labels and backtest logic.

Key differences from forex system:
- Labels: Simple direction at expiry (UP=1, DOWN=0)
- Backtest: Fixed 80% payout, -100% loss
- No position management (SL/TP/trailing irrelevant)
- Adaptive threshold: only trade when edge > breakeven (55.56%)
- 4-bar (H1) expiry to reduce noise

Usage:
    cd ML
    python -m backtesting.run_binary_walkforward_backtest
    python -m backtesting.run_binary_walkforward_backtest --symbol EURUSD
    python -m backtesting.run_binary_walkforward_backtest --all
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import Counter

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / '.env')
except ImportError:
    pass

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from smart_ai.markets.forex.forex_feature_engine import ForexFeatureEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings('ignore')

# Stable features (same as forex - proven across 11/11 folds)
STABLE_BINARY_FEATURES = [
    # Ichimoku
    'ichi_tk_dist', 'ichi_kumo_thickness', 'ichi_chikou_position',
    'ichi_price_vs_kumo', 'ichi_signal_strength',
    # Round numbers
    'dist_to_nearest_round', 'dist_to_nearest_above',
    'dist_to_nearest_below', 'between_rounds_position',
    # Volatility
    'atr_21', 'atr_14', 'atr_21_percentile', 'bb_position',
    # Moving averages
    'ma_spread_50_200', 'ema_200_dist', 'golden_cross', 'ema_9_21_cross',
    # Macro
    'dxy_value', 'yield_10y', 'yield_curve_spread',
    'dxy_pair_alignment', 'vix_level', 'risk_on_composite',
    # Multi-TF
    'mtf_alignment_strength', 'h4_trend', 'd1_trend',
    # Session
    'fx_session_quality', 'fx_london_session',
    # Momentum
    'rsi_14', 'macd_hist',
    # ADX
    'adx_14',
]

PAYOUT_RATE = 0.80
BREAKEVEN_WR = 1.0 / (1.0 + PAYOUT_RATE)  # 55.56%

@dataclass
class BinaryWalkForwardConfig:
    """Config for binary options walk-forward backtest."""
    initial_train_bars: int = 15000
    test_bars: int = 3000
    step_bars: int = 3000
    purge_bars: int = 72  # 3 days (shorter than forex since no position holding)
    feature_lookback: int = 300
    n_features: int = 50
    confidence_threshold: float = 0.58  # Higher than forex (need >55.56% WR)
    meta_threshold: float = 0.60
    initial_capital: float = 10000.0

    # Binary-specific
    expiry_bars: int = 4  # 4 hours H1 expiry
    payout_rate: float = 0.80
    stake_fraction: float = 0.02  # 2% of capital per trade
    max_trades_per_day: int = 6

    # Session filter (only trade during liquid hours)
    session_filter_enabled: bool = True
    allowed_hours: List[int] = field(default_factory=lambda: list(range(8, 20)))

    # Min viability
    min_win_rate: float = 56.0  # Must exceed breakeven
    min_profitable_folds_pct: float = 0.6


# ============================================================
# Data Loading
# ============================================================

def load_binary_data_csv(symbol: str) -> Optional[pd.DataFrame]:
    """Load H1 data from CSV for binary options backtest."""
    csv_paths = [
        BASE_DIR / "data" / f"{symbol}_data.csv",
        BASE_DIR / "data" / f"{symbol}_h1.csv",
        BASE_DIR / "data" / "binary" / f"{symbol}_1h.csv",
    ]

    for path in csv_paths:
        if path.exists():
            try:
                df = pd.read_csv(path, parse_dates=True)
                # Find datetime column
                dt_col = None
                for col in ['datetime', 'time', 'date', 'Date', 'Datetime']:
                    if col in df.columns:
                        dt_col = col
                        break
                if dt_col is None and df.columns[0] not in ['open', 'high', 'low', 'close']:
                    dt_col = df.columns[0]

                if dt_col:
                    df[dt_col] = pd.to_datetime(df[dt_col], utc=True).dt.tz_localize(None)
                    df.set_index(dt_col, inplace=True)

                # Standardize column names
                col_map = {}
                for col in df.columns:
                    lower = col.lower()
                    if lower in ['open', 'high', 'low', 'close', 'volume', 'spread']:
                        col_map[col] = lower
                df.rename(columns=col_map, inplace=True)

                # Rename tick_volume if present
                if 'tick_volume' in df.columns:
                    df.rename(columns={'tick_volume': 'volume'}, inplace=True)

                # Ensure we have OHLCV
                required = ['open', 'high', 'low', 'close']
                if not all(c in df.columns for c in required):
                    continue
                if 'volume' not in df.columns:
                    df['volume'] = 0

                df = df[['open', 'high', 'low', 'close', 'volume']].dropna()
                df = df.sort_index()

                logger.info(f"Loaded {len(df)} bars from {path}")
                return df
            except Exception as e:
                logger.warning(f"Error loading {path}: {e}")

    return None


def load_binary_data_mt5(symbol: str, n_bars: int = 50000) -> pd.DataFrame:
    """Load forex H1 data from MT5."""
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    variants = [symbol, f"{symbol}.a", f"{symbol}.", symbol.lower()]
    rates = None
    used_symbol = None
    for sym in variants:
        for bars in [n_bars, 50000, 20000]:
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, bars)
            if rates is not None and len(rates) > 0:
                used_symbol = sym
                break
        if used_symbol:
            break
    mt5.shutdown()

    if rates is None:
        raise RuntimeError(f"No {symbol} data from MT5")

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)

    logger.info(f"Loaded {len(df)} bars of {used_symbol} from MT5")
    return df


# ============================================================
# Label Creation (Binary-specific)
# ============================================================

def create_binary_labels(df: pd.DataFrame, expiry_bars: int = 4) -> pd.Series:
    """
    Create binary direction labels.

    Simple: is price UP or DOWN at expiry?
    1 = CALL (price up)
    0 = PUT (price down)

    No triple-barrier - just pure direction at fixed expiry.
    """
    close = df['close']
    future_close = close.shift(-expiry_bars)

    # Direction at expiry
    labels = (future_close > close).astype(float)

    # Remove ties (price unchanged) - mark as NaN
    unchanged = (future_close == close)
    labels[unchanged] = np.nan

    # Remove last bars (no future data)
    labels.iloc[-expiry_bars:] = np.nan

    return labels.dropna().astype(int)


# ============================================================
# Signal Generation
# ============================================================

def generate_binary_signals(
    test_df: pd.DataFrame,
    models: dict,
    scaler: RobustScaler,
    selected_features: list,
    ensemble_weights: np.ndarray,
    feature_engine: ForexFeatureEngine,
    symbol: str = 'EURUSD',
    confidence_threshold: float = 0.58,
    meta_model=None,
    meta_threshold: float = 0.60,
    stacking_meta=None,
) -> pd.DataFrame:
    """Generate binary options signals (CALL/PUT/SKIP)."""
    # Generate features
    features, _ = feature_engine.generate_all_features(test_df, symbol=symbol, mode='training')

    # Select features
    missing = [f for f in selected_features if f not in features.columns]
    for f in missing:
        features[f] = 0.0

    X = features[selected_features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    X_scaled = scaler.transform(X.values)

    # Base model predictions
    model_names_base = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    probas = {}
    for name in model_names_base:
        if name in models:
            probas[name] = models[name].predict_proba(X_scaled)

    # Stacking ensemble
    if stacking_meta is not None:
        stack_X = np.column_stack([probas[n][:, 1] for n in model_names_base if n in probas])
        ensemble_p1 = stacking_meta.predict_proba(stack_X)[:, 1]
        ensemble_proba = np.column_stack([1 - ensemble_p1, ensemble_p1])
    else:
        ensemble_proba = np.zeros((len(X), 2))
        for i, name in enumerate(model_names_base):
            if name in probas:
                ensemble_proba += ensemble_weights[i] * probas[name]

    bullish_prob = ensemble_proba[:, 1]
    confidence = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])

    # Direction: 2=CALL, 0=PUT, 1=SKIP
    direction = np.ones(len(X), dtype=int)  # Default SKIP

    call_mask = (bullish_prob > 0.5) & (confidence >= confidence_threshold)
    put_mask = (bullish_prob <= 0.5) & (confidence >= confidence_threshold)
    direction[call_mask] = 2  # CALL
    direction[put_mask] = 0   # PUT

    # Meta-filter (if available)
    if meta_model is not None:
        model_proba_cols = np.column_stack([probas[n][:, 1] for n in model_names_base if n in probas])
        model_dirs = (model_proba_cols > 0.5).astype(int)
        agreement = np.maximum(model_dirs.sum(axis=1), (1 - model_dirs).sum(axis=1))
        meta_X = np.column_stack([X_scaled, confidence.reshape(-1, 1), model_proba_cols, agreement.reshape(-1, 1)])
        meta_proba = meta_model.predict_proba(meta_X)[:, 1]
        high_conf = confidence >= 0.62
        meta_reject = (meta_proba < meta_threshold) & (direction != 1) & (~high_conf)
        direction[meta_reject] = 1  # SKIP

    signals = pd.DataFrame({
        'direction': direction,
        'confidence': confidence,
        'bullish_prob': bullish_prob,
    }, index=X.index)

    return signals


# ============================================================
# Binary Options Backtest Engine
# ============================================================

class BinaryBacktestEngine:
    """
    Simple binary options backtester.

    For each signal:
    - CALL (2): bet price goes up in expiry_bars
    - PUT (0): bet price goes down in expiry_bars
    - SKIP (1): no trade

    Payout: +80% if correct, -100% if wrong
    """

    def __init__(self, config: BinaryWalkForwardConfig):
        self.config = config
        self.capital = config.initial_capital
        self.trades = []
        self.equity_history = []

    def run(self, df: pd.DataFrame, signals: pd.DataFrame) -> Dict[str, Any]:
        """Run binary options backtest."""
        cfg = self.config
        capital = self.capital
        trades = []
        equity = [capital]
        equity_times = [df.index[0]]

        daily_trades = {}

        for i in range(len(signals)):
            idx = signals.index[i]
            direction = signals['direction'].iloc[i]
            confidence = signals['confidence'].iloc[i]

            if direction == 1:  # SKIP
                continue

            # Session filter
            if cfg.session_filter_enabled:
                hour = idx.hour if hasattr(idx, 'hour') else 0
                if hour not in cfg.allowed_hours:
                    continue

            # Max trades per day
            day_key = idx.date() if hasattr(idx, 'date') else idx
            daily_trades[day_key] = daily_trades.get(day_key, 0) + 1
            if daily_trades[day_key] > cfg.max_trades_per_day:
                continue

            # Check if we have enough future bars
            if idx not in df.index:
                continue
            df_idx = df.index.get_loc(idx)
            if df_idx + cfg.expiry_bars >= len(df):
                continue

            # Determine outcome
            entry_price = df['close'].iloc[df_idx]
            expiry_price = df['close'].iloc[df_idx + cfg.expiry_bars]

            is_call = (direction == 2)
            price_went_up = (expiry_price > entry_price)

            correct = (is_call and price_went_up) or (not is_call and not price_went_up)

            # Calculate P&L
            stake = capital * cfg.stake_fraction
            if correct:
                pnl = stake * cfg.payout_rate
            else:
                pnl = -stake

            capital += pnl

            trades.append({
                'entry_time': idx,
                'expiry_time': df.index[df_idx + cfg.expiry_bars],
                'direction': 'CALL' if is_call else 'PUT',
                'entry_price': entry_price,
                'expiry_price': expiry_price,
                'confidence': confidence,
                'correct': correct,
                'stake': stake,
                'pnl': pnl,
                'capital_after': capital,
            })

            equity.append(capital)
            equity_times.append(idx)

            if capital <= 0:
                logger.warning("Capital depleted!")
                break

        equity_curve = pd.Series(equity, index=equity_times)

        n_trades = len(trades)
        wins = sum(1 for t in trades if t['correct'])
        losses = n_trades - wins
        win_rate = wins / n_trades * 100 if n_trades > 0 else 0

        total_pnl = capital - self.capital

        # Max drawdown
        if len(equity) > 1:
            eq_arr = np.array(equity)
            peak = np.maximum.accumulate(eq_arr)
            dd = (eq_arr - peak) / peak
            max_dd = abs(dd.min()) * 100
        else:
            max_dd = 0

        # Expected return per trade
        if n_trades > 0:
            expected_return = (win_rate / 100) * cfg.payout_rate - (1 - win_rate / 100)
        else:
            expected_return = 0

        return {
            'trades': trades,
            'n_trades': n_trades,
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'final_capital': capital,
            'max_drawdown': max_dd,
            'equity_curve': equity_curve,
            'expected_return_per_trade': expected_return,
            'profitable': win_rate > BREAKEVEN_WR * 100,
        }


# ============================================================
# Walk-Forward Orchestrator
# ============================================================

class BinaryWalkForwardOrchestrator:
    """Runs expanding-window walk-forward backtest for binary options."""

    def __init__(self, config: BinaryWalkForwardConfig = None, symbol: str = 'EURUSD'):
        self.config = config or BinaryWalkForwardConfig()
        self.symbol = symbol
        self.fold_results = []
        self.all_trades = []
        self.equity_curves = []
        self.feature_stability = {}
        self._last_fold_artifacts = None

        self.fred_key = os.environ.get('FRED_API_KEY')
        if self.fred_key and self.fred_key == 'your_fred_api_key_here':
            self.fred_key = None

        self.feature_engine = ForexFeatureEngine(fred_api_key=self.fred_key)

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run the full expanding-window walk-forward backtest."""
        n_total = len(df)
        cfg = self.config
        current_capital = cfg.initial_capital

        print(f"\n{'='*70}")
        print(f"BINARY OPTIONS WALK-FORWARD BACKTEST: {self.symbol}")
        print(f"{'='*70}")
        print(f"Total bars: {n_total}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Expiry: {cfg.expiry_bars} bars ({cfg.expiry_bars}H)")
        print(f"Payout: {cfg.payout_rate*100:.0f}%")
        print(f"Breakeven WR: {BREAKEVEN_WR*100:.2f}%")
        print(f"Confidence threshold: {cfg.confidence_threshold:.0%}")
        print(f"Stake per trade: {cfg.stake_fraction*100:.1f}%")
        print(f"Initial train: {cfg.initial_train_bars} bars")

        train_end = cfg.initial_train_bars
        fold_num = 0

        while train_end + cfg.purge_bars + cfg.test_bars <= n_total:
            fold_num += 1
            test_start = train_end + cfg.purge_bars
            test_end = min(test_start + cfg.test_bars, n_total)

            print(f"\n{'='*70}")
            print(f"FOLD {fold_num} ({self.symbol})")
            print(f"{'='*70}")
            print(f"  Train: bars 0-{train_end} ({df.index[0].strftime('%Y-%m-%d')} to "
                  f"{df.index[train_end-1].strftime('%Y-%m-%d')})")
            print(f"  Purge: {cfg.purge_bars} bars")
            print(f"  Test:  bars {test_start}-{test_end} "
                  f"({df.index[test_start].strftime('%Y-%m-%d')} to "
                  f"{df.index[min(test_end-1, n_total-1)].strftime('%Y-%m-%d')})")
            print(f"  Capital: ${current_capital:,.2f}")

            try:
                fold_result = self._run_fold(
                    df, fold_num, train_end, test_start, test_end, current_capital
                )
                self.fold_results.append(fold_result)
                self.all_trades.extend(fold_result['trades'])
                if fold_result['equity_curve'] is not None:
                    self.equity_curves.append(fold_result['equity_curve'])
                current_capital = fold_result['final_capital']

                print(f"  Result: {fold_result['n_trades']} trades, "
                      f"WR={fold_result['win_rate']:.1f}%, "
                      f"P&L=${fold_result['total_pnl']:+.2f}, "
                      f"Capital=${current_capital:,.2f}")

            except Exception as e:
                logger.error(f"Fold {fold_num} failed: {e}")
                import traceback
                traceback.print_exc()
                self.fold_results.append({
                    'fold': fold_num, 'n_trades': 0, 'wins': 0, 'losses': 0,
                    'win_rate': 0, 'total_pnl': 0, 'final_capital': current_capital,
                    'max_drawdown': 0, 'trades': [], 'equity_curve': None,
                    'expected_return_per_trade': 0, 'profitable': False,
                    'test_start_date': df.index[test_start],
                    'test_end_date': df.index[min(test_end-1, n_total-1)],
                    'error': str(e),
                })

            train_end += cfg.step_bars

        self._log_feature_stability(fold_num)
        self._save_production_models()

        return self._build_summary(df, current_capital)

    def _run_fold(self, df, fold_num, train_end, test_start, test_end, current_capital):
        """Train models and backtest on one fold."""
        cfg = self.config
        np.random.seed(42 + fold_num)

        # === 1. Prepare training data ===
        train_df = df.iloc[:train_end].copy()

        print(f"  [1/6] Generating features on {len(train_df)} train bars...")
        train_features, all_feature_names = self.feature_engine.generate_all_features(
            train_df, symbol=self.symbol, mode='training'
        )

        # Create binary labels
        print(f"  [2/6] Creating binary labels (expiry={cfg.expiry_bars} bars)...")
        train_labels = create_binary_labels(train_df, expiry_bars=cfg.expiry_bars)

        # Align
        common_idx = train_features.index.intersection(train_labels.index)
        train_features = train_features.loc[common_idx]
        train_labels = train_labels.loc[common_idx]

        valid_mask = ~train_features.isna().any(axis=1) & ~train_labels.isna()
        train_features = train_features[valid_mask]
        train_labels = train_labels[valid_mask]
        train_features = train_features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        if len(train_features) < 1000:
            raise ValueError(f"Insufficient training data: {len(train_features)} samples")

        # Class balance check
        n_up = (train_labels == 1).sum()
        n_down = (train_labels == 0).sum()
        print(f"    Labels: {n_up} UP ({n_up/len(train_labels)*100:.1f}%), "
              f"{n_down} DOWN ({n_down/len(train_labels)*100:.1f}%)")

        # === 3. Feature selection ===
        available = set(train_features.columns)
        forced_features = [f for f in STABLE_BINARY_FEATURES if f in available]
        print(f"  [3/6] {len(forced_features)}/{len(STABLE_BINARY_FEATURES)} forced features available")

        remaining_slots = cfg.n_features - len(forced_features)
        if remaining_slots > 0:
            candidates = [f for f in all_feature_names if f in available and f not in forced_features]
            if candidates:
                mi_selected = self._select_features_mi(train_features, train_labels, candidates, remaining_slots)
                selected_features = forced_features + mi_selected
            else:
                selected_features = forced_features
        else:
            selected_features = forced_features[:cfg.n_features]

        print(f"    Total selected: {len(selected_features)} features")

        for feat in selected_features:
            self.feature_stability[feat] = self.feature_stability.get(feat, 0) + 1

        X_train = train_features[selected_features]
        y_train = train_labels

        # === 4. Scale ===
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train.values)
        y_train_arr = y_train.values

        # Train/val split (80/20, time-based)
        val_split = int(len(X_train_scaled) * 0.8)
        X_tr = X_train_scaled[:val_split]
        y_tr = y_train_arr[:val_split]
        X_va = X_train_scaled[val_split:]
        y_va = y_train_arr[val_split:]

        # === 5. Train 4 models ===
        print(f"  [4/6] Training 4 models ({len(X_tr)} train, {len(X_va)} val)...")
        models = {}

        # XGBoost (stronger regularization for binary - need precision)
        xgb_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=3, learning_rate=0.02,
            subsample=0.6, colsample_bytree=0.6, min_child_weight=10,
            gamma=0.3, reg_alpha=1.0, reg_lambda=3.0,
            random_state=42, n_jobs=-1, eval_metric='logloss'
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        models['xgboost'] = xgb_model

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.02,
            num_leaves=15, subsample=0.6, colsample_bytree=0.6,
            min_child_samples=50, reg_alpha=1.0, reg_lambda=3.0,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        models['lightgbm'] = lgb_model

        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_split=20,
            min_samples_leaf=15, max_features='sqrt',
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_tr, y_tr)
        models['random_forest'] = rf_model

        # Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.02,
            subsample=0.6, min_samples_split=20, min_samples_leaf=15,
            random_state=42
        )
        gb_model.fit(X_tr, y_tr)
        models['gradient_boosting'] = gb_model

        # Ensemble weights by validation accuracy
        val_accs = {}
        model_names_all = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
        for name in model_names_all:
            pred = models[name].predict(X_va)
            val_accs[name] = accuracy_score(y_va, pred)
            print(f"    {name}: val_acc={val_accs[name]:.4f}")

        weights = np.array([val_accs[n] for n in model_names_all])
        weights = weights / weights.sum()

        # === 5b. Stacking meta-learner ===
        val_probas = np.column_stack([
            models[n].predict_proba(X_va)[:, 1] for n in model_names_all
        ])
        stacking_meta = LogisticRegression(C=1.0, penalty='l2', max_iter=1000)
        stacking_meta.fit(val_probas, y_va)
        stack_acc = stacking_meta.score(val_probas, y_va)
        print(f"    stacking: val_acc={stack_acc:.4f}")

        # === 5c. Meta-model ===
        val_ensemble_proba = stacking_meta.predict_proba(val_probas)[:, 1]
        val_ensemble_pred = (val_ensemble_proba > 0.5).astype(int)
        meta_labels = (val_ensemble_pred == y_va).astype(int)

        val_confidence = np.maximum(val_ensemble_proba, 1 - val_ensemble_proba)
        val_model_proba_cols = val_probas[:, :4]
        val_model_dirs = (val_model_proba_cols > 0.5).astype(int)
        val_agreement = np.maximum(
            val_model_dirs.sum(axis=1), (1 - val_model_dirs).sum(axis=1)
        )
        meta_X = np.column_stack([X_va, val_confidence, val_model_proba_cols, val_agreement])

        meta_model = None
        if len(meta_X) > 100:
            meta_split = int(len(meta_X) * 0.7)
            meta_model = xgb.XGBClassifier(
                max_depth=3, n_estimators=300, learning_rate=0.05,
                min_child_weight=10, reg_alpha=1.0, reg_lambda=2.0,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, eval_metric='logloss'
            )
            meta_model.fit(
                meta_X[:meta_split], meta_labels[:meta_split],
                eval_set=[(meta_X[meta_split:], meta_labels[meta_split:])],
                verbose=False
            )
            meta_acc = accuracy_score(
                meta_labels[meta_split:], meta_model.predict(meta_X[meta_split:])
            )
            print(f"    meta-model: val_acc={meta_acc:.4f}")

        # === 6. Generate signals on test data ===
        print(f"  [5/6] Generating signals on test window...")
        buffer_start = max(0, test_start - cfg.feature_lookback)
        test_df_with_buffer = df.iloc[buffer_start:test_end].copy()

        signals = generate_binary_signals(
            test_df=test_df_with_buffer,
            models=models,
            scaler=scaler,
            selected_features=selected_features,
            ensemble_weights=weights,
            feature_engine=self.feature_engine,
            symbol=self.symbol,
            confidence_threshold=cfg.confidence_threshold,
            meta_model=meta_model,
            meta_threshold=cfg.meta_threshold,
            stacking_meta=stacking_meta,
        )

        # Trim to test period
        test_index = df.index[test_start:test_end]
        signals = signals.reindex(test_index)
        test_df_backtest = df.loc[test_index].copy()
        signals = signals.fillna({'direction': 1, 'confidence': 0.5, 'bullish_prob': 0.5})

        n_active = (signals['direction'] != 1).sum()
        print(f"    Active signals: {n_active} / {len(signals)}")

        # === 7. Run binary backtest ===
        print(f"  [6/6] Running binary backtest (capital=${current_capital:,.2f})...")

        bt_cfg = BinaryWalkForwardConfig(
            initial_capital=current_capital,
            expiry_bars=cfg.expiry_bars,
            payout_rate=cfg.payout_rate,
            stake_fraction=cfg.stake_fraction,
            max_trades_per_day=cfg.max_trades_per_day,
            session_filter_enabled=cfg.session_filter_enabled,
            allowed_hours=cfg.allowed_hours,
        )

        engine = BinaryBacktestEngine(bt_cfg)
        result = engine.run(test_df_backtest, signals)

        # Store artifacts
        self._last_fold_artifacts = {
            'models': models,
            'scaler': scaler,
            'stacking_meta': stacking_meta,
            'meta_model': meta_model,
            'selected_features': selected_features,
            'ensemble_weights': weights,
            'val_accuracies': val_accs,
            'fold_num': fold_num,
            'train_bars': train_end,
        }

        result['fold'] = fold_num
        result['test_start_date'] = test_index[0] if len(test_index) > 0 else None
        result['test_end_date'] = test_index[-1] if len(test_index) > 0 else None
        result['val_accuracies'] = val_accs

        return result

    def _select_features_mi(self, features_df, labels, candidates, n_select):
        """Select top features by mutual information."""
        try:
            from sklearn.feature_selection import mutual_info_classif
            X_cand = features_df[candidates].fillna(0)
            mi_scores = mutual_info_classif(X_cand, labels, random_state=42, n_neighbors=5)
            mi_df = pd.Series(mi_scores, index=candidates).sort_values(ascending=False)
            return mi_df.head(n_select).index.tolist()
        except Exception as e:
            logger.warning(f"MI selection failed: {e}")
            variances = features_df[candidates].var().sort_values(ascending=False)
            return variances.head(n_select).index.tolist()

    def _save_production_models(self):
        """Save last fold's models for production use."""
        if self._last_fold_artifacts is None:
            return

        save_dir = BASE_DIR / "saved_models" / "binary_walkforward" / self.symbol
        save_dir.mkdir(parents=True, exist_ok=True)

        art = self._last_fold_artifacts

        for name, model in art['models'].items():
            joblib.dump(model, save_dir / f"binary_{name}.joblib")

        joblib.dump(art['scaler'], save_dir / "binary_scaler.joblib")

        if art['stacking_meta'] is not None:
            joblib.dump(art['stacking_meta'], save_dir / "binary_stacking_meta.joblib")

        if art['meta_model'] is not None:
            joblib.dump(art['meta_model'], save_dir / "binary_meta_model.joblib")

        metadata = {
            'symbol': self.symbol,
            'selected_features': art['selected_features'],
            'ensemble_weights': art['ensemble_weights'].tolist(),
            'confidence_threshold': self.config.confidence_threshold,
            'meta_threshold': self.config.meta_threshold,
            'val_accuracies': art['val_accuracies'],
            'fold_num': art['fold_num'],
            'train_bars': art['train_bars'],
            'has_stacking_meta': art['stacking_meta'] is not None,
            'has_meta_model': art['meta_model'] is not None,
            'expiry_bars': self.config.expiry_bars,
            'payout_rate': self.config.payout_rate,
            'stake_fraction': self.config.stake_fraction,
            'exported_at': datetime.now().isoformat(),
        }

        with open(save_dir / "binary_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Production models saved to {save_dir}")

    def _log_feature_stability(self, total_folds):
        if not self.feature_stability or total_folds == 0:
            return
        print(f"\n{'='*70}")
        print(f"FEATURE STABILITY ({self.symbol})")
        print(f"{'='*70}")
        sorted_feats = sorted(self.feature_stability.items(), key=lambda x: x[1], reverse=True)
        stable = [f for f, c in sorted_feats if c >= max(1, int(total_folds * 0.7))]
        print(f"  Stable (>70% folds): {len(stable)} features")
        for f in stable[:20]:
            print(f"    {f}: {self.feature_stability[f]}/{total_folds}")

    def _build_summary(self, df, final_capital):
        """Build overall summary."""
        cfg = self.config
        n_trades = len(self.all_trades)
        wins = sum(1 for t in self.all_trades if t['correct'])
        losses = n_trades - wins

        total_pnl = final_capital - cfg.initial_capital
        total_return_pct = (total_pnl / cfg.initial_capital) * 100
        win_rate = wins / n_trades * 100 if n_trades > 0 else 0

        # Expected return per trade
        if n_trades > 0:
            expected_return = (win_rate / 100) * cfg.payout_rate - (1 - win_rate / 100)
        else:
            expected_return = 0

        # Equity curve
        if self.equity_curves:
            combined_equity = pd.concat(self.equity_curves)
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep='last')]
            combined_equity = combined_equity.sort_index()

            daily_equity = combined_equity.resample('D').last().dropna()
            daily_returns = daily_equity.pct_change().dropna()

            if len(daily_returns) > 0 and daily_returns.std() > 0:
                sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
            else:
                sharpe = 0

            downside = daily_returns[daily_returns < 0]
            if len(downside) > 0 and downside.std() > 0:
                sortino = daily_returns.mean() / downside.std() * np.sqrt(252)
            else:
                sortino = 0

            peak = combined_equity.expanding().max()
            dd = (combined_equity - peak) / peak
            max_dd = abs(dd.min()) * 100

            first_date = combined_equity.index[0]
            last_date = combined_equity.index[-1]
            years = (last_date - first_date).days / 365.25
        else:
            combined_equity = pd.Series(dtype=float)
            sharpe = sortino = max_dd = years = 0
            dd = pd.Series(dtype=float)

        profitable_folds = sum(1 for fr in self.fold_results if fr.get('total_pnl', 0) > 0)
        total_folds = len(self.fold_results)

        return {
            'symbol': self.symbol,
            'total_trades': n_trades,
            'wins': wins,
            'losses': losses,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'total_return_pct': total_return_pct,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_dd,
            'expected_return_per_trade': expected_return,
            'final_capital': final_capital,
            'n_folds': total_folds,
            'profitable_folds': profitable_folds,
            'years': years,
            'payout_rate': cfg.payout_rate,
            'breakeven_wr': BREAKEVEN_WR * 100,
            'equity_curve': combined_equity,
            'drawdown_curve': dd,
            'fold_results': self.fold_results,
            'all_trades': self.all_trades,
        }

    def print_summary(self, summary):
        """Print comprehensive results."""
        cfg = self.config

        print(f"\n{'='*70}")
        print(f"BINARY OPTIONS WALK-FORWARD RESULTS: {self.symbol}")
        print(f"{'='*70}")

        print(f"\n--- Performance ---")
        print(f"Initial Capital:  ${cfg.initial_capital:,.2f}")
        print(f"Final Capital:    ${summary['final_capital']:,.2f}")
        print(f"Total Return:     ${summary['total_pnl']:+,.2f} ({summary['total_return_pct']:+.2f}%)")
        print(f"Sharpe Ratio:     {summary['sharpe_ratio']:.2f}")
        print(f"Sortino Ratio:    {summary['sortino_ratio']:.2f}")
        print(f"Max Drawdown:     {summary['max_drawdown']:.2f}%")
        print(f"Duration:         {summary['years']:.1f} years, {summary['n_folds']} folds")
        print(f"Profitable Folds: {summary['profitable_folds']}/{summary['n_folds']}")

        print(f"\n--- Binary Options Specific ---")
        print(f"Payout Rate:      {summary['payout_rate']*100:.0f}%")
        print(f"Breakeven WR:     {summary['breakeven_wr']:.2f}%")
        print(f"Achieved WR:      {summary['win_rate']:.2f}%")
        print(f"Edge over BE:     {summary['win_rate'] - summary['breakeven_wr']:+.2f}%")
        print(f"Exp Return/Trade: {summary['expected_return_per_trade']*100:+.2f}%")

        print(f"\n--- Trades ---")
        print(f"Total Trades:     {summary['total_trades']}")
        print(f"Wins:             {summary['wins']}")
        print(f"Losses:           {summary['losses']}")
        print(f"Win Rate:         {summary['win_rate']:.2f}%")

        # Per-fold breakdown
        print(f"\n--- Per-Fold Breakdown ---")
        print(f"{'Fold':>4} | {'Period':>25} | {'Trades':>6} | {'WR%':>6} | "
              f"{'P&L':>10} | {'Capital':>12}")
        print("-" * 80)
        for fr in summary['fold_results']:
            period = ""
            if fr.get('test_start_date') and fr.get('test_end_date'):
                s = fr['test_start_date']
                e = fr['test_end_date']
                if hasattr(s, 'strftime'):
                    period = f"{s.strftime('%Y-%m')}->{e.strftime('%Y-%m')}"

            print(f"{fr.get('fold',0):>4} | {period:>25} | {fr['n_trades']:>6} | "
                  f"{fr['win_rate']:>6.1f} | ${fr['total_pnl']:>+9.2f} | "
                  f"${fr['final_capital']:>11,.2f}")

        # Viability verdict
        wr = summary['win_rate']
        profitable_folds_pct = summary['profitable_folds'] / max(summary['n_folds'], 1)

        print(f"\n{'='*70}")
        if wr >= cfg.min_win_rate and profitable_folds_pct >= cfg.min_profitable_folds_pct:
            print(f"VIABLE: WR={wr:.2f}% > BE={BREAKEVEN_WR*100:.2f}%, "
                  f"Sharpe={summary['sharpe_ratio']:.2f}")
            print("Ready for live validation.")
        else:
            reasons = []
            if wr < cfg.min_win_rate:
                reasons.append(f"WR={wr:.2f}% < {cfg.min_win_rate}%")
            if profitable_folds_pct < cfg.min_profitable_folds_pct:
                reasons.append(f"Folds={summary['profitable_folds']}/{summary['n_folds']}")
            print(f"NOT VIABLE: {', '.join(reasons)}")
            print("Binary options edge insufficient for this pair.")
        print(f"{'='*70}")

        return wr >= cfg.min_win_rate


# ============================================================
# Save Results
# ============================================================

def save_results(summary, symbol, results_dir):
    """Save backtest results to disk."""
    results_dir.mkdir(parents=True, exist_ok=True)

    if len(summary.get('equity_curve', [])) > 0:
        summary['equity_curve'].to_csv(results_dir / "equity_curve.csv")

    if len(summary.get('drawdown_curve', [])) > 0:
        summary['drawdown_curve'].to_csv(results_dir / "drawdown_curve.csv")

    trades_data = [{
        'entry_time': str(t['entry_time']),
        'expiry_time': str(t['expiry_time']),
        'direction': t['direction'],
        'entry_price': t['entry_price'],
        'expiry_price': t['expiry_price'],
        'confidence': t['confidence'],
        'correct': bool(t['correct']),
        'stake': t['stake'],
        'pnl': t['pnl'],
    } for t in summary.get('all_trades', [])]

    with open(results_dir / "trades.json", 'w') as f:
        json.dump(trades_data, f, indent=2)

    overall = {
        'symbol': symbol,
        'total_trades': summary['total_trades'],
        'win_rate': summary['win_rate'],
        'total_return_pct': summary['total_return_pct'],
        'sharpe_ratio': summary['sharpe_ratio'],
        'sortino_ratio': summary['sortino_ratio'],
        'max_drawdown': summary['max_drawdown'],
        'expected_return_per_trade': summary['expected_return_per_trade'],
        'final_capital': summary['final_capital'],
        'payout_rate': summary['payout_rate'],
        'breakeven_wr': summary['breakeven_wr'],
        'n_folds': summary['n_folds'],
        'profitable_folds': summary['profitable_folds'],
    }

    with open(results_dir / "summary.json", 'w') as f:
        json.dump(overall, f, indent=2)

    logger.info(f"Results saved to {results_dir}")


# ============================================================
# Main
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Binary Options Walk-Forward Backtest')
    parser.add_argument('--symbol', type=str, default=None, help='Symbol (e.g., EURUSD)')
    parser.add_argument('--all', action='store_true', help='Run all 5 forex pairs')
    parser.add_argument('--expiry', type=int, default=4, help='Expiry bars (default 4)')
    parser.add_argument('--payout', type=float, default=0.80, help='Payout rate (default 0.80)')
    parser.add_argument('--threshold', type=float, default=0.58, help='Confidence threshold')
    parser.add_argument('--stake', type=float, default=0.02, help='Stake fraction (default 0.02)')
    args = parser.parse_args()

    symbols = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']

    if args.symbol:
        symbols = [args.symbol.upper()]
    elif not args.all:
        symbols = ['EURUSD']

    config = BinaryWalkForwardConfig(
        expiry_bars=args.expiry,
        payout_rate=args.payout,
        confidence_threshold=args.threshold,
        stake_fraction=args.stake,
    )

    all_summaries = {}

    for symbol in symbols:
        print(f"\n{'#'*70}")
        print(f"# BINARY OPTIONS: {symbol}")
        print(f"{'#'*70}")

        # Load data
        df = load_binary_data_csv(symbol)
        if df is None:
            try:
                df = load_binary_data_mt5(symbol)
            except Exception as e:
                logger.error(f"Cannot load {symbol}: {e}")
                continue

        if len(df) < config.initial_train_bars + config.test_bars + config.purge_bars:
            logger.error(f"{symbol}: Only {len(df)} bars, need at least "
                        f"{config.initial_train_bars + config.test_bars + config.purge_bars}")
            continue

        orchestrator = BinaryWalkForwardOrchestrator(config=config, symbol=symbol)
        summary = orchestrator.run(df)
        orchestrator.print_summary(summary)

        results_dir = BASE_DIR / "results" / "binary_walkforward" / symbol
        save_results(summary, symbol, results_dir)

        all_summaries[symbol] = summary

    # Multi-pair summary
    if len(all_summaries) > 1:
        print(f"\n{'='*70}")
        print(f"MULTI-PAIR BINARY OPTIONS SUMMARY")
        print(f"{'='*70}")
        print(f"{'Symbol':>8} | {'Trades':>6} | {'WR%':>6} | {'Edge':>6} | "
              f"{'Return':>10} | {'Sharpe':>6} | {'DD%':>6} | {'Viable':>6}")
        print("-" * 75)

        for sym, s in all_summaries.items():
            edge = s['win_rate'] - BREAKEVEN_WR * 100
            viable = 'YES' if s['win_rate'] >= config.min_win_rate else 'NO'
            print(f"{sym:>8} | {s['total_trades']:>6} | {s['win_rate']:>6.2f} | "
                  f"{edge:>+5.2f}% | ${s['total_pnl']:>+9.2f} | "
                  f"{s['sharpe_ratio']:>6.2f} | {s['max_drawdown']:>5.1f}% | {viable:>6}")


if __name__ == '__main__':
    main()
