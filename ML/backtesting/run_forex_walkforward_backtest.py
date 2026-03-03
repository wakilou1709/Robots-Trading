"""
Forex Walk-Forward Backtest
============================
Expanding-window walk-forward backtest for 5 forex pairs:
EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD.

Replicates the gold walk-forward architecture:
- 4-model ensemble (XGB, LGB, RF, GB) with gold-validated hyperparameters
- Stacking meta-learner (LogisticRegression)
- Meta-model quality filter (XGBoost)
- Regime classifier (XGBoost, 3-class)
- Gold-validated backtest parameters (SL/TP/trailing)

Usage:
    cd ML
    python -m backtesting.run_forex_walkforward_backtest
    python -m backtesting.run_forex_walkforward_backtest --symbol EURUSD
    python -m backtesting.run_forex_walkforward_backtest --all

Pattern: run_gold_walkforward_backtest.py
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

# ML imports
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / '.env')
except ImportError:
    pass

# Setup paths
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from backtesting.backtest_engine import BacktestEngine, BacktestConfig, BacktestResult, print_results
from smart_ai.markets.forex.forex_feature_engine import ForexFeatureEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# Stable Features (forced across all folds)
# ============================================================

# These are features expected to be stable for forex based on
# gold/indices walk-forward analysis. Updated after first run.
STABLE_FOREX_FEATURES = [
    # Ichimoku (most stable category in gold: 5/8 in 11/11 folds)
    'ichi_tk_dist',
    'ichi_kumo_thickness',
    'ichi_chikou_position',
    'ichi_price_vs_kumo',
    'ichi_signal_strength',
    # Round numbers (stable in gold: 4/6 in 11/11 folds)
    'dist_to_nearest_round',
    'dist_to_nearest_above',
    'dist_to_nearest_below',
    'between_rounds_position',
    # Volatility (stable: atr_21 11/11, atr_14 10/11)
    'atr_21',
    'atr_14',
    'atr_21_percentile',
    'bb_position',
    # Moving averages (stable: ma_spread 10/11, ema_200 10/11)
    'ma_spread_50_200',
    'ema_200_dist',
    'golden_cross',
    # Macro (stable: dxy_value 10/11, yield_10y 11/11)
    'dxy_value',
    'yield_10y',
    'yield_curve_spread',
    'dxy_pair_alignment',
    'vix_level',
    'risk_on_composite',
    # Multi-TF (stable: mtf_alignment 11/11)
    'mtf_alignment_strength',
    'h4_trend',
    'd1_trend',
    # Session (stable: session_quality 10/11)
    'fx_session_quality',
    'fx_london_session',
    # Momentum
    'rsi_14',
    'macd_hist',
    # ADX
    'adx_14',
    # COT
    'cot_percentile',
]

# Total forced features: 31
# Remaining MI-selected: 19 (for n_features=50)


# ============================================================
# Configuration
# ============================================================

@dataclass
class ForexWalkForwardConfig:
    """Config for forex expanding-window walk-forward backtest."""
    initial_train_bars: int = 15000    # ~1.7 years
    test_bars: int = 3000              # ~4 months per fold
    step_bars: int = 3000              # Non-overlapping test folds
    purge_bars: int = 168              # 1 week gap (>> 12-bar label horizon)
    feature_lookback: int = 300        # Warmup for indicators
    n_features: int = 50               # 31 forced + 19 MI-selected
    confidence_threshold: float = 0.56 # Slightly lower than gold (thinner edge)
    meta_threshold: float = 0.60       # High-confidence bypass threshold
    initial_capital: float = 10000.0
    dynamic_slippage: bool = True

    # Label params (identical to gold)
    label_horizon: int = 12
    label_tp_atr: float = 2.0
    label_sl_atr: float = 1.5

    # Backtest config params (gold-validated, fragile)
    risk_per_trade: float = 0.015      # 1.5% (lower than gold's 2%, thinner edge)
    max_daily_loss: float = 0.04
    default_sl_atr: float = 1.25
    default_tp_atr: float = 2.0
    max_holding_bars: int = 24
    trailing_stop_enabled: bool = True
    trailing_activation_atr: float = 2.0
    trailing_distance_atr: float = 1.25
    confidence_sizing_enabled: bool = True
    kelly_fraction: float = 0.5
    session_end_exit_enabled: bool = True
    session_end_hour: int = 21
    session_end_min_bars: int = 6
    session_filter_enabled: bool = True
    allowed_hours: List[int] = field(default_factory=lambda: list(range(7, 21)))
    max_signals_per_day: int = 6

    # Minimum viability thresholds
    min_win_rate: float = 51.5
    min_profit_factor: float = 1.05
    min_profitable_folds_pct: float = 0.6  # 3 out of 5 folds


# ============================================================
# Data Loading
# ============================================================

def load_forex_data_mt5(symbol: str, n_bars: int = 50000) -> pd.DataFrame:
    """Load forex H1 data from MT5."""
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    # Try symbol variants
    variants = [symbol, f"{symbol}.a", f"{symbol}.", symbol.lower()]
    rates = None
    used_symbol = None

    for sym in variants:
        for bars in [n_bars, 50000, 20000, 10000]:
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


def load_forex_data_csv(symbol: str) -> Optional[pd.DataFrame]:
    """Try to load forex data from CSV file."""
    csv_paths = [
        BASE_DIR / "data" / f"{symbol}_h1.csv",
        BASE_DIR / "data" / "historical" / f"{symbol}_h1.csv",
    ]

    for path in csv_paths:
        if path.exists():
            df = pd.read_csv(path, parse_dates=['time'], index_col='time')
            if 'tick_volume' in df.columns:
                df.rename(columns={'tick_volume': 'volume'}, inplace=True)
            logger.info(f"Loaded {len(df)} bars from {path}")
            return df

    return None


# ============================================================
# Label Creation
# ============================================================

def create_labels(df: pd.DataFrame, horizon: int = 12,
                  tp_atr: float = 2.0, sl_atr: float = 1.5) -> pd.Series:
    """Create triple barrier labels (identical to gold)."""
    high = df['high']
    low = df['low']
    close = df['close']

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    labels = pd.Series(index=df.index, dtype=float)

    for i in range(len(df) - horizon):
        entry_price = close.iloc[i]
        take_profit = entry_price + tp_atr * atr.iloc[i]
        stop_loss = entry_price - sl_atr * atr.iloc[i]

        if pd.isna(atr.iloc[i]) or atr.iloc[i] <= 0:
            continue

        future_highs = high.iloc[i+1:i+horizon+1]
        future_lows = low.iloc[i+1:i+horizon+1]
        future_close = close.iloc[min(i+horizon, len(df)-1)]

        tp_hit = (future_highs >= take_profit).any()
        sl_hit = (future_lows <= stop_loss).any()

        if tp_hit and not sl_hit:
            labels.iloc[i] = 1
        elif sl_hit and not tp_hit:
            labels.iloc[i] = 0
        elif tp_hit and sl_hit:
            tp_idx = future_highs[future_highs >= take_profit].index[0]
            sl_idx = future_lows[future_lows <= stop_loss].index[0]
            labels.iloc[i] = 1 if tp_idx < sl_idx else 0
        else:
            labels.iloc[i] = 1 if future_close > entry_price else 0

    return labels.dropna().astype(int)


# ============================================================
# Signal Generation
# ============================================================

def generate_signals_for_fold(
    test_df: pd.DataFrame,
    models: dict,
    scaler: RobustScaler,
    selected_features: list,
    ensemble_weights: np.ndarray,
    feature_engine: ForexFeatureEngine,
    symbol: str = 'EURUSD',
    confidence_threshold: float = 0.56,
    meta_model=None,
    meta_threshold: float = 0.60,
    stacking_meta=None,
    regime_model=None,
    regime_scaler=None,
) -> pd.DataFrame:
    """Generate trading signals for a test fold (identical pipeline to gold)."""
    # Generate features
    features, _ = feature_engine.generate_all_features(test_df, symbol=symbol, mode='training')

    # Select and clean features
    missing = [f for f in selected_features if f not in features.columns]
    if missing:
        for f in missing:
            features[f] = 0.0

    X = features[selected_features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    # Scale
    X_scaled = scaler.transform(X.values)

    # Predict with each model
    probas = {}
    model_names_base = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    for name, model in models.items():
        probas[name] = model.predict_proba(X_scaled)

    # Ensemble: stacking if available, else weighted average
    if stacking_meta is not None:
        stack_X = np.column_stack([
            probas[n][:, 1] for n in model_names_base if n in probas
        ])
        ensemble_proba_col1 = stacking_meta.predict_proba(stack_X)[:, 1]
        ensemble_proba = np.column_stack([1 - ensemble_proba_col1, ensemble_proba_col1])
    else:
        ensemble_proba = np.zeros((len(X), 2))
        for i, name in enumerate(model_names_base):
            if name in probas:
                ensemble_proba += ensemble_weights[i] * probas[name]

    bullish_prob = ensemble_proba[:, 1]
    confidence = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])

    # Per-model probas for meta-features
    model_proba_cols = np.column_stack([probas[n][:, 1] for n in model_names_base])
    model_dirs = (model_proba_cols > 0.5).astype(int)
    agreement = np.maximum(model_dirs.sum(axis=1), (1 - model_dirs).sum(axis=1))

    # Map to signals
    direction = np.ones(len(X), dtype=int)  # HOLD=1
    quality = np.zeros(len(X), dtype=int)

    # Predict regime
    if regime_model is not None and regime_scaler is not None:
        X_regime_scaled = regime_scaler.transform(X.values)
        regime = regime_model.predict(X_regime_scaled).astype(int)
    else:
        regime = np.ones(len(X), dtype=int)  # Default: RANGING

    # Confidence filter
    buy_mask = (bullish_prob > 0.5) & (confidence >= confidence_threshold)
    sell_mask = (bullish_prob <= 0.5) & (confidence >= confidence_threshold)
    direction[buy_mask] = 2   # BUY
    direction[sell_mask] = 0  # SELL

    # Trend filter: suppress counter-trend signals using golden_cross
    if 'golden_cross' in features.columns:
        golden_cross = features['golden_cross'].reindex(X.index).fillna(0).values
        sell_in_bull = (direction == 0) & (golden_cross == 1)
        buy_in_bear = (direction == 2) & (golden_cross == 0)
        direction[sell_in_bull] = 1
        direction[buy_in_bear] = 1

    # Meta-filter
    if meta_model is not None:
        meta_X = np.column_stack([X_scaled, confidence, model_proba_cols, agreement])
        meta_proba = meta_model.predict_proba(meta_X)[:, 1]
        high_conf = confidence >= 0.60
        meta_reject = (meta_proba < meta_threshold) & (direction != 1) & (~high_conf)
        direction[meta_reject] = 1

    # Quality score (50-100 scale)
    quality_float = np.where(
        confidence >= confidence_threshold,
        50 + 50 * (confidence - confidence_threshold) / (1.0 - confidence_threshold),
        0
    )
    quality = quality_float.astype(int)

    signals = pd.DataFrame({
        'direction': direction,
        'quality': quality,
        'regime': regime
    }, index=X.index)

    return signals


# ============================================================
# Expanding-Window Orchestrator
# ============================================================

class ForexWalkForwardOrchestrator:
    """Runs expanding-window walk-forward backtest for a single forex pair."""

    def __init__(self, config: ForexWalkForwardConfig = None, symbol: str = 'EURUSD'):
        self.config = config or ForexWalkForwardConfig()
        self.symbol = symbol
        self.fold_results: List[Dict[str, Any]] = []
        self.all_trades = []
        self.equity_curves = []
        self.feature_stability: Dict[str, int] = {}
        self._last_fold_artifacts: Optional[Dict[str, Any]] = None

        # Load FRED API key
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
        print(f"FOREX WALK-FORWARD BACKTEST: {self.symbol} (Expanding Window)")
        print(f"{'='*70}")
        print(f"Total bars: {n_total}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Price range: {df['close'].min():.5f} - {df['close'].max():.5f}")
        print(f"Initial train: {cfg.initial_train_bars} bars, "
              f"Test: {cfg.test_bars} bars, Step: {cfg.step_bars} bars")
        print(f"Dynamic slippage: {'ON' if cfg.dynamic_slippage else 'OFF'}")
        print(f"Confidence threshold: {cfg.confidence_threshold:.0%}")
        print(f"Risk per trade: {cfg.risk_per_trade:.1%}")

        # Calculate number of folds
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
            print(f"  Capital entering fold: ${current_capital:,.2f}")

            try:
                fold_result = self._run_fold(
                    df, fold_num, train_end, test_start, test_end, current_capital
                )

                self.fold_results.append(fold_result)
                self.all_trades.extend(fold_result['trades'])
                if fold_result['equity_curve'] is not None:
                    self.equity_curves.append(fold_result['equity_curve'])

                current_capital = fold_result['ending_capital']

                print(f"  Fold {fold_num} result: {fold_result['n_trades']} trades, "
                      f"P&L=${fold_result['pnl']:+.2f}, "
                      f"WR={fold_result['win_rate']:.1f}%, "
                      f"Capital=${current_capital:,.2f}")

            except Exception as e:
                logger.error(f"Fold {fold_num} failed: {e}")
                import traceback
                traceback.print_exc()
                self.fold_results.append({
                    'fold': fold_num,
                    'n_trades': 0,
                    'pnl': 0,
                    'win_rate': 0,
                    'ending_capital': current_capital,
                    'trades': [],
                    'equity_curve': None,
                    'test_start_date': df.index[test_start],
                    'test_end_date': df.index[min(test_end-1, n_total-1)],
                    'error': str(e),
                })

            train_end += cfg.step_bars

        # Log feature stability
        self._log_feature_stability(fold_num)

        # Export last fold's models for production use
        self._save_production_models()

        # Build combined results
        return self._build_summary(df, current_capital)

    def _run_fold(self, df: pd.DataFrame, fold_num: int,
                  train_end: int, test_start: int, test_end: int,
                  current_capital: float) -> Dict[str, Any]:
        """Train models on expanding window and backtest on test window."""
        cfg = self.config

        # Set global seeds for reproducibility
        np.random.seed(42 + fold_num)

        # === 1. Prepare training data ===
        train_df = df.iloc[:train_end].copy()

        # Generate features on training data
        print(f"  [1/7] Generating features on {len(train_df)} train bars...")
        train_features, all_feature_names = self.feature_engine.generate_all_features(
            train_df, symbol=self.symbol, mode='training'
        )

        # Create labels
        print(f"  [2/7] Creating labels (horizon={cfg.label_horizon}, "
              f"TP={cfg.label_tp_atr} ATR, SL={cfg.label_sl_atr} ATR)...")
        train_labels = create_labels(
            train_df, horizon=cfg.label_horizon,
            tp_atr=cfg.label_tp_atr, sl_atr=cfg.label_sl_atr
        )

        # Align
        common_idx = train_features.index.intersection(train_labels.index)
        train_features = train_features.loc[common_idx]
        train_labels = train_labels.loc[common_idx]

        # Clean
        valid_mask = ~train_features.isna().any(axis=1) & ~train_labels.isna()
        train_features = train_features[valid_mask]
        train_labels = train_labels[valid_mask]
        train_features = train_features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        if len(train_features) < 1000:
            raise ValueError(f"Insufficient training data: {len(train_features)} samples")

        # === 3. Feature selection: stable forced + MI-selected ===
        available = set(train_features.columns)
        forced_features = [f for f in STABLE_FOREX_FEATURES if f in available]
        print(f"  [3/7] {len(forced_features)}/{len(STABLE_FOREX_FEATURES)} forced features available")

        # MI-based selection for remaining slots
        remaining_slots = cfg.n_features - len(forced_features)
        if remaining_slots > 0:
            candidates = [f for f in all_feature_names
                          if f in available and f not in forced_features]
            if candidates:
                mi_selected = self._select_features_mi(
                    train_features, train_labels, candidates, remaining_slots
                )
                selected_features = forced_features + mi_selected
            else:
                selected_features = forced_features
        else:
            selected_features = forced_features[:cfg.n_features]

        print(f"    Total selected: {len(selected_features)} features")

        # Track feature stability across folds
        for feat in selected_features:
            self.feature_stability[feat] = self.feature_stability.get(feat, 0) + 1

        X_train_selected = train_features[selected_features]
        y_train = train_labels

        # === 4. Scale ===
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected.values)
        y_train_arr = y_train.values

        # Split train into train/val for early stopping (80/20)
        val_split = int(len(X_train_scaled) * 0.8)
        X_tr = X_train_scaled[:val_split]
        y_tr = y_train_arr[:val_split]
        X_va = X_train_scaled[val_split:]
        y_va = y_train_arr[val_split:]

        # === 5. Train 4 models (gold-validated hyperparameters) ===
        print(f"  [4/7] Training 4 models ({len(X_tr)} train, {len(X_va)} val)...")
        models = {}

        # XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
            gamma=0.2, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, eval_metric='logloss'
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        models['xgboost'] = xgb_model

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            num_leaves=31, subsample=0.7, colsample_bytree=0.7,
            min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(
            X_tr, y_tr, eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        models['lightgbm'] = lgb_model

        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_split=15,
            min_samples_leaf=10, max_features='sqrt',
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_tr, y_tr)
        models['random_forest'] = rf_model

        # Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_samples_split=15, min_samples_leaf=10,
            random_state=42
        )
        gb_model.fit(X_tr, y_tr)
        models['gradient_boosting'] = gb_model

        # Ensemble weights (by validation accuracy)
        val_accs = {}
        for name, model in models.items():
            pred = model.predict(X_va)
            val_accs[name] = accuracy_score(y_va, pred)
            print(f"    {name}: val_acc={val_accs[name]:.4f}")

        model_names_all = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
        weights = np.array([val_accs[n] for n in model_names_all])
        weights = weights / weights.sum()

        # === 5b. Train stacking meta-learner on val portion ===
        val_probas = np.column_stack([
            models[n].predict_proba(X_va)[:, 1]
            for n in model_names_all
        ])
        stacking_meta = LogisticRegression(C=1.0, penalty='l2', max_iter=1000)
        stacking_meta.fit(val_probas, y_va)
        stack_acc = stacking_meta.score(val_probas, y_va)
        print(f"    stacking: val_acc={stack_acc:.4f}")

        # === 5c. Train meta-model (predict if primary is correct) ===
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
        regime_model = None
        regime_scaler = None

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
                meta_labels[meta_split:],
                meta_model.predict(meta_X[meta_split:])
            )
            print(f"    meta-model: val_acc={meta_acc:.4f}")

        # === 5e. Train regime classifier ===
        print(f"  [5/7] Training regime classifier...")
        high = train_df['high']
        low = train_df['low']
        close = train_df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_14 = tr.rolling(14).mean()

        plus_di = 100 * (plus_dm.rolling(14).mean() / (atr_14 + 1e-10))
        minus_di = 100 * (minus_dm.rolling(14).mean() / (atr_14 + 1e-10))
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean()

        atr_pct = atr_14.rolling(100, min_periods=20).rank(pct=True)

        regime_labels = pd.Series(1, index=train_df.index, dtype=int)
        regime_labels[adx > 25] = 0  # TRENDING
        regime_labels[atr_pct > 0.8] = 2  # VOLATILE

        regime_common = regime_labels.index.intersection(X_train_selected.index)
        X_regime = X_train_selected.loc[regime_common]
        y_regime = regime_labels.loc[regime_common]
        valid_regime = ~X_regime.isna().any(axis=1) & ~y_regime.isna()
        X_regime = X_regime[valid_regime]
        y_regime = y_regime[valid_regime]

        if len(X_regime) > 500:
            regime_scaler_fold = RobustScaler()
            X_regime_scaled = regime_scaler_fold.fit_transform(X_regime.values)

            regime_split = int(len(X_regime) * 0.8)
            regime_model = xgb.XGBClassifier(
                objective='multi:softmax', num_class=3,
                n_estimators=300, max_depth=4, learning_rate=0.03,
                subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.5, reg_lambda=2.0,
                random_state=42, n_jobs=-1, eval_metric='mlogloss'
            )
            regime_model.fit(
                X_regime_scaled[:regime_split], y_regime.values[:regime_split],
                eval_set=[(X_regime_scaled[regime_split:], y_regime.values[regime_split:])],
                verbose=False
            )
            regime_scaler = regime_scaler_fold

        # === 6. Generate signals on test data ===
        print(f"  [6/7] Generating signals on test window...")

        buffer_start = max(0, test_start - cfg.feature_lookback)
        test_df_with_buffer = df.iloc[buffer_start:test_end].copy()

        signals = generate_signals_for_fold(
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
            regime_model=regime_model,
            regime_scaler=regime_scaler,
        )

        # Trim signals to test period only
        test_index = df.index[test_start:test_end]
        signals = signals.reindex(test_index)
        test_df_backtest = df.loc[test_index].copy()

        # Fill NaN signals with HOLD
        signals = signals.fillna({'direction': 1, 'quality': 0, 'regime': 1}).astype(int)

        n_active = (signals['direction'] != 1).sum()
        print(f"    Active signals: {n_active} / {len(signals)}")

        # === 7. Run backtest ===
        print(f"  [7/7] Running backtest (capital=${current_capital:,.2f})...")

        bt_config = BacktestConfig(
            initial_capital=current_capital,
            leverage=100.0,
            risk_per_trade=cfg.risk_per_trade,
            max_daily_loss=cfg.max_daily_loss,
            default_sl_atr=cfg.default_sl_atr,
            default_tp_atr=cfg.default_tp_atr,
            max_holding_bars=cfg.max_holding_bars,
            min_quality_score=55,
            max_positions=1,
            trailing_stop_enabled=cfg.trailing_stop_enabled,
            trailing_activation_atr=cfg.trailing_activation_atr,
            trailing_distance_atr=cfg.trailing_distance_atr,
            confidence_sizing_enabled=cfg.confidence_sizing_enabled,
            kelly_fraction=cfg.kelly_fraction,
            partial_tp_enabled=False,
            session_end_exit_enabled=cfg.session_end_exit_enabled,
            session_end_hour=cfg.session_end_hour,
            session_end_min_bars=cfg.session_end_min_bars,
            regime_change_exit_enabled=False,
            allowed_regimes=[0, 1, 2],  # All regimes enabled
            session_filter_enabled=cfg.session_filter_enabled,
            allowed_hours=cfg.allowed_hours,
            dynamic_slippage_enabled=cfg.dynamic_slippage,
        )

        engine = BacktestEngine(bt_config)
        result = engine.run(test_df_backtest, signals, symbol=self.symbol)

        # Build fold summary
        winning = sum(1 for t in result.trades if t.pnl > 0)
        n_trades = result.total_trades
        win_rate = winning / n_trades * 100 if n_trades > 0 else 0

        # Store artifacts for production model export
        self._last_fold_artifacts = {
            'models': models,
            'scaler': scaler,
            'stacking_meta': stacking_meta,
            'meta_model': meta_model,
            'regime_model': regime_model,
            'regime_scaler': regime_scaler,
            'selected_features': selected_features,
            'ensemble_weights': weights,
            'val_accuracies': val_accs,
            'fold_num': fold_num,
            'train_bars': train_end,
        }

        fold_result = {
            'fold': fold_num,
            'train_bars': train_end,
            'test_start_date': test_index[0] if len(test_index) > 0 else None,
            'test_end_date': test_index[-1] if len(test_index) > 0 else None,
            'n_trades': n_trades,
            'winning_trades': winning,
            'losing_trades': n_trades - winning,
            'win_rate': win_rate,
            'pnl': result.total_return,
            'pnl_pct': result.total_return_pct,
            'sharpe': result.sharpe_ratio,
            'profit_factor': result.profit_factor,
            'max_drawdown': result.max_drawdown,
            'ending_capital': engine.equity,
            'trades': result.trades,
            'equity_curve': result.equity_curve,
            'val_accuracies': val_accs,
        }

        return fold_result

    def _select_features_mi(self, features_df: pd.DataFrame, labels: pd.Series,
                            candidates: List[str], n_select: int) -> List[str]:
        """Select top features by mutual information."""
        try:
            from sklearn.feature_selection import mutual_info_classif
            X_cand = features_df[candidates].fillna(0)
            mi_scores = mutual_info_classif(X_cand, labels, random_state=42, n_neighbors=5)
            mi_df = pd.Series(mi_scores, index=candidates).sort_values(ascending=False)
            return mi_df.head(n_select).index.tolist()
        except Exception as e:
            logger.warning(f"MI selection failed: {e}, using top by variance")
            variances = features_df[candidates].var().sort_values(ascending=False)
            return variances.head(n_select).index.tolist()

    def _save_production_models(self):
        """Save last fold's trained models for production use."""
        if self._last_fold_artifacts is None:
            logger.warning("No fold artifacts to save")
            return

        save_dir = BASE_DIR / "saved_models" / "forex_walkforward" / self.symbol
        save_dir.mkdir(parents=True, exist_ok=True)

        art = self._last_fold_artifacts

        # Save 4 base models
        for name, model in art['models'].items():
            joblib.dump(model, save_dir / f"forex_{name}.joblib")

        # Save scaler
        joblib.dump(art['scaler'], save_dir / "forex_scaler.joblib")

        # Save stacking meta-learner
        if art['stacking_meta'] is not None:
            joblib.dump(art['stacking_meta'], save_dir / "forex_stacking_meta.joblib")

        # Save meta-model (quality filter)
        if art['meta_model'] is not None:
            joblib.dump(art['meta_model'], save_dir / "forex_meta_model.joblib")

        # Save regime model and scaler
        if art['regime_model'] is not None:
            joblib.dump(art['regime_model'], save_dir / "forex_regime_model.joblib")
        if art['regime_scaler'] is not None:
            joblib.dump(art['regime_scaler'], save_dir / "forex_regime_scaler.joblib")

        # Save metadata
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
            'has_regime_model': art['regime_model'] is not None,
            'backtest_config': {
                'default_sl_atr': self.config.default_sl_atr,
                'default_tp_atr': self.config.default_tp_atr,
                'trailing_activation_atr': self.config.trailing_activation_atr,
                'trailing_distance_atr': self.config.trailing_distance_atr,
                'session_end_hour': self.config.session_end_hour,
                'allowed_hours': self.config.allowed_hours,
            },
            'exported_at': datetime.now().isoformat(),
        }

        with open(save_dir / "forex_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        n_files = sum(1 for _ in save_dir.glob("*"))
        logger.info(f"Production models saved to {save_dir} ({n_files} files)")

    def _log_feature_stability(self, total_folds: int):
        """Log feature stability across folds."""
        if not self.feature_stability or total_folds == 0:
            return

        print(f"\n{'='*70}")
        print(f"FEATURE STABILITY ANALYSIS ({self.symbol})")
        print(f"{'='*70}")

        sorted_feats = sorted(self.feature_stability.items(), key=lambda x: x[1], reverse=True)
        stable_threshold = max(1, int(total_folds * 0.7))

        stable_core = [f for f, c in sorted_feats if c >= stable_threshold]
        print(f"\n  Stable core (>70% of folds): {len(stable_core)} features")
        for f in stable_core[:20]:
            print(f"    {f}: {self.feature_stability[f]}/{total_folds} folds")

    def _build_summary(self, df: pd.DataFrame, final_capital: float) -> Dict[str, Any]:
        """Build overall summary from all fold results."""
        cfg = self.config

        total_trades = len(self.all_trades)
        winning = sum(1 for t in self.all_trades if t.pnl > 0)
        losing = total_trades - winning

        total_pnl = final_capital - cfg.initial_capital
        total_return_pct = (total_pnl / cfg.initial_capital) * 100

        wins_pnl = [t.pnl for t in self.all_trades if t.pnl > 0]
        loss_pnl = [abs(t.pnl) for t in self.all_trades if t.pnl <= 0]
        avg_win = np.mean(wins_pnl) if wins_pnl else 0
        avg_loss = np.mean(loss_pnl) if loss_pnl else 0
        profit_factor = sum(wins_pnl) / sum(loss_pnl) if loss_pnl and sum(loss_pnl) > 0 else float('inf')

        # Build continuous equity curve
        if self.equity_curves:
            combined_equity = pd.concat(self.equity_curves)
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep='last')]
            combined_equity = combined_equity.sort_index()

            # Resample to daily for Sharpe/Sortino
            daily_equity = combined_equity.resample('D').last().dropna()
            daily_returns = daily_equity.pct_change().dropna()
            if len(daily_returns) > 0 and daily_returns.std() > 0:
                sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252)
            else:
                sharpe = 0

            # Sortino
            downside = daily_returns[daily_returns < 0]
            if len(downside) > 0 and downside.std() > 0:
                sortino = daily_returns.mean() / downside.std() * np.sqrt(252)
            else:
                sortino = 0

            # Max drawdown
            peak = combined_equity.expanding().max()
            dd = (combined_equity - peak) / peak
            max_dd = abs(dd.min()) * 100

            # Calmar
            first_date = combined_equity.index[0]
            last_date = combined_equity.index[-1]
            years = (last_date - first_date).days / 365.25
            ann_return = ((final_capital / cfg.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
            calmar = ann_return / max_dd if max_dd > 0 else 0
        else:
            combined_equity = pd.Series(dtype=float)
            sharpe = 0
            sortino = 0
            max_dd = 0
            ann_return = 0
            calmar = 0
            dd = pd.Series(dtype=float)
            years = 0

        # Total costs
        total_commission = sum(t.commission for t in self.all_trades)
        total_slippage = sum(t.slippage for t in self.all_trades)

        # Profitable folds count
        profitable_folds = sum(1 for fr in self.fold_results if fr.get('pnl', 0) > 0)
        total_folds = len(self.fold_results)

        return {
            'symbol': self.symbol,
            'total_trades': total_trades,
            'winning_trades': winning,
            'losing_trades': losing,
            'win_rate': winning / total_trades * 100 if total_trades > 0 else 0,
            'total_pnl': total_pnl,
            'total_return_pct': total_return_pct,
            'annualized_return': ann_return,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_dd,
            'profit_factor': profit_factor,
            'calmar_ratio': calmar,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'expectancy': (winning/total_trades * avg_win - losing/total_trades * avg_loss) if total_trades > 0 else 0,
            'total_commission': total_commission,
            'total_slippage': total_slippage,
            'n_folds': total_folds,
            'profitable_folds': profitable_folds,
            'years': years,
            'final_capital': final_capital,
            'equity_curve': combined_equity,
            'drawdown_curve': dd,
            'fold_results': self.fold_results,
            'all_trades': self.all_trades,
        }

    def print_summary(self, summary: Dict[str, Any]):
        """Print comprehensive walk-forward backtest summary."""
        print(f"\n{'='*70}")
        print(f"WALK-FORWARD BACKTEST RESULTS: {self.symbol}")
        print(f"{'='*70}")

        print(f"\n--- Performance ---")
        print(f"Initial Capital: ${self.config.initial_capital:,.2f}")
        print(f"Final Capital:   ${summary['final_capital']:,.2f}")
        print(f"Total Return:    ${summary['total_pnl']:+,.2f} ({summary['total_return_pct']:+.2f}%)")
        print(f"Annualized Return: {summary['annualized_return']:.2f}%")
        print(f"Sharpe Ratio:    {summary['sharpe_ratio']:.2f}")
        print(f"Sortino Ratio:   {summary['sortino_ratio']:.2f}")
        print(f"Calmar Ratio:    {summary['calmar_ratio']:.2f}")
        print(f"Duration:        {summary['years']:.1f} years, {summary['n_folds']} folds")
        print(f"Profitable Folds: {summary['profitable_folds']}/{summary['n_folds']}")

        print(f"\n--- Risk ---")
        print(f"Max Drawdown:    {summary['max_drawdown']:.2f}%")

        print(f"\n--- Trades ---")
        print(f"Total Trades:    {summary['total_trades']}")
        print(f"Winning:         {summary['winning_trades']} | Losing: {summary['losing_trades']}")
        print(f"Win Rate:        {summary['win_rate']:.1f}%")
        print(f"Avg Win:         ${summary['avg_win']:.2f}")
        print(f"Avg Loss:        ${summary['avg_loss']:.2f}")
        print(f"Profit Factor:   {summary['profit_factor']:.2f}")
        print(f"Expectancy:      ${summary['expectancy']:.2f}")

        print(f"\n--- Costs ---")
        print(f"Total Commission: ${summary['total_commission']:.2f}")
        print(f"Total Slippage:   ${summary['total_slippage']:.2f}")

        # Per-fold breakdown
        print(f"\n--- Per-Fold Breakdown ---")
        print(f"{'Fold':>4} | {'Period':>25} | {'Trades':>6} | {'WR%':>5} | {'PF':>5} | "
              f"{'P&L':>10} | {'DD%':>6} | {'End Capital':>12}")
        print("-" * 95)
        for fr in summary['fold_results']:
            period = ""
            if fr.get('test_start_date') and fr.get('test_end_date'):
                s = fr['test_start_date']
                e = fr['test_end_date']
                if hasattr(s, 'strftime'):
                    period = f"{s.strftime('%Y-%m')}->{e.strftime('%Y-%m')}"

            pnl_str = f"${fr['pnl']:+.2f}" if fr.get('pnl') else "$0.00"
            print(f"{fr['fold']:>4} | {period:>25} | {fr['n_trades']:>6} | "
                  f"{fr.get('win_rate', 0):>5.1f} | {fr.get('profit_factor', 0):>5.2f} | "
                  f"{pnl_str:>10} | {fr.get('max_drawdown', 0):>5.1f}% | "
                  f"${fr['ending_capital']:>11,.2f}")

        # Exit reason breakdown
        if summary['all_trades']:
            reasons = Counter(t.exit_reason for t in summary['all_trades'])
            print(f"\n--- Exit Reasons ---")
            for reason, count in reasons.most_common():
                pct = count / summary['total_trades'] * 100
                print(f"  {reason}: {count} ({pct:.1f}%)")

        # Viability verdict
        cfg = self.config
        wr = summary['win_rate']
        pf = summary['profit_factor']
        profitable_folds_pct = summary['profitable_folds'] / max(summary['n_folds'], 1)

        print(f"\n{'='*70}")
        viable = (
            wr >= cfg.min_win_rate and
            pf >= cfg.min_profit_factor and
            profitable_folds_pct >= cfg.min_profitable_folds_pct
        )

        if viable and summary['sharpe_ratio'] >= 0.8:
            print(f"VIABLE SYSTEM: WR={wr:.1f}%, PF={pf:.2f}, "
                  f"Sharpe={summary['sharpe_ratio']:.2f}")
            print("Ready for live validation.")
        elif viable:
            print(f"MARGINAL SYSTEM: WR={wr:.1f}%, PF={pf:.2f}, "
                  f"Sharpe={summary['sharpe_ratio']:.2f}")
            print("Barely viable — consider parameter tuning.")
        else:
            print(f"NOT VIABLE: WR={wr:.1f}% (need>{cfg.min_win_rate}%), "
                  f"PF={pf:.2f} (need>{cfg.min_profit_factor}), "
                  f"Folds={summary['profitable_folds']}/{summary['n_folds']}")
            print(f"Drop {self.symbol} from portfolio.")
        print(f"{'='*70}")

        return viable


# ============================================================
# Save Results
# ============================================================

def save_results(summary: Dict[str, Any], results_dir: Path):
    """Save backtest results to disk."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save equity curve
    if len(summary.get('equity_curve', [])) > 0:
        summary['equity_curve'].to_csv(results_dir / "equity_curve.csv")

    # Save drawdown curve
    if len(summary.get('drawdown_curve', [])) > 0:
        summary['drawdown_curve'].to_csv(results_dir / "drawdown_curve.csv")

    # Save trades
    trades_data = [{
        'entry_time': str(t.entry_time),
        'exit_time': str(t.exit_time),
        'type': t.trade_type.value,
        'entry_price': t.entry_price,
        'exit_price': t.exit_price,
        'size': t.size,
        'pnl': t.pnl,
        'pnl_pips': t.pnl_pips,
        'commission': t.commission,
        'slippage': t.slippage,
        'duration_bars': t.duration_bars,
        'exit_reason': t.exit_reason
    } for t in summary.get('all_trades', [])]

    with open(results_dir / "trades.json", 'w') as f:
        json.dump(trades_data, f, indent=2)

    # Save per-fold summary
    fold_summary = []
    for fr in summary.get('fold_results', []):
        fold_summary.append({
            'fold': fr['fold'],
            'train_bars': fr.get('train_bars', 0),
            'test_start': str(fr.get('test_start_date', '')),
            'test_end': str(fr.get('test_end_date', '')),
            'n_trades': fr['n_trades'],
            'win_rate': fr.get('win_rate', 0),
            'pnl': fr.get('pnl', 0),
            'profit_factor': fr.get('profit_factor', 0),
            'sharpe': fr.get('sharpe', 0),
            'max_drawdown': fr.get('max_drawdown', 0),
            'ending_capital': fr['ending_capital'],
        })

    with open(results_dir / "fold_summary.json", 'w') as f:
        json.dump(fold_summary, f, indent=2)

    # Save overall summary
    overall = {
        'symbol': summary.get('symbol', ''),
        'total_trades': summary['total_trades'],
        'win_rate': summary['win_rate'],
        'total_return_pct': summary['total_return_pct'],
        'annualized_return': summary['annualized_return'],
        'sharpe_ratio': summary['sharpe_ratio'],
        'sortino_ratio': summary['sortino_ratio'],
        'max_drawdown': summary['max_drawdown'],
        'profit_factor': summary['profit_factor'],
        'calmar_ratio': summary['calmar_ratio'],
        'expectancy': summary['expectancy'],
        'total_commission': summary['total_commission'],
        'total_slippage': summary['total_slippage'],
        'n_folds': summary['n_folds'],
        'profitable_folds': summary['profitable_folds'],
        'years': summary['years'],
        'final_capital': summary['final_capital'],
        'run_date': datetime.now().isoformat(),
    }

    with open(results_dir / "summary.json", 'w') as f:
        json.dump(overall, f, indent=2)

    print(f"\nResults saved to: {results_dir}")


# ============================================================
# Main
# ============================================================

ALL_FOREX_PAIRS = ['EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD']


def run_single_pair(symbol: str, config: ForexWalkForwardConfig, n_bars: int = 50000) -> Optional[Dict]:
    """Run walk-forward backtest for a single pair."""
    print(f"\n{'#'*70}")
    print(f"# RUNNING: {symbol}")
    print(f"{'#'*70}")

    # Load data (try MT5 first, then CSV)
    try:
        df = load_forex_data_mt5(symbol, n_bars)
    except Exception as e:
        logger.warning(f"MT5 load failed for {symbol}: {e}")
        df = load_forex_data_csv(symbol)
        if df is None:
            logger.error(f"No data available for {symbol}")
            return None

    print(f"  Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    print(f"  Price range: {df['close'].min():.5f} - {df['close'].max():.5f}")

    if len(df) < config.initial_train_bars + config.purge_bars + config.test_bars:
        logger.error(f"Insufficient data for {symbol}: {len(df)} bars "
                     f"(need {config.initial_train_bars + config.purge_bars + config.test_bars})")
        return None

    # Run walk-forward backtest
    orchestrator = ForexWalkForwardOrchestrator(config, symbol=symbol)
    summary = orchestrator.run(df)

    # Print summary
    viable = orchestrator.print_summary(summary)

    # Save results
    results_dir = BASE_DIR / "results" / "forex_walkforward" / symbol
    save_results(summary, results_dir)

    summary['viable'] = viable
    return summary


def main():
    """Run forex walk-forward backtests."""
    import argparse
    parser = argparse.ArgumentParser(description="Forex Walk-Forward Backtest")
    parser.add_argument('--symbol', type=str, default=None,
                        help='Single symbol to test (default: EURUSD)')
    parser.add_argument('--all', action='store_true',
                        help='Run all 5 forex pairs')
    parser.add_argument('--bars', type=int, default=50000,
                        help='Number of bars to load (default: 50000)')
    parser.add_argument('--threshold', type=float, default=0.56,
                        help='Confidence threshold (default: 0.56)')
    parser.add_argument('--no-dynamic-slippage', action='store_true',
                        help='Disable dynamic slippage')
    parser.add_argument('--initial-train', type=int, default=15000,
                        help='Initial training window (default: 15000)')
    parser.add_argument('--test-bars', type=int, default=3000,
                        help='Test window size (default: 3000)')
    args = parser.parse_args()

    # Configure
    config = ForexWalkForwardConfig(
        initial_train_bars=args.initial_train,
        test_bars=args.test_bars,
        step_bars=args.test_bars,
        confidence_threshold=args.threshold,
        dynamic_slippage=not args.no_dynamic_slippage,
    )

    if args.all:
        symbols = ALL_FOREX_PAIRS
    elif args.symbol:
        symbols = [args.symbol.upper()]
    else:
        symbols = ['EURUSD']

    # Run each pair
    portfolio_results = {}
    viable_pairs = []

    for symbol in symbols:
        summary = run_single_pair(symbol, config, args.bars)
        if summary is not None:
            portfolio_results[symbol] = summary
            if summary.get('viable', False):
                viable_pairs.append(symbol)

    # Portfolio-level summary
    if len(portfolio_results) > 1:
        print(f"\n{'='*70}")
        print("PORTFOLIO SUMMARY")
        print(f"{'='*70}")
        print(f"\n{'Symbol':>8} | {'Trades':>6} | {'WR%':>6} | {'PF':>5} | "
              f"{'Sharpe':>6} | {'Return%':>8} | {'DD%':>6} | {'Viable':>7}")
        print("-" * 75)

        total_trades = 0
        total_return = 0

        for symbol, summary in portfolio_results.items():
            viable_str = "YES" if summary.get('viable', False) else "NO"
            print(f"{symbol:>8} | {summary['total_trades']:>6} | "
                  f"{summary['win_rate']:>5.1f}% | {summary['profit_factor']:>5.2f} | "
                  f"{summary['sharpe_ratio']:>6.2f} | {summary['total_return_pct']:>+7.1f}% | "
                  f"{summary['max_drawdown']:>5.1f}% | {viable_str:>7}")
            total_trades += summary['total_trades']
            total_return += summary['total_pnl']

        print("-" * 75)
        print(f"{'TOTAL':>8} | {total_trades:>6} |       |       |        | "
              f"${total_return:>+8,.0f} |       |")
        print(f"\nViable pairs: {viable_pairs if viable_pairs else 'NONE'}")
        print(f"Drop pairs:   {[s for s in symbols if s not in viable_pairs]}")

    return portfolio_results


if __name__ == "__main__":
    main()
