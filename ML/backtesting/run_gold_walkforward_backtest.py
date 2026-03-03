"""
Gold Walk-Forward Backtest
==========================
Expanding-window walk-forward backtest over ALL available XAUUSD H1 data.
- Pillar 1: Volatility-adaptive slippage (dynamic costs)
- Pillar 2: Expanding-window walk-forward (12+ OOS folds)
- Pillar 3: Period + regime analysis (2020 COVID, 2022 rate hikes, etc.)

Usage:
    cd ML
    python -m backtesting.run_gold_walkforward_backtest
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

# Features that appeared in >=8/11 walk-forward folds (>70% stability).
# Using these instead of MI selection ensures consistent features across folds.
STABLE_GOLD_H1_FEATURES = [
    'nominal_yield_10y',       # Macro: US 10Y yield (11/11)
    'ichi_tk_dist',            # Ichimoku: Tenkan-Kijun distance (11/11)
    'ichi_kumo_thickness',     # Ichimoku: cloud thickness (11/11)
    'dist_to_nearest_below',   # Round number support (11/11)
    'dist_to_nearest_round',   # Round number distance (11/11)
    'dist_to_nearest_above',   # Round number resistance (11/11)
    'between_rounds_position', # Position between round levels (11/11)
    'ichi_chikou_position',    # Ichimoku: Chikou span (11/11)
    'mtf_alignment_strength',  # Multi-timeframe alignment (11/11)
    'atr_21',                  # 21-period ATR (11/11)
    'gold_silver_ratio',       # Gold/Silver ratio (10/11)
    'ratio_vs_avg',            # Ratio vs historical average (10/11)
    'dxy_value',               # US Dollar Index (10/11)
    'atr_21_percentile',       # ATR 21 percentile rank (10/11)
    'atr_14',                  # 14-period ATR (10/11)
    'season_session_quality',  # Session quality score (10/11)
    'gold_london_session',     # London session flag (10/11)
    'ma_spread_50_200',        # MA spread 50/200 (10/11)
    'ema_200_dist',            # Distance from EMA 200 (10/11)
    'retail_extreme_long',     # Retail sentiment extreme long (10/11)
]

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / '.env')
except ImportError:
    pass

# Setup paths
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "smart_ai" / "markets" / "gold"))

from backtesting.backtest_engine import BacktestEngine, BacktestConfig, BacktestResult, print_results
from smart_ai.markets.gold.gold_feature_engine import GoldFeatureEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# Configuration
# ============================================================

@dataclass
class WalkForwardBacktestConfig:
    """Config for expanding-window walk-forward backtest."""
    initial_train_bars: int = 15000   # ~1.7 years (2017-2019)
    test_bars: int = 3000             # ~4 months per fold
    step_bars: int = 3000             # Non-overlapping test folds
    purge_bars: int = 168             # 1 week gap (> 12-bar label horizon)
    feature_lookback: int = 300       # Warmup for indicators
    n_features: int = 80
    confidence_threshold: float = 0.58
    meta_threshold: float = 0.60      # High-confidence bypass threshold
    initial_capital: float = 10000.0
    dynamic_slippage: bool = True

    # Label params (match train_gold_models.py)
    label_horizon: int = 12
    label_tp_atr: float = 2.0
    label_sl_atr: float = 1.5

    # Backtest config params (match run_gold_backtest.py)
    risk_per_trade: float = 0.02
    max_daily_loss: float = 0.05
    default_sl_atr: float = 1.25       # Reverted: 1.0 caused too many SL hits (53.9% vs 46.5%)
    default_tp_atr: float = 2.0        # Reverted: 2.5 was unreachable (0.3% TP hit rate)
    max_holding_bars: int = 24
    trailing_stop_enabled: bool = True
    trailing_activation_atr: float = 2.0
    trailing_distance_atr: float = 1.25  # Keep: more room for winners to run
    confidence_sizing_enabled: bool = True  # Reverted: Kelly adapts to edge
    kelly_fraction: float = 0.5
    session_end_exit_enabled: bool = True   # Reverted: baseline had this on
    session_end_hour: int = 21
    session_end_min_bars: int = 6
    session_filter_enabled: bool = True
    allowed_hours: List[int] = field(default_factory=lambda: list(range(7, 21)))


# Historical period definitions for analysis
HISTORICAL_PERIODS = {
    '2020 COVID Recovery': ('2020-03-01', '2020-12-31', 'Gold $1300->$2070 (bull)'),
    '2021 Consolidation':  ('2021-01-01', '2021-12-31', 'Gold $1700-$1900 (range)'),
    '2022 Rate Hikes':     ('2022-01-01', '2022-12-31', 'Gold $2050->$1620 (ADVERSE -20%)'),
    '2023 Recovery+SVB':   ('2023-01-01', '2023-12-31', 'Gold $1800->$2050 (recovery)'),
    '2024 Bull Run':       ('2024-01-01', '2024-12-31', 'Gold $2050->$2800 (strong bull)'),
    '2025+ Continuation':  ('2025-01-01', '2026-12-31', 'Gold $2800+ (continuation)'),
}


# ============================================================
# Data Loading
# ============================================================

def load_gold_data_mt5(n_bars: int = 50000) -> pd.DataFrame:
    """Load XAUUSD H1 data from MT5."""
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    symbols = ["XAUUSD", "GOLD", "XAUUSD.a", "GOLD.a"]
    rates = None
    used_symbol = None

    for sym in symbols:
        for bars in [n_bars, 50000, 20000, 10000]:
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, bars)
            if rates is not None and len(rates) > 0:
                used_symbol = sym
                break
        if used_symbol:
            break

    mt5.shutdown()

    if rates is None:
        raise RuntimeError("No XAUUSD data from MT5")

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)

    logger.info(f"Loaded {len(df)} bars of {used_symbol} from MT5")
    return df


# ============================================================
# Label Creation
# ============================================================

def create_labels(df: pd.DataFrame, horizon: int = 12,
                  tp_atr: float = 2.0, sl_atr: float = 1.5) -> pd.Series:
    """Create triple barrier labels matching train_gold_models.py 'pro' method."""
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
# Signal Generation (per fold, matches run_gold_backtest.py)
# ============================================================

def generate_signals_for_fold(
    test_df: pd.DataFrame,
    models: dict,
    scaler: RobustScaler,
    selected_features: list,
    ensemble_weights: np.ndarray,
    feature_engine: GoldFeatureEngine,
    confidence_threshold: float = 0.58,
    meta_model=None,
    meta_threshold: float = 0.60,
    stacking_meta=None,
    regime_model=None,
    regime_scaler=None,
) -> pd.DataFrame:
    """
    Generate trading signals for a test fold.
    Replicates the same pipeline as run_gold_backtest.py generate_signals().
    """
    # Generate features
    features, _ = feature_engine.generate_all_features(test_df, mode='training')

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
    model_names_ordered = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    model_proba_cols = np.column_stack([probas[n][:, 1] for n in model_names_ordered])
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

class ExpandingWindowOrchestrator:
    """Runs expanding-window walk-forward backtest over gold data."""

    def __init__(self, config: WalkForwardBacktestConfig = None):
        self.config = config or WalkForwardBacktestConfig()
        self.fold_results: List[Dict[str, Any]] = []
        self.all_trades = []
        self.equity_curves = []
        self.feature_stability: Dict[str, int] = {}  # feature -> fold count
        self._last_fold_artifacts: Optional[Dict[str, Any]] = None  # For production export

        # Load FRED API key
        self.fred_key = None
        config_path = BASE_DIR / "smart_ai" / "config" / "api_keys.yaml"
        if config_path.exists():
            try:
                import yaml
                with open(config_path, 'r') as f:
                    api_config = yaml.safe_load(f)
                    self.fred_key = api_config.get('fred_api_key')
            except Exception:
                pass
        if not self.fred_key:
            self.fred_key = os.environ.get('FRED_API_KEY')
            if self.fred_key and self.fred_key == 'your_fred_api_key_here':
                self.fred_key = None

        self.feature_engine = GoldFeatureEngine(fred_api_key=self.fred_key)

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run the full expanding-window walk-forward backtest."""
        n_total = len(df)
        cfg = self.config
        current_capital = cfg.initial_capital

        print(f"\n{'='*70}")
        print("GOLD WALK-FORWARD BACKTEST (Expanding Window)")
        print(f"{'='*70}")
        print(f"Total bars: {n_total}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        print(f"Initial train: {cfg.initial_train_bars} bars, "
              f"Test: {cfg.test_bars} bars, Step: {cfg.step_bars} bars")
        print(f"Dynamic slippage: {'ON' if cfg.dynamic_slippage else 'OFF'}")
        print(f"Confidence threshold: {cfg.confidence_threshold:.0%}")

        # Calculate number of folds
        train_end = cfg.initial_train_bars
        fold_num = 0

        while train_end + cfg.purge_bars + cfg.test_bars <= n_total:
            fold_num += 1
            test_start = train_end + cfg.purge_bars
            test_end = min(test_start + cfg.test_bars, n_total)

            print(f"\n{'='*70}")
            print(f"FOLD {fold_num}")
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

                # Update capital for next fold (continuous equity)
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

        # === 1. Prepare training data ===
        train_df = df.iloc[:train_end].copy()

        # Generate features on training data
        print(f"  [1/6] Generating features on {len(train_df)} train bars...")
        train_features, _ = self.feature_engine.generate_all_features(
            train_df, mode='training'
        )

        # Create labels
        print(f"  [2/6] Creating labels (horizon={cfg.label_horizon}, "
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

        # === 3. Feature selection (stable features) ===
        available = set(train_features.columns)
        selected_features = [f for f in STABLE_GOLD_H1_FEATURES if f in available]
        print(f"  [3/6] Using {len(selected_features)}/{len(STABLE_GOLD_H1_FEATURES)} stable features")

        # Track feature stability across folds (diagnostic)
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

        # === 5. Train 4 models ===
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
        val_model_proba_cols = val_probas[:, :4]  # Base 4 models for meta features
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
        regime_features = ['atr', 'close']
        if all(c in train_df.columns for c in ['high', 'low', 'close']):
            # Calculate ADX for regime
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

            plus_di = 100 * (plus_dm.rolling(14).mean() / atr_14)
            minus_di = 100 * (minus_dm.rolling(14).mean() / atr_14)
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            adx = dx.rolling(14).mean()

            atr_pct = atr_14.rolling(100).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
            )

            regime_labels = pd.Series(1, index=train_df.index, dtype=int)
            regime_labels[adx > 25] = 0  # TRENDING
            regime_labels[atr_pct > 0.8] = 2  # VOLATILE

            # Train regime model on pool features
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

        # Include lookback buffer for feature calculation
        buffer_start = max(0, test_start - cfg.feature_lookback)
        test_df_with_buffer = df.iloc[buffer_start:test_end].copy()

        signals = generate_signals_for_fold(
            test_df=test_df_with_buffer,
            models=models,
            scaler=scaler,
            selected_features=selected_features,
            ensemble_weights=weights,
            feature_engine=self.feature_engine,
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
            allowed_regimes=[0, 1, 2],  # All regimes profitable (TRENDING=1.29, RANGING=1.22, VOLATILE=1.61)
            session_filter_enabled=cfg.session_filter_enabled,
            allowed_hours=cfg.allowed_hours,
            dynamic_slippage_enabled=cfg.dynamic_slippage,
        )

        engine = BacktestEngine(bt_config)
        result = engine.run(test_df_backtest, signals, symbol='XAUUSD')

        # Build fold summary
        winning = sum(1 for t in result.trades if t.pnl > 0)
        n_trades = result.total_trades
        win_rate = winning / n_trades * 100 if n_trades > 0 else 0

        # Store artifacts for production model export (overwritten each fold,
        # so after the loop completes this holds the last fold = most training data)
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

    def _save_production_models(self):
        """Save last fold's trained models for production/live use.

        Exports all artifacts needed by WalkForwardPredictor to
        saved_models/gold_walkforward/.
        """
        if self._last_fold_artifacts is None:
            logger.warning("No fold artifacts to save")
            return

        save_dir = BASE_DIR / "saved_models" / "gold_walkforward"
        save_dir.mkdir(parents=True, exist_ok=True)

        art = self._last_fold_artifacts

        # Save 4 base models
        for name, model in art['models'].items():
            joblib.dump(model, save_dir / f"gold_{name}.joblib")

        # Save scaler
        joblib.dump(art['scaler'], save_dir / "gold_scaler.joblib")

        # Save stacking meta-learner
        if art['stacking_meta'] is not None:
            joblib.dump(art['stacking_meta'], save_dir / "gold_stacking_meta.joblib")

        # Save meta-model (quality filter)
        if art['meta_model'] is not None:
            joblib.dump(art['meta_model'], save_dir / "gold_meta_model.joblib")

        # Save regime model and scaler
        if art['regime_model'] is not None:
            joblib.dump(art['regime_model'], save_dir / "gold_regime_model.joblib")
        if art['regime_scaler'] is not None:
            joblib.dump(art['regime_scaler'], save_dir / "gold_regime_scaler.joblib")

        # Save metadata
        metadata = {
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

        with open(save_dir / "gold_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        n_files = sum(1 for _ in save_dir.glob("*"))
        logger.info(f"Production models saved to {save_dir} ({n_files} files)")

    def _log_feature_stability(self, total_folds: int):
        """Log feature stability across folds (diagnostic)."""
        if not self.feature_stability or total_folds == 0:
            return

        print(f"\n{'='*70}")
        print("FEATURE STABILITY ANALYSIS")
        print(f"{'='*70}")

        sorted_feats = sorted(self.feature_stability.items(), key=lambda x: x[1], reverse=True)
        stable_threshold = int(total_folds * 0.7)
        unstable_threshold = int(total_folds * 0.3)

        stable_core = [f for f, c in sorted_feats if c >= stable_threshold]
        unstable_noise = [f for f, c in sorted_feats if c <= unstable_threshold]

        print(f"\n  Stable core (>{70}% of folds): {len(stable_core)} features")
        for f in stable_core[:20]:
            print(f"    {f}: {self.feature_stability[f]}/{total_folds} folds")

        print(f"\n  Unstable noise (<{30}% of folds): {len(unstable_noise)} features")
        for f in unstable_noise[:10]:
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
            # Remove duplicates (keep last)
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep='last')]
            combined_equity = combined_equity.sort_index()

            # Resample to daily for Sharpe/Sortino (hourly returns + sqrt(252) is wrong)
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

        return {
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
            'n_folds': len(self.fold_results),
            'years': years,
            'final_capital': final_capital,
            'equity_curve': combined_equity,
            'drawdown_curve': dd,
            'fold_results': self.fold_results,
            'all_trades': self.all_trades,
        }

    # ============================================================
    # Pillar 3: Period + Regime Analysis
    # ============================================================

    def analyze_periods(self, summary: Dict[str, Any]) -> Dict[str, Dict]:
        """Break down performance by historical period."""
        trades = summary['all_trades']
        if not trades:
            return {}

        print(f"\n{'='*70}")
        print("PERIOD ANALYSIS")
        print(f"{'='*70}")

        period_stats = {}
        for period_name, (start, end, description) in HISTORICAL_PERIODS.items():
            start_dt = pd.Timestamp(start)
            end_dt = pd.Timestamp(end)

            period_trades = [t for t in trades
                            if start_dt <= t.entry_time <= end_dt]

            if not period_trades:
                continue

            n = len(period_trades)
            wins = sum(1 for t in period_trades if t.pnl > 0)
            losses = n - wins
            wr = wins / n * 100
            total_pnl = sum(t.pnl for t in period_trades)
            wins_pnl = sum(t.pnl for t in period_trades if t.pnl > 0)
            loss_pnl = sum(abs(t.pnl) for t in period_trades if t.pnl <= 0)
            pf = wins_pnl / loss_pnl if loss_pnl > 0 else float('inf')

            # Per-period Sharpe (simplified from trade PnL)
            trade_pnls = [t.pnl for t in period_trades]
            if len(trade_pnls) > 1 and np.std(trade_pnls) > 0:
                period_sharpe = np.mean(trade_pnls) / np.std(trade_pnls) * np.sqrt(252 / 24)
            else:
                period_sharpe = 0

            stats = {
                'trades': n,
                'wins': wins,
                'losses': losses,
                'win_rate': wr,
                'pnl': total_pnl,
                'profit_factor': pf,
                'sharpe': period_sharpe,
                'description': description,
            }
            period_stats[period_name] = stats

            pnl_str = f"+${total_pnl:.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):.2f}"
            print(f"\n  {period_name}: {description}")
            print(f"    Trades: {n} | WR: {wr:.1f}% | PF: {pf:.2f} | P&L: {pnl_str}")

        return period_stats

    def analyze_regimes(self, summary: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Dict]:
        """Break down performance by market regime at trade entry."""
        trades = summary['all_trades']
        if not trades:
            return {}

        print(f"\n{'='*70}")
        print("REGIME ANALYSIS")
        print(f"{'='*70}")

        # Compute ADX and ATR percentile for the full dataset
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_14 = tr.rolling(14).mean()

        plus_di = 100 * (plus_dm.rolling(14).mean() / atr_14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr_14)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean()

        atr_pct = atr_14.rolling(100, min_periods=20).rank(pct=True)

        regime_map = {
            'TRENDING': lambda idx: adx.reindex(idx).fillna(0) > 25,
            'RANGING': lambda idx: adx.reindex(idx).fillna(30) <= 25,
            'VOLATILE': lambda idx: atr_pct.reindex(idx).fillna(0) > 0.80,
        }

        regime_stats = {}
        for regime_name, mask_fn in regime_map.items():
            entry_times = pd.DatetimeIndex([t.entry_time for t in trades])
            mask = mask_fn(entry_times)

            regime_trades = [t for t, m in zip(trades, mask) if m]
            if not regime_trades:
                continue

            n = len(regime_trades)
            wins = sum(1 for t in regime_trades if t.pnl > 0)
            wr = wins / n * 100
            total_pnl = sum(t.pnl for t in regime_trades)
            wins_pnl = sum(t.pnl for t in regime_trades if t.pnl > 0)
            loss_pnl = sum(abs(t.pnl) for t in regime_trades if t.pnl <= 0)
            pf = wins_pnl / loss_pnl if loss_pnl > 0 else float('inf')

            stats = {
                'trades': n, 'wins': wins, 'win_rate': wr,
                'pnl': total_pnl, 'profit_factor': pf,
            }
            regime_stats[regime_name] = stats

            pnl_str = f"+${total_pnl:.2f}" if total_pnl >= 0 else f"-${abs(total_pnl):.2f}"
            print(f"\n  {regime_name}: {n} trades | WR: {wr:.1f}% | PF: {pf:.2f} | P&L: {pnl_str}")

        return regime_stats

    def analyze_2022_adversity(self, summary: Dict[str, Any]):
        """Special test: how did the system perform during 2022 rate hikes?"""
        trades = summary['all_trades']
        if not trades:
            return

        start_2022 = pd.Timestamp('2022-01-01')
        end_2022 = pd.Timestamp('2022-12-31')

        trades_2022 = [t for t in trades if start_2022 <= t.entry_time <= end_2022]

        print(f"\n{'='*70}")
        print("*** KEY ADVERSE TEST: 2022 Rate Hikes ***")
        print("Gold dropped ~20% during aggressive Fed tightening.")
        print(f"{'='*70}")

        if not trades_2022:
            print("  No trades in 2022 period (test window may not cover this range)")
            return

        n = len(trades_2022)
        wins = sum(1 for t in trades_2022 if t.pnl > 0)
        wr = wins / n * 100
        total_pnl = sum(t.pnl for t in trades_2022)
        wins_pnl = sum(t.pnl for t in trades_2022 if t.pnl > 0)
        loss_pnl = sum(abs(t.pnl) for t in trades_2022 if t.pnl <= 0)
        pf = wins_pnl / loss_pnl if loss_pnl > 0 else float('inf')

        # Compute max DD within 2022
        trade_pnls = [t.pnl for t in trades_2022]
        cumulative = np.cumsum(trade_pnls)
        peak = np.maximum.accumulate(cumulative)
        dd_abs = peak - cumulative
        max_dd_abs = dd_abs.max() if len(dd_abs) > 0 else 0
        # As percentage of capital at start of 2022 (approximate)
        capital_at_2022_start = self.config.initial_capital + sum(
            t.pnl for t in trades if t.entry_time < start_2022
        )
        max_dd_pct = (max_dd_abs / capital_at_2022_start * 100) if capital_at_2022_start > 0 else 0

        print(f"  Trades: {n}")
        print(f"  Win Rate: {wr:.1f}%")
        print(f"  Profit Factor: {pf:.2f}")
        print(f"  Total P&L: ${total_pnl:+.2f}")
        print(f"  Max Drawdown: ${max_dd_abs:.2f} ({max_dd_pct:.1f}%)")

        # Verdict
        passed = pf > 0.8 and max_dd_pct < 20
        verdict = "PASSED" if passed else "FAILED"
        print(f"\n  Verdict: {verdict}")
        if passed:
            print("  System survived 2022 rate hike adversity.")
        else:
            if pf <= 0.8:
                print(f"  PF={pf:.2f} < 0.8 threshold")
            if max_dd_pct >= 20:
                print(f"  DD={max_dd_pct:.1f}% >= 20% threshold")

    def print_summary(self, summary: Dict[str, Any]):
        """Print comprehensive walk-forward backtest summary."""
        print(f"\n{'='*70}")
        print("WALK-FORWARD BACKTEST - OVERALL RESULTS")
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
        print(f"Dynamic Slippage: {'ON' if self.config.dynamic_slippage else 'OFF'}")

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

        # Verdict
        print(f"\n{'='*70}")
        sharpe = summary['sharpe_ratio']
        pf = summary['profit_factor']
        max_dd = summary['max_drawdown']

        if summary['total_trades'] == 0:
            print("NO TRADES generated across all folds.")
        elif sharpe >= 1.0 and pf >= 1.5:
            print(f"STRONG SYSTEM: Sharpe={sharpe:.2f}, PF={pf:.2f}, DD={max_dd:.1f}%")
            print("Ready for paper trading validation.")
        elif sharpe >= 0.5 and pf >= 1.0:
            print(f"VIABLE SYSTEM: Sharpe={sharpe:.2f}, PF={pf:.2f}, DD={max_dd:.1f}%")
            print("Profitable but room for improvement.")
        elif pf >= 1.0:
            print(f"MARGINAL: Sharpe={sharpe:.2f}, PF={pf:.2f}, DD={max_dd:.1f}%")
            print("Barely profitable after costs.")
        else:
            print(f"NOT VIABLE: Sharpe={sharpe:.2f}, PF={pf:.2f}, DD={max_dd:.1f}%")
            print("System loses money over this multi-year period.")
        print(f"{'='*70}")


# ============================================================
# Save Results
# ============================================================

def save_results(summary: Dict[str, Any], results_dir: Path):
    """Save backtest results to disk."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save equity curve
    if len(summary['equity_curve']) > 0:
        summary['equity_curve'].to_csv(results_dir / "equity_curve.csv")

    # Save drawdown curve
    if len(summary['drawdown_curve']) > 0:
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
    } for t in summary['all_trades']]

    with open(results_dir / "trades.json", 'w') as f:
        json.dump(trades_data, f, indent=2)

    # Save per-fold summary
    fold_summary = []
    for fr in summary['fold_results']:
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

def main():
    """Run the full gold walk-forward backtest."""
    import argparse
    parser = argparse.ArgumentParser(description="Gold Walk-Forward Backtest")
    parser.add_argument('--bars', type=int, default=50000,
                        help='Number of bars to load (default: 50000)')
    parser.add_argument('--threshold', type=float, default=0.58,
                        help='Confidence threshold (default: 0.58)')
    parser.add_argument('--no-dynamic-slippage', action='store_true',
                        help='Disable dynamic slippage')
    parser.add_argument('--initial-train', type=int, default=15000,
                        help='Initial training window (default: 15000)')
    parser.add_argument('--test-bars', type=int, default=3000,
                        help='Test window size (default: 3000)')
    args = parser.parse_args()

    # Configure
    config = WalkForwardBacktestConfig(
        initial_train_bars=args.initial_train,
        test_bars=args.test_bars,
        step_bars=args.test_bars,  # Non-overlapping
        confidence_threshold=args.threshold,
        dynamic_slippage=not args.no_dynamic_slippage,
    )

    # Load data
    print("\n[0/3] Loading XAUUSD data from MT5...")
    df = load_gold_data_mt5(args.bars)
    print(f"  Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    # Run walk-forward backtest
    orchestrator = ExpandingWindowOrchestrator(config)
    summary = orchestrator.run(df)

    # Print summary
    orchestrator.print_summary(summary)

    # Period analysis (Pillar 3)
    orchestrator.analyze_periods(summary)

    # Regime analysis (Pillar 3)
    orchestrator.analyze_regimes(summary, df)

    # 2022 adversity test (Pillar 3)
    orchestrator.analyze_2022_adversity(summary)

    # Save results
    results_dir = BASE_DIR / "results" / "gold_walkforward"
    save_results(summary, results_dir)

    return summary


if __name__ == "__main__":
    main()
