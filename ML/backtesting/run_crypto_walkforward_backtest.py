"""
Crypto Walk-Forward Backtest
==============================
Expanding-window walk-forward backtest for crypto pairs:
BTCUSDT, ETHUSDT.

Replicates the gold/forex walk-forward architecture:
- 4-model ensemble (XGB, LGB, RF, GB) with gold-validated hyperparameters
- Stacking meta-learner (LogisticRegression)
- Meta-model quality filter (XGBoost)
- Regime classifier (XGBoost, 3-class)
- Data from Binance public API (free, no keys)

Usage:
    cd ML
    python -m backtesting.run_crypto_walkforward_backtest
    python -m backtesting.run_crypto_walkforward_backtest --symbol BTCUSDT
    python -m backtesting.run_crypto_walkforward_backtest --all

Pattern: run_forex_walkforward_backtest.py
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

# Setup paths
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from backtesting.backtest_engine import BacktestEngine, BacktestConfig, BacktestResult, print_results
from smart_ai.markets.crypto.crypto_feature_engine_v2 import CryptoFeatureEngineV2
from smart_ai.markets.crypto.crypto_collectors_v2 import BinanceOHLCVCollector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# Stable Features (forced across all folds)
# ============================================================

STABLE_CRYPTO_FEATURES = [
    # Ichimoku (most stable category: 5/8)
    'ichi_tk_dist', 'ichi_kumo_thickness', 'ichi_chikou_position',
    'ichi_price_vs_kumo', 'ichi_signal_strength',
    # Round numbers (4/6)
    'dist_to_nearest_round', 'dist_to_nearest_above',
    'dist_to_nearest_below', 'between_rounds_position',
    # Volatility (stable)
    'atr_21', 'atr_14', 'atr_21_percentile', 'bb_position',
    # Moving averages
    'ma_spread_50_200', 'ema_200_dist', 'golden_cross',
    # Multi-TF
    'mtf_alignment_strength', 'h4_trend', 'd1_trend',
    # Momentum
    'rsi_14', 'macd_hist', 'adx_14',
    # Volume profile (crypto-specific, replaces sessions)
    'volume_vs_hourly_avg', 'crypto_high_activity',
    # Funding/Derivatives (crypto-specific)
    'funding_rate', 'oi_change_24h', 'ls_ratio',
    'derivatives_sentiment', 'taker_buy_ratio',
    # Sentiment
    'fear_greed_value', 'btc_dominance',
]
# Total forced: 31, remaining MI-selected: 19 (for n_features=50)


# ============================================================
# Configuration
# ============================================================

@dataclass
class CryptoWalkForwardConfig:
    """Config for crypto expanding-window walk-forward backtest."""
    initial_train_bars: int = 15000    # ~1.7 years of hourly data
    test_bars: int = 3000              # ~4 months per fold
    step_bars: int = 3000
    purge_bars: int = 168              # 1 week gap
    feature_lookback: int = 300
    n_features: int = 50               # 31 forced + 19 MI-selected
    confidence_threshold: float = 0.56
    meta_threshold: float = 0.60
    initial_capital: float = 10000.0
    dynamic_slippage: bool = True

    # Label params
    label_horizon: int = 12
    label_tp_atr: float = 2.0
    label_sl_atr: float = 1.5

    # Backtest config (adapted from gold, no sessions)
    risk_per_trade: float = 0.015
    max_daily_loss: float = 0.04
    default_sl_atr: float = 1.25
    default_tp_atr: float = 2.0
    max_holding_bars: int = 24
    trailing_stop_enabled: bool = True
    trailing_activation_atr: float = 2.0
    trailing_distance_atr: float = 1.25
    confidence_sizing_enabled: bool = True
    kelly_fraction: float = 0.5

    # NO session features for crypto (24/7 market)
    session_end_exit_enabled: bool = False
    session_filter_enabled: bool = False
    allowed_hours: List[int] = field(default_factory=lambda: list(range(24)))  # All hours
    max_signals_per_day: int = 8  # Higher for 24/7 market

    # Viability thresholds
    min_win_rate: float = 51.5
    min_profit_factor: float = 1.05
    min_profitable_folds_pct: float = 0.6


# ============================================================
# Data Loading
# ============================================================

def load_crypto_data_binance(symbol: str = 'BTCUSDT',
                              start_date: str = '2020-01-01',
                              max_bars: int = 50000) -> pd.DataFrame:
    """Load crypto H1 data from Binance API with CSV caching."""
    csv_path = BASE_DIR / "data" / f"{symbol}_h1_binance.csv"

    # Try CSV cache first
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=['time'], index_col='time')
        logger.info(f"Loaded {len(df)} bars from cache: {csv_path}")
        if len(df) >= 10000:
            return df

    # Download from Binance
    logger.info(f"Downloading {symbol} H1 data from Binance...")
    collector = BinanceOHLCVCollector()
    df = collector.get_historical_klines(
        symbol=symbol, interval='1h',
        start_date=start_date, max_bars=max_bars
    )

    if df is None or len(df) < 1000:
        raise RuntimeError(f"Failed to download sufficient {symbol} data from Binance")

    # Cache to CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index_label='time')
    logger.info(f"Cached {len(df)} bars to {csv_path}")

    return df


def load_crypto_data_csv(symbol: str) -> Optional[pd.DataFrame]:
    """Try to load crypto data from CSV file."""
    csv_paths = [
        BASE_DIR / "data" / f"{symbol}_h1_binance.csv",
        BASE_DIR / "data" / f"{symbol}_h1.csv",
        BASE_DIR / "data" / "historical" / f"{symbol}_h1.csv",
    ]
    for path in csv_paths:
        if path.exists():
            df = pd.read_csv(path, parse_dates=['time'], index_col='time')
            logger.info(f"Loaded {len(df)} bars from {path}")
            return df
    return None


# ============================================================
# Label Creation (identical to forex/gold)
# ============================================================

def create_labels(df: pd.DataFrame, horizon: int = 12,
                  tp_atr: float = 2.0, sl_atr: float = 1.5) -> pd.Series:
    """Create triple barrier labels."""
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
# Signal Generation (identical pipeline to forex/gold)
# ============================================================

def generate_signals_for_fold(
    test_df: pd.DataFrame,
    models: dict,
    scaler: RobustScaler,
    selected_features: list,
    ensemble_weights: np.ndarray,
    feature_engine: CryptoFeatureEngineV2,
    symbol: str = 'BTCUSDT',
    confidence_threshold: float = 0.56,
    meta_model=None,
    meta_threshold: float = 0.60,
    stacking_meta=None,
    regime_model=None,
    regime_scaler=None,
) -> pd.DataFrame:
    """Generate trading signals for a test fold."""
    features, _ = feature_engine.generate_all_features(test_df, symbol=symbol, mode='training')

    missing = [f for f in selected_features if f not in features.columns]
    if missing:
        for f in missing:
            features[f] = 0.0

    X = features[selected_features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    X_scaled = scaler.transform(X.values)

    probas = {}
    model_names_base = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    for name, model in models.items():
        probas[name] = model.predict_proba(X_scaled)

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

    model_proba_cols = np.column_stack([probas[n][:, 1] for n in model_names_base])
    model_dirs = (model_proba_cols > 0.5).astype(int)
    agreement = np.maximum(model_dirs.sum(axis=1), (1 - model_dirs).sum(axis=1))

    direction = np.ones(len(X), dtype=int)  # HOLD
    quality = np.zeros(len(X), dtype=int)

    if regime_model is not None and regime_scaler is not None:
        X_regime_scaled = regime_scaler.transform(X.values)
        regime = regime_model.predict(X_regime_scaled).astype(int)
    else:
        regime = np.ones(len(X), dtype=int)

    buy_mask = (bullish_prob > 0.5) & (confidence >= confidence_threshold)
    sell_mask = (bullish_prob <= 0.5) & (confidence >= confidence_threshold)
    direction[buy_mask] = 2
    direction[sell_mask] = 0

    # Trend filter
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
# Orchestrator
# ============================================================

class CryptoWalkForwardOrchestrator:
    """Runs expanding-window walk-forward backtest for a single crypto pair."""

    def __init__(self, config: CryptoWalkForwardConfig = None, symbol: str = 'BTCUSDT'):
        self.config = config or CryptoWalkForwardConfig()
        self.symbol = symbol
        self.fold_results: List[Dict[str, Any]] = []
        self.all_trades = []
        self.equity_curves = []
        self.feature_stability: Dict[str, int] = {}
        self._last_fold_artifacts: Optional[Dict[str, Any]] = None
        self.feature_engine = CryptoFeatureEngineV2()

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run the full expanding-window walk-forward backtest."""
        n_total = len(df)
        cfg = self.config
        current_capital = cfg.initial_capital

        print(f"\n{'='*70}")
        print(f"CRYPTO WALK-FORWARD BACKTEST: {self.symbol} (Expanding Window)")
        print(f"{'='*70}")
        print(f"Total bars: {n_total}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Price range: {df['close'].min():.2f} - {df['close'].max():.2f}")
        print(f"Initial train: {cfg.initial_train_bars} bars, "
              f"Test: {cfg.test_bars} bars, Step: {cfg.step_bars} bars")
        print(f"Confidence threshold: {cfg.confidence_threshold:.0%}")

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
                    'fold': fold_num, 'n_trades': 0, 'pnl': 0, 'win_rate': 0,
                    'ending_capital': current_capital, 'trades': [],
                    'equity_curve': None,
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

        # 1. Training data
        train_df = df.iloc[:train_end].copy()

        print(f"  [1/7] Generating features on {len(train_df)} train bars...")
        train_features, all_feature_names = self.feature_engine.generate_all_features(
            train_df, symbol=self.symbol, mode='training'
        )

        # 2. Labels
        print(f"  [2/7] Creating labels...")
        train_labels = create_labels(train_df, horizon=cfg.label_horizon,
                                     tp_atr=cfg.label_tp_atr, sl_atr=cfg.label_sl_atr)

        common_idx = train_features.index.intersection(train_labels.index)
        train_features = train_features.loc[common_idx]
        train_labels = train_labels.loc[common_idx]

        valid_mask = ~train_features.isna().any(axis=1) & ~train_labels.isna()
        train_features = train_features[valid_mask]
        train_labels = train_labels[valid_mask]
        train_features = train_features.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        if len(train_features) < 1000:
            raise ValueError(f"Insufficient training data: {len(train_features)} samples")

        # 3. Feature selection
        available = set(train_features.columns)
        forced_features = [f for f in STABLE_CRYPTO_FEATURES if f in available]
        print(f"  [3/7] {len(forced_features)}/{len(STABLE_CRYPTO_FEATURES)} forced features available")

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

        for feat in selected_features:
            self.feature_stability[feat] = self.feature_stability.get(feat, 0) + 1

        X_train_selected = train_features[selected_features]
        y_train = train_labels

        # 4. Scale
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected.values)
        y_train_arr = y_train.values

        val_split = int(len(X_train_scaled) * 0.8)
        X_tr = X_train_scaled[:val_split]
        y_tr = y_train_arr[:val_split]
        X_va = X_train_scaled[val_split:]
        y_va = y_train_arr[val_split:]

        # 5. Train 4 models
        print(f"  [4/7] Training 4 models ({len(X_tr)} train, {len(X_va)} val)...")
        models = {}

        xgb_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
            gamma=0.2, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, eval_metric='logloss'
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        models['xgboost'] = xgb_model

        lgb_model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            num_leaves=31, subsample=0.7, colsample_bytree=0.7,
            min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                       callbacks=[lgb.early_stopping(50, verbose=False)])
        models['lightgbm'] = lgb_model

        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_split=15,
            min_samples_leaf=10, max_features='sqrt',
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_tr, y_tr)
        models['random_forest'] = rf_model

        gb_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_samples_split=15, min_samples_leaf=10,
            random_state=42
        )
        gb_model.fit(X_tr, y_tr)
        models['gradient_boosting'] = gb_model

        # Ensemble weights
        val_accs = {}
        for name, model in models.items():
            pred = model.predict(X_va)
            val_accs[name] = accuracy_score(y_va, pred)
            print(f"    {name}: val_acc={val_accs[name]:.4f}")

        model_names_all = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
        weights = np.array([val_accs[n] for n in model_names_all])
        weights = weights / weights.sum()

        # 5b. Stacking meta-learner
        val_probas = np.column_stack([
            models[n].predict_proba(X_va)[:, 1] for n in model_names_all
        ])
        stacking_meta = LogisticRegression(C=1.0, penalty='l2', max_iter=1000)
        stacking_meta.fit(val_probas, y_va)
        stack_acc = stacking_meta.score(val_probas, y_va)
        print(f"    stacking: val_acc={stack_acc:.4f}")

        # 5c. Meta-model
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
                meta_labels[meta_split:], meta_model.predict(meta_X[meta_split:])
            )
            print(f"    meta-model: val_acc={meta_acc:.4f}")

        # 5e. Regime classifier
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

        # 6. Generate signals
        print(f"  [6/7] Generating signals on test window...")
        buffer_start = max(0, test_start - cfg.feature_lookback)
        test_df_with_buffer = df.iloc[buffer_start:test_end].copy()

        signals = generate_signals_for_fold(
            test_df=test_df_with_buffer,
            models=models, scaler=scaler,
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

        test_index = df.index[test_start:test_end]
        signals = signals.reindex(test_index)
        test_df_backtest = df.loc[test_index].copy()

        signals = signals.fillna({'direction': 1, 'quality': 0, 'regime': 1}).astype(int)

        n_active = (signals['direction'] != 1).sum()
        print(f"    Active signals: {n_active} / {len(signals)}")

        # 7. Backtest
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
            session_end_hour=0,
            session_end_min_bars=6,
            regime_change_exit_enabled=False,
            allowed_regimes=[0, 1, 2],
            session_filter_enabled=cfg.session_filter_enabled,
            allowed_hours=cfg.allowed_hours,
            dynamic_slippage_enabled=cfg.dynamic_slippage,
        )

        engine = BacktestEngine(bt_config)
        result = engine.run(test_df_backtest, signals, symbol=self.symbol)

        winning = sum(1 for t in result.trades if t.pnl > 0)
        n_trades = result.total_trades
        win_rate = winning / n_trades * 100 if n_trades > 0 else 0

        self._last_fold_artifacts = {
            'models': models, 'scaler': scaler,
            'stacking_meta': stacking_meta, 'meta_model': meta_model,
            'regime_model': regime_model, 'regime_scaler': regime_scaler,
            'selected_features': selected_features,
            'ensemble_weights': weights, 'val_accuracies': val_accs,
            'fold_num': fold_num, 'train_bars': train_end,
        }

        return {
            'fold': fold_num, 'train_bars': train_end,
            'test_start_date': test_index[0] if len(test_index) > 0 else None,
            'test_end_date': test_index[-1] if len(test_index) > 0 else None,
            'n_trades': n_trades, 'winning_trades': winning,
            'losing_trades': n_trades - winning, 'win_rate': win_rate,
            'pnl': result.total_return, 'pnl_pct': result.total_return_pct,
            'sharpe': result.sharpe_ratio, 'profit_factor': result.profit_factor,
            'max_drawdown': result.max_drawdown,
            'ending_capital': engine.equity,
            'trades': result.trades, 'equity_curve': result.equity_curve,
            'val_accuracies': val_accs,
        }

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
        """Save last fold's trained models for production use."""
        if self._last_fold_artifacts is None:
            return

        save_dir = BASE_DIR / "saved_models" / "crypto_walkforward" / self.symbol
        save_dir.mkdir(parents=True, exist_ok=True)

        art = self._last_fold_artifacts
        prefix = f"crypto_{self.symbol.lower()}"

        for name, model in art['models'].items():
            joblib.dump(model, save_dir / f"{prefix}_{name}.joblib")
        joblib.dump(art['scaler'], save_dir / f"{prefix}_scaler.joblib")

        if art['stacking_meta'] is not None:
            joblib.dump(art['stacking_meta'], save_dir / f"{prefix}_stacking_meta.joblib")
        if art['meta_model'] is not None:
            joblib.dump(art['meta_model'], save_dir / f"{prefix}_meta_model.joblib")
        if art['regime_model'] is not None:
            joblib.dump(art['regime_model'], save_dir / f"{prefix}_regime_model.joblib")
        if art['regime_scaler'] is not None:
            joblib.dump(art['regime_scaler'], save_dir / f"{prefix}_regime_scaler.joblib")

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
                'session_filter_enabled': False,
                'allowed_hours': list(range(24)),
            },
            'exported_at': datetime.now().isoformat(),
        }

        with open(save_dir / f"{prefix}_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Production models saved to {save_dir}")

    def _log_feature_stability(self, total_folds):
        """Log feature stability."""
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

    def _build_summary(self, df, final_capital):
        """Build overall summary."""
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

        if self.equity_curves:
            combined_equity = pd.concat(self.equity_curves)
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep='last')]
            combined_equity = combined_equity.sort_index()

            daily_equity = combined_equity.resample('D').last().dropna()
            daily_returns = daily_equity.pct_change().dropna()
            sharpe = daily_returns.mean() / daily_returns.std() * np.sqrt(252) if len(daily_returns) > 0 and daily_returns.std() > 0 else 0

            downside = daily_returns[daily_returns < 0]
            sortino = daily_returns.mean() / downside.std() * np.sqrt(252) if len(downside) > 0 and downside.std() > 0 else 0

            peak = combined_equity.expanding().max()
            dd = (combined_equity - peak) / peak
            max_dd = abs(dd.min()) * 100

            first_date = combined_equity.index[0]
            last_date = combined_equity.index[-1]
            years = (last_date - first_date).days / 365.25
            ann_return = ((final_capital / cfg.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
            calmar = ann_return / max_dd if max_dd > 0 else 0
        else:
            combined_equity = pd.Series(dtype=float)
            sharpe = sortino = max_dd = ann_return = calmar = 0
            dd = pd.Series(dtype=float)
            years = 0

        total_commission = sum(t.commission for t in self.all_trades)
        total_slippage = sum(t.slippage for t in self.all_trades)
        profitable_folds = sum(1 for fr in self.fold_results if fr.get('pnl', 0) > 0)

        return {
            'symbol': self.symbol,
            'total_trades': total_trades, 'winning_trades': winning,
            'losing_trades': losing,
            'win_rate': winning / total_trades * 100 if total_trades > 0 else 0,
            'total_pnl': total_pnl, 'total_return_pct': total_return_pct,
            'annualized_return': ann_return,
            'sharpe_ratio': sharpe, 'sortino_ratio': sortino,
            'max_drawdown': max_dd, 'profit_factor': profit_factor,
            'calmar_ratio': calmar, 'avg_win': avg_win, 'avg_loss': avg_loss,
            'expectancy': (winning/total_trades * avg_win - losing/total_trades * avg_loss) if total_trades > 0 else 0,
            'total_commission': total_commission, 'total_slippage': total_slippage,
            'n_folds': len(self.fold_results),
            'profitable_folds': profitable_folds,
            'years': years, 'final_capital': final_capital,
            'equity_curve': combined_equity, 'drawdown_curve': dd,
            'fold_results': self.fold_results, 'all_trades': self.all_trades,
        }

    def print_summary(self, summary):
        """Print walk-forward results."""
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

        if summary['all_trades']:
            reasons = Counter(t.exit_reason for t in summary['all_trades'])
            print(f"\n--- Exit Reasons ---")
            for reason, count in reasons.most_common():
                pct = count / summary['total_trades'] * 100
                print(f"  {reason}: {count} ({pct:.1f}%)")

        # Viability
        cfg = self.config
        wr = summary['win_rate']
        pf = summary['profit_factor']
        profitable_folds_pct = summary['profitable_folds'] / max(summary['n_folds'], 1)

        print(f"\n{'='*70}")
        viable = (wr >= cfg.min_win_rate and pf >= cfg.min_profit_factor and
                  profitable_folds_pct >= cfg.min_profitable_folds_pct)

        if viable and summary['sharpe_ratio'] >= 0.8:
            print(f"VIABLE SYSTEM: WR={wr:.1f}%, PF={pf:.2f}, Sharpe={summary['sharpe_ratio']:.2f}")
            print("Ready for live validation.")
        elif viable:
            print(f"MARGINALLY VIABLE: WR={wr:.1f}%, PF={pf:.2f}, Sharpe={summary['sharpe_ratio']:.2f}")
            print("Needs optimization.")
        else:
            print(f"NOT VIABLE: WR={wr:.1f}%, PF={pf:.2f}")
            print(f"  Min WR: {cfg.min_win_rate}%, Min PF: {cfg.min_profit_factor}")


# ============================================================
# Main
# ============================================================

def run_single_pair(symbol: str, config: CryptoWalkForwardConfig = None):
    """Run walk-forward backtest for a single crypto pair."""
    config = config or CryptoWalkForwardConfig()

    # Load data
    df = load_crypto_data_csv(symbol)
    if df is None:
        logger.info(f"No cached data for {symbol}, downloading from Binance...")
        df = load_crypto_data_binance(symbol, start_date='2020-01-01')

    logger.info(f"Data loaded: {len(df)} bars, {df.index[0]} to {df.index[-1]}")

    # Run backtest
    orchestrator = CryptoWalkForwardOrchestrator(config=config, symbol=symbol)
    summary = orchestrator.run(df)
    orchestrator.print_summary(summary)

    # Save results
    results_dir = BASE_DIR / "results" / "crypto_walkforward"
    results_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(summary.get('equity_curve'), pd.Series) and len(summary['equity_curve']) > 0:
        summary['equity_curve'].to_csv(results_dir / f"{symbol}_equity_curve.csv")
    if isinstance(summary.get('drawdown_curve'), pd.Series) and len(summary['drawdown_curve']) > 0:
        summary['drawdown_curve'].to_csv(results_dir / f"{symbol}_drawdown_curve.csv")

    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Crypto Walk-Forward Backtest')
    parser.add_argument('--symbol', default='BTCUSDT', help='Crypto pair (BTCUSDT, ETHUSDT)')
    parser.add_argument('--all', action='store_true', help='Run all pairs')
    args = parser.parse_args()

    ALL_PAIRS = ['BTCUSDT', 'ETHUSDT']

    if args.all:
        results = {}
        for symbol in ALL_PAIRS:
            print(f"\n{'#'*70}")
            print(f"# RUNNING: {symbol}")
            print(f"{'#'*70}")
            try:
                results[symbol] = run_single_pair(symbol)
            except Exception as e:
                logger.error(f"Failed for {symbol}: {e}")
                import traceback
                traceback.print_exc()

        print(f"\n{'='*70}")
        print(f"CRYPTO WALK-FORWARD SUMMARY")
        print(f"{'='*70}")
        for sym, res in results.items():
            status = "VIABLE" if res['win_rate'] >= 51.5 and res['profit_factor'] >= 1.05 else "NOT VIABLE"
            print(f"  {sym}: Sharpe={res['sharpe_ratio']:.2f}, PF={res['profit_factor']:.2f}, "
                  f"WR={res['win_rate']:.1f}%, Trades={res['total_trades']}, "
                  f"Return={res['total_return_pct']:+.1f}% [{status}]")
    else:
        run_single_pair(args.symbol)


if __name__ == '__main__':
    main()
