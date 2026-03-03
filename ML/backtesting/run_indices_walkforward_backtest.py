"""
Indices Walk-Forward Backtest
==============================
Expanding-window walk-forward backtest over US500 (S&P 500 CFD) H1 data.
- Pillar 1: Volatility-adaptive slippage (dynamic costs)
- Pillar 2: Expanding-window walk-forward (12+ OOS folds)
- Pillar 3: Period + regime analysis (2020 COVID, 2022 Bear, etc.)

Usage:
    cd ML
    python -m backtesting.run_indices_walkforward_backtest
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
import json
import logging
import random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import Counter

# Reproducibility: fix all random seeds
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ML imports
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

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
sys.path.insert(0, str(BASE_DIR / "smart_ai" / "markets" / "indices"))

from backtesting.backtest_engine import BacktestEngine, BacktestConfig, BacktestResult, print_results
from smart_ai.markets.indices.indices_feature_engine import IndicesFeatureEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import warnings
warnings.filterwarnings('ignore')


# ============================================================
# Configuration
# ============================================================

@dataclass
class WalkForwardBacktestConfig:
    """Config for expanding-window walk-forward backtest on indices."""
    initial_train_bars: int = 15000   # ~1.7 years
    test_bars: int = 3000             # ~4 months per fold
    step_bars: int = 3000             # Non-overlapping test folds
    purge_bars: int = 168             # 1 week gap
    feature_lookback: int = 300       # Warmup for indicators
    n_features: int = 50              # Reduced: 35 forced + 15 MI to cut overfitting
    confidence_threshold: float = 0.56  # Slightly lower for more signals (87->~150 trades)
    meta_threshold: float = 0.60
    initial_capital: float = 10000.0
    dynamic_slippage: bool = True

    # Label params
    label_horizon: int = 12           # Match gold: 5 bars = noise, 12 = signal
    label_tp_atr: float = 2.0
    label_sl_atr: float = 1.25         # Aligned with default_sl_atr (was 1.5)

    # Backtest config params
    risk_per_trade: float = 0.02
    max_daily_loss: float = 0.05
    default_sl_atr: float = 1.25      # Gold-validated: tighter SL, fewer SL hits
    default_tp_atr: float = 2.0       # Match gold: TP=2.5 hit only 1.9% of trades
    max_holding_bars: int = 24         # Gold-validated: signal stale after 24h (was 48)
    trailing_stop_enabled: bool = True
    trailing_activation_atr: float = 2.0   # Gold-validated: let winners run (was 1.5)
    trailing_distance_atr: float = 1.25    # Trail tighter, match gold
    confidence_sizing_enabled: bool = True
    kelly_fraction: float = 0.5
    session_end_exit_enabled: bool = True
    session_end_hour: int = 21
    session_end_min_bars: int = 6
    session_filter_enabled: bool = True
    allowed_hours: List[int] = field(default_factory=lambda: [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])  # EU+US hours UTC

    # Sliding window: cap training data to recent bars (~3 years)
    max_train_bars: int = 25000

    # Phase 2: Trade frequency limiter
    max_signals_per_day: int = 6  # Max new entries per day (was 4, unblock more trades)


# Macro features forced into every fold (always selected regardless of MI score)
FORCED_MACRO_FEATURES = [
    'vix_level', 'vix_sma_20', 'vix_percentile', 'vix_above_20', 'vix_above_30',
    'dxy_value', 'dxy_sma_20', 'dxy_change_5d',
    'yield_10y', 'yield_2y', 'yield_curve_spread', 'spx_vix_ratio',
]

# Stable technical features (appeared in >70% of folds in stability analysis)
# Forces consistent feature set across folds to reduce noise
FORCED_STABLE_TECHNICAL = [
    'dist_from_ath', 'dist_to_round', 'realized_vol_10', 'realized_vol_20',
    'williams_r_14', 'sma_200_dist', 'stoch_k_21', 'williams_r_21',
    'rsi_14', 'adx_14', 'bb_position_20', 'atr_14_pct',
    'ema_9_21_cross', 'obv_slope_5', 'volume_sma_ratio',
]

# Ichimoku features forced into every fold (stable in gold 11/11 folds)
FORCED_ICHIMOKU_FEATURES = [
    'ichi_tk_dist', 'ichi_tk_cross', 'ichi_price_vs_kumo',
    'ichi_kumo_thickness', 'ichi_chikou_position', 'ichi_future_kumo',
    'ichi_price_kijun_dist', 'ichi_signal_strength',
]

# Historical period definitions for indices analysis
HISTORICAL_PERIODS = {
    '2020 COVID Crash+Recovery': ('2020-03-01', '2020-12-31', 'S&P crash -34% then V-recovery'),
    '2021 Bull Run':             ('2021-01-01', '2021-12-31', 'S&P +27% (strong bull)'),
    '2022 Bear Market':          ('2022-01-01', '2022-12-31', 'S&P -19% (KEY ADVERSE - rate hikes)'),
    '2023 Recovery':             ('2023-01-01', '2023-12-31', 'S&P +24% (AI-driven recovery)'),
    '2024 AI Bull':              ('2024-01-01', '2024-12-31', 'S&P +23% (AI mega-cap bull)'),
    '2025+ Continuation':        ('2025-01-01', '2026-12-31', 'S&P continuation'),
}


# ============================================================
# Data Loading
# ============================================================

def load_indices_data_mt5(symbol: str = 'US500', n_bars: int = 50000) -> Tuple[pd.DataFrame, str]:
    """Load index H1 data from MT5. Tries multiple symbol aliases."""
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

    # Try multiple aliases for the symbol
    aliases = {
        'US500': ['US500', 'SPX500', 'SP500', 'US500.cash', 'US500Cash', '#SP500', 'SPX500m'],
        'US100': ['US100', 'NAS100', 'NDX100', 'US100.cash', '#NAS100'],
        'US30':  ['US30', 'DJ30', 'US30.cash', '#DJ30'],
    }

    symbol_aliases = aliases.get(symbol, [symbol])
    rates = None
    used_symbol = None

    for sym in symbol_aliases:
        for bars in [n_bars, 50000, 20000, 10000]:
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, bars)
            if rates is not None and len(rates) > 0:
                used_symbol = sym
                break
        if used_symbol:
            break

    mt5.shutdown()

    if rates is None:
        raise RuntimeError(f"No {symbol} data from MT5. Tried aliases: {symbol_aliases}")

    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df.set_index('time', inplace=True)
    df.rename(columns={'tick_volume': 'volume'}, inplace=True)

    logger.info(f"Loaded {len(df)} bars of {used_symbol} from MT5")
    return df, used_symbol


# ============================================================
# Label Creation
# ============================================================

def create_labels(df: pd.DataFrame, horizon: int = 5,
                  tp_atr: float = 2.0, sl_atr: float = 1.5) -> pd.Series:
    """
    Create SYMMETRIC triple-barrier labels for indices.

    Unlike long-only labels, this checks both upside and downside barriers
    symmetrically so that label=0 (SELL) represents a genuine short opportunity,
    not just a failed long.

    Barriers:
      - Upside TP:   entry + tp_atr * ATR  → label = 1 (BUY)
      - Downside TP: entry - tp_atr * ATR  → label = 0 (SELL)
      - Timeout: if neither barrier hit within horizon, label = NaN (dropped)
        unless the move exceeds 0.5 * ATR (minimum signal threshold).
    """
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
        current_atr = atr.iloc[i]

        if pd.isna(current_atr) or current_atr <= 0:
            continue

        # Symmetric barriers: same ATR multiple for both directions
        upside_tp = entry_price + tp_atr * current_atr
        downside_tp = entry_price - tp_atr * current_atr

        future_highs = high.iloc[i+1:i+horizon+1]
        future_lows = low.iloc[i+1:i+horizon+1]
        future_close = close.iloc[min(i+horizon, len(df)-1)]

        up_hit = (future_highs >= upside_tp).any()
        down_hit = (future_lows <= downside_tp).any()

        if up_hit and not down_hit:
            labels.iloc[i] = 1  # BUY: upside barrier hit
        elif down_hit and not up_hit:
            labels.iloc[i] = 0  # SELL: downside barrier hit
        elif up_hit and down_hit:
            # Both hit — whichever was hit first wins
            up_idx = future_highs[future_highs >= upside_tp].index[0]
            down_idx = future_lows[future_lows <= downside_tp].index[0]
            labels.iloc[i] = 1 if up_idx < down_idx else 0
        else:
            # Timeout: only label if the move is meaningful (> 0.5 ATR)
            move = future_close - entry_price
            if abs(move) > 0.5 * current_atr:
                labels.iloc[i] = 1 if move > 0 else 0
            # else: NaN — dropped, avoids injecting noise

    return labels.dropna().astype(int)


# ============================================================
# Signal Generation (per fold)
# ============================================================

def generate_signals_for_fold(
    test_df: pd.DataFrame,
    models: dict,
    scaler: RobustScaler,
    selected_features: list,
    ensemble_weights: np.ndarray,
    feature_engine: IndicesFeatureEngine,
    confidence_threshold: float = 0.58,
    meta_model=None,
    meta_threshold: float = 0.60,
    stacking_meta=None,
    regime_model=None,
    regime_scaler=None,
    calibrator=None,
    symbol: str = 'US500',
    max_signals_per_day: int = 0,
) -> pd.DataFrame:
    """Generate trading signals for a test fold."""
    # Generate features (mode='training' to get macro data via yfinance)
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
        # Add MLP if present
        if 'mlp' in probas:
            stack_X = np.column_stack([stack_X, probas['mlp'][:, 1]])
        ensemble_proba_col1 = stacking_meta.predict_proba(stack_X)[:, 1]
        ensemble_proba = np.column_stack([1 - ensemble_proba_col1, ensemble_proba_col1])
    else:
        # Weighted average of all models
        ensemble_proba = np.zeros((len(X), 2))
        for i, name in enumerate(model_names_base):
            if name in probas:
                ensemble_proba += ensemble_weights[i] * probas[name]
        if 'mlp' in probas and len(ensemble_weights) > 4:
            ensemble_proba += ensemble_weights[4] * probas['mlp']

    # Apply probability calibration if available (Platt scaling via LogisticRegression)
    bullish_prob = ensemble_proba[:, 1]
    if calibrator is not None:
        bullish_prob = calibrator.predict_proba(bullish_prob.reshape(-1, 1))[:, 1]
        ensemble_proba = np.column_stack([1 - bullish_prob, bullish_prob])

    confidence = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])

    # Per-model probas for meta-features
    model_proba_cols = np.column_stack([probas[n][:, 1] for n in model_names_base if n in probas])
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

    # Trend alignment filter: BUY only above SMA200, SELL only below SMA200
    if 'sma_200_dist' in X.columns:
        above_sma200 = features['sma_200_dist'] > 0 if 'sma_200_dist' in features.columns else pd.Series(True, index=X.index)
    elif 'close' in test_df.columns:
        sma200 = test_df['close'].rolling(200, min_periods=50).mean()
        above_sma200 = test_df['close'] > sma200
        above_sma200 = above_sma200.reindex(X.index).fillna(True)
    else:
        above_sma200 = pd.Series(True, index=X.index)
    buy_mask = buy_mask & above_sma200.values
    sell_mask = sell_mask & (~above_sma200).values

    direction[buy_mask] = 2   # BUY
    direction[sell_mask] = 0  # SELL

    # Meta-filter (relaxed for high agreement: 4/5 models agree -> don't reject)
    if meta_model is not None:
        meta_X = np.column_stack([X_scaled, confidence, model_proba_cols, agreement])
        meta_proba = meta_model.predict_proba(meta_X)[:, 1]
        high_conf = confidence >= 0.60
        high_agreement = agreement >= 4
        meta_reject = (meta_proba < meta_threshold) & (direction != 1) & (~high_conf) & (~high_agreement)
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

    # Limit trade frequency: max N new entries per day
    if max_signals_per_day > 0 and hasattr(signals.index, 'date'):
        active_mask = signals['direction'] != 1  # BUY or SELL
        daily_cumcount = active_mask.groupby(signals.index.date).cumsum()
        over_limit = (daily_cumcount > max_signals_per_day) & active_mask
        n_suppressed = over_limit.sum()
        if n_suppressed > 0:
            signals.loc[over_limit, 'direction'] = 1  # Convert excess to HOLD
            signals.loc[over_limit, 'quality'] = 0
            print(f"    Trade frequency limiter: suppressed {n_suppressed} excess signals "
                  f"(max {max_signals_per_day}/day)")

    return signals


# ============================================================
# Expanding-Window Orchestrator
# ============================================================

class ExpandingWindowOrchestrator:
    """Runs expanding-window walk-forward backtest over indices data."""

    def __init__(self, config: WalkForwardBacktestConfig = None, symbol: str = 'US500'):
        self.config = config or WalkForwardBacktestConfig()
        self.symbol = symbol
        self.fold_results: List[Dict[str, Any]] = []
        self.all_trades = []
        self.equity_curves = []
        self.feature_stability: Dict[str, int] = {}  # feature -> fold count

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

        self.feature_engine = IndicesFeatureEngine(fred_api_key=self.fred_key)

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Run the full expanding-window walk-forward backtest."""
        n_total = len(df)
        cfg = self.config
        current_capital = cfg.initial_capital

        print(f"\n{'='*70}")
        print(f"INDICES WALK-FORWARD BACKTEST (Expanding Window) - {self.symbol}")
        print(f"{'='*70}")
        print(f"Total bars: {n_total}")
        print(f"Date range: {df.index[0]} to {df.index[-1]}")
        print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
        print(f"Initial train: {cfg.initial_train_bars} bars, "
              f"Test: {cfg.test_bars} bars, Step: {cfg.step_bars} bars")
        print(f"Dynamic slippage: {'ON' if cfg.dynamic_slippage else 'OFF'}")
        print(f"Confidence threshold: {cfg.confidence_threshold:.0%}")

        # Equity circuit breaker state
        peak_capital = cfg.initial_capital
        base_risk_per_trade = cfg.risk_per_trade  # Save original for recovery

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
            effective_start = max(0, train_end - cfg.max_train_bars)
            print(f"  Train: bars {effective_start}-{train_end} ({df.index[effective_start].strftime('%Y-%m-%d')} to "
                  f"{df.index[train_end-1].strftime('%Y-%m-%d')}, {train_end - effective_start} bars)")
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

                # Equity circuit breaker: adjust risk based on drawdown from peak
                peak_capital = max(peak_capital, current_capital)
                drawdown_from_peak = 1 - (current_capital / peak_capital) if peak_capital > 0 else 0

                if drawdown_from_peak > 0.40:
                    cfg.risk_per_trade = max(0.005, cfg.risk_per_trade * 0.5)  # Floor at 0.5%
                    print(f"  *** EQUITY CIRCUIT BREAKER: DD={drawdown_from_peak:.1%} from peak ${peak_capital:,.0f}")
                    print(f"  *** Entering defensive mode: risk_per_trade={cfg.risk_per_trade:.3f}")
                elif drawdown_from_peak < 0.10:
                    if cfg.risk_per_trade < base_risk_per_trade:
                        cfg.risk_per_trade = base_risk_per_trade  # Restore normal risk
                        print(f"  *** Recovery: DD={drawdown_from_peak:.1%}, restoring risk_per_trade={cfg.risk_per_trade:.3f}")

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

        # Build combined results
        return self._build_summary(df, current_capital)

    def _run_fold(self, df: pd.DataFrame, fold_num: int,
                  train_end: int, test_start: int, test_end: int,
                  current_capital: float) -> Dict[str, Any]:
        """Train models on expanding window and backtest on test window."""
        cfg = self.config

        # === 1. Prepare training data (sliding window cap) ===
        train_start = max(0, train_end - cfg.max_train_bars)
        train_df = df.iloc[train_start:train_end].copy()

        # Generate features on training data (mode='training' for macro yfinance data)
        print(f"  [1/7] Generating features on {len(train_df)} train bars...")
        train_features, _ = self.feature_engine.generate_all_features(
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

        # === 3. Feature selection: forced macro + MI-selected technical ===
        print(f"  [3/7] Feature selection (target {cfg.n_features}: forced macro + MI technical)...")
        fs_start = int(len(train_features) * 0.4)
        X_fs = train_features.iloc[fs_start:]
        y_fs = train_labels.iloc[fs_start:]

        # Always include macro + stable technical + ichimoku features that are present in the data
        forced_present = [f for f in FORCED_MACRO_FEATURES if f in X_fs.columns]
        forced_stable = [f for f in FORCED_STABLE_TECHNICAL if f in X_fs.columns and f not in forced_present]
        forced_ichi = [f for f in FORCED_ICHIMOKU_FEATURES if f in X_fs.columns
                       and f not in forced_present and f not in forced_stable]
        all_forced = forced_present + forced_stable + forced_ichi
        n_forced = len(all_forced)

        # MI selection on remaining (non-forced) features
        technical_cols = [c for c in X_fs.columns if c not in all_forced]
        n_technical = max(cfg.n_features - n_forced, 20)  # At least 20 technical

        mi_scores = mutual_info_classif(
            X_fs[technical_cols].replace([np.inf, -np.inf], 0).fillna(0), y_fs, random_state=42
        )
        importance_df = pd.DataFrame({
            'feature': technical_cols, 'importance': mi_scores
        }).sort_values('importance', ascending=False)
        technical_selected = importance_df.head(n_technical)['feature'].tolist()

        selected_features = all_forced + technical_selected
        print(f"    Forced macro: {len(forced_present)}, forced stable: {len(forced_stable)}, "
              f"forced ichimoku: {len(forced_ichi)}, MI technical: {len(technical_selected)}, "
              f"total: {len(selected_features)}")

        # Track feature stability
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

        # Exponential sample weights: recent data gets ~2.7x more weight
        sample_weights = np.exp(np.linspace(-1, 0, len(X_tr)))

        # === 5. Train 5 models (strong regularization) ===
        print(f"  [4/7] Training 5 models ({len(X_tr)} train, {len(X_va)} val)...")
        models = {}

        # XGBoost (gold-strength regularization)
        xgb_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=4, learning_rate=0.03,
            subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
            gamma=0.2, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, eval_metric='logloss'
        )
        xgb_model.fit(X_tr, y_tr, sample_weight=sample_weights, eval_set=[(X_va, y_va)], verbose=False)
        models['xgboost'] = xgb_model

        # LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.03,
            num_leaves=31, subsample=0.7, colsample_bytree=0.7,
            min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0,
            random_state=42, n_jobs=-1, verbose=-1
        )
        lgb_model.fit(
            X_tr, y_tr, sample_weight=sample_weights, eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        models['lightgbm'] = lgb_model

        # Random Forest
        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_split=15,
            min_samples_leaf=10, max_features='sqrt',
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_tr, y_tr, sample_weight=sample_weights)
        models['random_forest'] = rf_model

        # Gradient Boosting
        gb_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.03,
            subsample=0.7, min_samples_split=15, min_samples_leaf=10,
            random_state=42
        )
        gb_model.fit(X_tr, y_tr, sample_weight=sample_weights)
        models['gradient_boosting'] = gb_model

        # MLP (5th model)
        mlp_model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            alpha=0.01,
            learning_rate='adaptive',
            random_state=42,
        )
        mlp_model.fit(X_tr, y_tr)
        models['mlp'] = mlp_model

        # Ensemble weights (by validation accuracy)
        val_accs = {}
        for name, model in models.items():
            pred = model.predict(X_va)
            val_accs[name] = accuracy_score(y_va, pred)
            print(f"    {name}: val_acc={val_accs[name]:.4f}")

        model_names_all = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting', 'mlp']
        weights = np.array([val_accs[n] for n in model_names_all])
        weights = weights / weights.sum()

        avg_val_acc = np.mean([val_accs[n] for n in model_names_all])
        fold_confidence_threshold = cfg.confidence_threshold  # default 0.58
        print(f"    Avg model quality: {avg_val_acc:.3f} (threshold={fold_confidence_threshold:.3f})")

        # === 5b. Train stacking meta-learner on first 60% of val, eval on last 40% ===
        val_probas = np.column_stack([
            models[n].predict_proba(X_va)[:, 1]
            for n in model_names_all
        ])
        stack_split = int(len(val_probas) * 0.6)
        stacking_meta = LogisticRegression(C=1.0, penalty='l2', max_iter=1000)
        stacking_meta.fit(val_probas[:stack_split], y_va[:stack_split])
        stack_acc = stacking_meta.score(val_probas[stack_split:], y_va[stack_split:])
        print(f"    stacking: val_acc={stack_acc:.4f}")

        # === 5c. Probability calibration (Platt scaling — more robust than isotonic on small samples) ===
        print(f"  [5/7] Calibrating probabilities...")
        val_ensemble_proba = stacking_meta.predict_proba(val_probas)[:, 1]

        # Use logistic regression (Platt scaling) instead of isotonic to avoid
        # overfitting on small validation samples
        cal_split = int(len(val_ensemble_proba) * 0.7)
        calibrator = LogisticRegression(C=1.0, max_iter=1000)
        calibrator.fit(val_ensemble_proba[:cal_split].reshape(-1, 1), y_va[:cal_split])

        # Verify calibration on held-out portion
        if cal_split < len(val_ensemble_proba):
            cal_test_probs = calibrator.predict_proba(val_ensemble_proba[cal_split:].reshape(-1, 1))[:, 1]
            cal_test_acc = accuracy_score(y_va[cal_split:], (cal_test_probs > 0.5).astype(int))
            print(f"    calibration test acc: {cal_test_acc:.4f}")

        # === 5d. Train meta-model (predict if primary is correct) ===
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
        if all(c in train_df.columns for c in ['high', 'low', 'close']):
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
            confidence_threshold=fold_confidence_threshold,
            meta_model=meta_model,
            meta_threshold=cfg.meta_threshold,
            stacking_meta=stacking_meta,
            regime_model=regime_model,
            regime_scaler=regime_scaler,
            calibrator=calibrator,
            symbol=self.symbol,
            max_signals_per_day=cfg.max_signals_per_day,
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
            regime_change_exit_enabled=False,  # Gold doesn't use it; causes premature exits
            allowed_regimes=[0, 1, 2],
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

    def _log_feature_stability(self, total_folds: int):
        """Log feature stability across folds."""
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
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep='last')]
            combined_equity = combined_equity.sort_index()

            # Resample to daily for correct Sharpe/Sortino calculation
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

            trade_pnls = [t.pnl for t in period_trades]
            if len(trade_pnls) > 1 and np.std(trade_pnls) > 0:
                period_sharpe = np.mean(trade_pnls) / np.std(trade_pnls) * np.sqrt(252 / 24)
            else:
                period_sharpe = 0

            stats = {
                'trades': n, 'wins': wins, 'losses': losses,
                'win_rate': wr, 'pnl': total_pnl, 'profit_factor': pf,
                'sharpe': period_sharpe, 'description': description,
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
        """Special test: how did the system perform during 2022 bear market?"""
        trades = summary['all_trades']
        if not trades:
            return

        start_2022 = pd.Timestamp('2022-01-01')
        end_2022 = pd.Timestamp('2022-12-31')

        trades_2022 = [t for t in trades if start_2022 <= t.entry_time <= end_2022]

        print(f"\n{'='*70}")
        print("*** KEY ADVERSE TEST: 2022 Bear Market ***")
        print("S&P 500 dropped ~19% during aggressive Fed tightening.")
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

        trade_pnls = [t.pnl for t in trades_2022]
        cumulative = np.cumsum(trade_pnls)
        peak = np.maximum.accumulate(cumulative)
        dd_abs = peak - cumulative
        max_dd_abs = dd_abs.max() if len(dd_abs) > 0 else 0
        capital_at_2022_start = self.config.initial_capital + sum(
            t.pnl for t in trades if t.entry_time < start_2022
        )
        max_dd_pct = (max_dd_abs / capital_at_2022_start * 100) if capital_at_2022_start > 0 else 0

        print(f"  Trades: {n}")
        print(f"  Win Rate: {wr:.1f}%")
        print(f"  Profit Factor: {pf:.2f}")
        print(f"  Total P&L: ${total_pnl:+.2f}")
        print(f"  Max Drawdown: ${max_dd_abs:.2f} ({max_dd_pct:.1f}%)")

        passed = pf > 0.8 and max_dd_pct < 20
        verdict = "PASSED" if passed else "FAILED"
        print(f"\n  Verdict: {verdict}")
        if passed:
            print("  System survived 2022 bear market adversity.")
        else:
            if pf <= 0.8:
                print(f"  PF={pf:.2f} < 0.8 threshold")
            if max_dd_pct >= 20:
                print(f"  DD={max_dd_pct:.1f}% >= 20% threshold")

    def print_summary(self, summary: Dict[str, Any]):
        """Print comprehensive walk-forward backtest summary."""
        print(f"\n{'='*70}")
        print(f"WALK-FORWARD BACKTEST - OVERALL RESULTS ({self.symbol})")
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
    """Run the full indices walk-forward backtest."""
    import argparse
    parser = argparse.ArgumentParser(description="Indices Walk-Forward Backtest")
    parser.add_argument('--symbol', type=str, default='US500',
                        help='Index symbol (default: US500)')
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
    config = WalkForwardBacktestConfig(
        initial_train_bars=args.initial_train,
        test_bars=args.test_bars,
        step_bars=args.test_bars,
        confidence_threshold=args.threshold,
        dynamic_slippage=not args.no_dynamic_slippage,
    )

    # Load data
    print(f"\n[0/3] Loading {args.symbol} data from MT5...")
    df, used_symbol = load_indices_data_mt5(args.symbol, args.bars)
    print(f"  Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    print(f"  Symbol: {used_symbol}")
    print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    # Run walk-forward backtest
    orchestrator = ExpandingWindowOrchestrator(config, symbol=args.symbol)
    summary = orchestrator.run(df)

    # Print summary
    orchestrator.print_summary(summary)

    # Period analysis
    orchestrator.analyze_periods(summary)

    # Regime analysis
    orchestrator.analyze_regimes(summary, df)

    # 2022 adversity test
    orchestrator.analyze_2022_adversity(summary)

    # Save results
    results_dir = BASE_DIR / "results" / "indices_walkforward"
    save_results(summary, results_dir)

    return summary


if __name__ == "__main__":
    main()
