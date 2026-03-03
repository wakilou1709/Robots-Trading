"""
Gold Backtest Runner
====================
Loads trained gold models and runs a realistic P&L backtest
with XAUUSD costs (3.0 pip spread, $10 commission, 1.5 pip slippage).

Usage:
    cd ML
    python -m backtesting.run_gold_backtest
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib
import json
import logging
from pathlib import Path
from datetime import datetime

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / '.env')
except ImportError:
    pass  # dotenv not installed, rely on OS environment

# Setup paths
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "smart_ai" / "markets" / "gold"))

from backtesting.backtest_engine import BacktestEngine, BacktestConfig, print_results
from smart_ai.markets.gold.gold_feature_engine import GoldFeatureEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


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


def load_models(model_path: Path):
    """Load trained models, scaler, regime model, meta-model, stacking, and metadata."""
    models = {
        'xgboost': joblib.load(model_path / 'gold_xgboost.joblib'),
        'lightgbm': joblib.load(model_path / 'gold_lightgbm.joblib'),
        'random_forest': joblib.load(model_path / 'gold_random_forest.joblib'),
        'gradient_boosting': joblib.load(model_path / 'gold_gradient_boosting.joblib'),
    }
    scaler = joblib.load(model_path / 'gold_scaler.joblib')

    # Load regime model if available
    regime_model = None
    regime_scaler = None
    regime_path = model_path / 'gold_regime.joblib'
    regime_scaler_path = model_path / 'gold_regime_scaler.joblib'
    if regime_path.exists() and regime_scaler_path.exists():
        regime_model = joblib.load(regime_path)
        regime_scaler = joblib.load(regime_scaler_path)
        logger.info("Loaded regime classifier")
    else:
        logger.warning("Regime model not found — regime features will default to 1 (RANGING)")

    # Load meta-model if available
    meta_model = None
    meta_info = None
    meta_path = model_path / 'gold_meta_model.joblib'
    meta_info_path = model_path / 'gold_meta_info.json'
    if meta_path.exists() and meta_info_path.exists():
        meta_model = joblib.load(meta_path)
        with open(meta_info_path, 'r') as f:
            meta_info = json.load(f)
        logger.info(f"Loaded meta-model (acc={meta_info['accuracy']:.4f}, "
                   f"threshold={meta_info['threshold']:.0%})")
    else:
        logger.warning("Meta-model not found — meta-filtering disabled")

    # Load stacking meta-learner if available
    stacking_meta = None
    stacking_path = model_path / 'gold_stacking_meta.joblib'
    if stacking_path.exists():
        stacking_meta = joblib.load(stacking_path)
        logger.info("Loaded stacking meta-learner")
    else:
        logger.warning("Stacking model not found — using weighted average ensemble")

    with open(model_path / 'gold_metadata.json', 'r') as f:
        metadata = json.load(f)

    selected_features = metadata['training_results']['selected_features']
    ensemble_weights = np.array(metadata['ensemble_weights'])

    logger.info(f"Loaded 4 models + scaler, {len(selected_features)} features")
    return (models, scaler, selected_features, ensemble_weights, metadata,
            regime_model, regime_scaler, meta_model, meta_info, stacking_meta)


def generate_signals(df: pd.DataFrame, models: dict, scaler,
                     selected_features: list, ensemble_weights: np.ndarray,
                     confidence_threshold: float = 0.55,
                     regime_model=None, regime_scaler=None,
                     meta_model=None, meta_info=None, stacking_meta=None,
                     meta_threshold: float = 0.60) -> pd.DataFrame:
    """
    Generate trading signals from the ensemble for the entire DataFrame.

    Returns DataFrame with columns: direction, quality, regime
        direction: 2=BUY, 0=SELL, 1=HOLD
        quality: 0-100 (mapped from confidence)
        regime: 0=TRENDING, 1=RANGING, 2=VOLATILE
    """
    logger.info("Generating features (training mode for vectorized data)...")
    # Load FRED API key from config or environment
    fred_key = None
    config_path = BASE_DIR / "smart_ai" / "config" / "api_keys.yaml"
    if config_path.exists():
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                fred_key = config.get('fred_api_key')
        except Exception:
            pass
    if not fred_key:
        fred_key = os.environ.get('FRED_API_KEY')
        if fred_key and fred_key == 'your_fred_api_key_here':
            fred_key = None
    if fred_key:
        logger.info("FRED API key found — macro features will use real data")
    else:
        logger.warning("No FRED API key — macro features will be neutral (0.0)")
    feature_engine = GoldFeatureEngine(fred_api_key=fred_key)
    features, _ = feature_engine.generate_all_features(df, mode='training')

    # Select and clean features
    missing = [f for f in selected_features if f not in features.columns]
    if missing:
        logger.warning(f"Missing {len(missing)} features, filling with 0: {missing[:5]}")
        for f in missing:
            features[f] = 0.0

    X = features[selected_features].copy()
    X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    # Scale
    X_scaled = scaler.transform(X.values)

    # Predict with each model
    probas = {}
    for name, model in models.items():
        probas[name] = model.predict_proba(X_scaled)

    # Ensemble: stacking if available, else weighted average
    if stacking_meta is not None:
        stack_X = np.column_stack([
            probas[n][:, 1] for n in
            ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
        ])
        ensemble_proba_col1 = stacking_meta.predict_proba(stack_X)[:, 1]
        ensemble_proba = np.column_stack([1 - ensemble_proba_col1, ensemble_proba_col1])
        logger.info("Using stacking ensemble")
    else:
        ensemble_proba = (
            ensemble_weights[0] * probas['xgboost'] +
            ensemble_weights[1] * probas['lightgbm'] +
            ensemble_weights[2] * probas['random_forest'] +
            ensemble_weights[3] * probas['gradient_boosting']
        )

    bullish_prob = ensemble_proba[:, 1]
    confidence = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])

    # Build per-model proba columns (matching training meta-features)
    model_names_ordered = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
    model_proba_cols = np.column_stack([
        probas[n][:, 1] for n in model_names_ordered
    ])
    model_dirs = (model_proba_cols > 0.5).astype(int)
    agreement = np.maximum(model_dirs.sum(axis=1), (1 - model_dirs).sum(axis=1))

    # Map to signals
    direction = np.ones(len(X), dtype=int)  # default HOLD=1
    quality = np.zeros(len(X), dtype=int)

    # Predict regime
    if regime_model is not None and regime_scaler is not None:
        X_regime_scaled = regime_scaler.transform(X.values)
        regime = regime_model.predict(X_regime_scaled).astype(int)
        regime_counts = pd.Series(regime).value_counts().sort_index()
        labels_map = {0: 'TRENDING', 1: 'RANGING', 2: 'VOLATILE'}
        for r, count in regime_counts.items():
            pct = count / len(regime) * 100
            logger.info(f"  Regime {labels_map.get(r, r)}: {count} ({pct:.1f}%)")
    else:
        regime = np.ones(len(X), dtype=int)  # Default: RANGING

    # Only trade when confidence >= threshold
    buy_mask = (bullish_prob > 0.5) & (confidence >= confidence_threshold)
    sell_mask = (bullish_prob <= 0.5) & (confidence >= confidence_threshold)

    direction[buy_mask] = 2   # BUY
    direction[sell_mask] = 0  # SELL

    # --- Trend filter: suppress counter-trend signals using golden_cross ---
    if 'golden_cross' in features.columns:
        golden_cross = features['golden_cross'].reindex(X.index).fillna(0).values
        # Bullish structure (SMA50 > SMA200): suppress SELL
        sell_in_bull = (direction == 0) & (golden_cross == 1)
        # Bearish structure (SMA50 < SMA200): suppress BUY
        buy_in_bear = (direction == 2) & (golden_cross == 0)

        n_suppressed = sell_in_bull.sum() + buy_in_bear.sum()
        direction[sell_in_bull] = 1  # HOLD
        direction[buy_in_bear] = 1  # HOLD

        logger.info(f"Trend filter: suppressed {int(n_suppressed)} counter-trend signals "
                    f"({int(sell_in_bull.sum())} sells in bull, {int(buy_in_bear.sum())} buys in bear)")
    else:
        logger.warning("golden_cross feature not found — trend filter skipped")

    # Meta-filter: remove signals where meta-model predicts primary will be wrong
    if meta_model is not None:
        meta_X = np.column_stack([X_scaled, confidence, model_proba_cols, agreement])
        meta_proba = meta_model.predict_proba(meta_X)[:, 1]
        active_before = (direction != 1).sum()

        # Tier 1: high confidence (>= 0.60) bypasses meta-filter entirely
        high_conf = confidence >= 0.60
        # Tier 2: medium confidence — apply meta-filter
        meta_reject = (meta_proba < meta_threshold) & (direction != 1) & (~high_conf)
        direction[meta_reject] = 1  # HOLD

        n_tier1 = ((direction != 1) & high_conf).sum()
        n_tier2 = ((direction != 1) & ~high_conf).sum()
        n_removed = meta_reject.sum()
        logger.info(f"Meta-filter: removed {int(n_removed)} signals "
                   f"(tier1={int(n_tier1)} bypass, tier2={int(n_tier2)} filtered, "
                   f"threshold={meta_threshold:.0%}, "
                   f"active {int(active_before)}→{int((direction != 1).sum())})")

    # Map confidence to quality (50-100 scale for BacktestEngine filter)
    # confidence_threshold maps to quality=50, confidence=1.0 maps to quality=100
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

    n_buy_final = (direction == 2).sum()
    n_sell_final = (direction == 0).sum()
    n_hold_final = (direction == 1).sum()
    logger.info(f"Final signals: {n_buy_final} BUY, {n_sell_final} SELL, {n_hold_final} HOLD "
                f"(threshold={confidence_threshold:.0%})")

    return signals


def run_backtest(confidence_threshold: float = 0.55,
                 meta_threshold_override: float = None):
    """Run the full gold backtest pipeline."""
    print("\n" + "=" * 70)
    print("GOLD SYSTEM - REALISTIC P&L BACKTEST")
    print("=" * 70)

    # 1. Load data
    print("\n[1/4] Loading XAUUSD data from MT5...")
    df = load_gold_data_mt5(50000)
    print(f"  Data: {len(df)} bars, {df.index[0]} to {df.index[-1]}")
    print(f"  Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")

    # 2. Load models
    print("\n[2/4] Loading trained models...")
    model_path = BASE_DIR / "saved_models" / "gold_pro"
    (models, scaler, selected_features, ensemble_weights, metadata,
     regime_model, regime_scaler, meta_model, meta_info, stacking_meta) = load_models(model_path)

    # Use meta-model recommended threshold if available, can be overridden by CLI
    if meta_threshold_override is not None:
        meta_threshold = meta_threshold_override
    elif meta_info and 'threshold' in meta_info:
        meta_threshold = meta_info['threshold']
    else:
        meta_threshold = 0.52

    holdout_acc = metadata['training_results'].get('holdout_accuracy', 0)
    wf_acc = metadata['training_results'].get('walk_forward_accuracy', 0)
    print(f"  Holdout accuracy: {holdout_acc:.2%}")
    print(f"  Walk-forward accuracy: {wf_acc:.2%}")

    # 3. Use ONLY the holdout portion (last 10%) for backtesting
    #    This is critical: we must NOT backtest on training data
    holdout_frac = 0.10
    holdout_start = int(len(df) * (1 - holdout_frac))

    # We need extra bars before holdout for feature calculation (lookback)
    feature_lookback = 300  # enough for 200-period indicators
    feature_start = max(0, holdout_start - feature_lookback)

    df_for_features = df.iloc[feature_start:]

    print(f"\n[3/4] Generating signals on holdout period (last {holdout_frac:.0%})...")
    print(f"  Holdout: {df.index[holdout_start]} to {df.index[-1]} ({len(df) - holdout_start} bars)")
    print(f"  Feature lookback buffer: {holdout_start - feature_start} bars")

    signals = generate_signals(
        df_for_features, models, scaler,
        selected_features, ensemble_weights,
        confidence_threshold=confidence_threshold,
        regime_model=regime_model,
        regime_scaler=regime_scaler,
        meta_model=meta_model,
        meta_info=meta_info,
        stacking_meta=stacking_meta,
        meta_threshold=meta_threshold
    )

    # Trim signals and data to holdout period only
    holdout_index = df.index[holdout_start:]
    signals = signals.reindex(holdout_index)
    df_backtest = df.loc[holdout_index]

    # Fill any NaN signals with HOLD
    signals = signals.fillna({'direction': 1, 'quality': 0, 'regime': 1}).astype(int)

    n_signals = (signals['direction'] != 1).sum()
    print(f"  Active signals in holdout: {n_signals} / {len(signals)} bars")

    # 4. Run backtest
    print(f"\n[4/4] Running backtest (XAUUSD: spread=3.0, commission=$10, slippage=1.5)...")

    config = BacktestConfig(
        initial_capital=10000.0,
        leverage=100.0,
        risk_per_trade=0.02,       # 2% risk per trade
        max_daily_loss=0.05,       # 5% max daily loss
        default_sl_atr=1.25,      # SL at 1.25x ATR
        default_tp_atr=2.0,       # TP at 2.0x ATR
        max_holding_bars=24,       # 1 day max (12-bar horizon model)
        min_quality_score=50,
        max_positions=1,
        # Trailing stop — activate only after reaching TP level
        trailing_stop_enabled=True,
        trailing_activation_atr=2.0,   # Activate after 2.0 ATR (at TP level)
        trailing_distance_atr=1.0,     # Tight trail once activated
        # Confidence-based sizing
        confidence_sizing_enabled=True,
        kelly_fraction=0.5,
        # Partial TP disabled — cutting winners hurts R:R
        partial_tp_enabled=False,
        # Session management
        session_end_exit_enabled=True,
        session_end_hour=21,
        session_end_min_bars=6,        # Hold at least 6 bars before session exit
        regime_change_exit_enabled=False,  # Disabled — was causing premature exits
        allowed_regimes=[0, 1, 2],  # All regimes — meta-filter handles quality
        # Session filter — London+NY only
        session_filter_enabled=True,
        allowed_hours=list(range(7, 21)),  # 07:00-20:59 UTC
    )

    engine = BacktestEngine(config)
    result = engine.run(df_backtest, signals, symbol='XAUUSD')

    # Print results
    print_results(result)

    # Extra analysis
    print("\n--- GOLD-SPECIFIC ANALYSIS ---")
    print(f"Confidence threshold: {confidence_threshold:.0%}")
    print(f"Backtest period: {df_backtest.index[0].strftime('%Y-%m-%d')} to "
          f"{df_backtest.index[-1].strftime('%Y-%m-%d')}")
    days = (df_backtest.index[-1] - df_backtest.index[0]).days
    print(f"Duration: {days} days (~{days/30:.1f} months)")

    if result.total_trades > 0:
        # Exit reason breakdown
        from collections import Counter
        reasons = Counter(t.exit_reason for t in result.trades)
        print(f"\nExit reasons:")
        for reason, count in reasons.most_common():
            pct = count / result.total_trades * 100
            print(f"  {reason}: {count} ({pct:.1f}%)")

        # Monthly breakdown
        trade_df = pd.DataFrame([{
            'entry': t.entry_time,
            'pnl': t.pnl,
            'type': t.trade_type.value,
            'duration': t.duration_bars
        } for t in result.trades])
        trade_df['month'] = pd.to_datetime(trade_df['entry']).dt.to_period('M')
        monthly = trade_df.groupby('month')['pnl'].agg(['sum', 'count', 'mean'])
        monthly.columns = ['P&L', 'Trades', 'Avg P&L']

        print(f"\nMonthly breakdown:")
        for month, row in monthly.iterrows():
            emoji = "+" if row['P&L'] > 0 else ""
            print(f"  {month}: {emoji}${row['P&L']:.2f} ({int(row['Trades'])} trades, "
                  f"avg ${row['Avg P&L']:.2f})")

    # Save results
    results_dir = BASE_DIR / "results" / "gold_backtest"
    results_dir.mkdir(parents=True, exist_ok=True)

    result.equity_curve.to_csv(results_dir / "equity_curve.csv")
    result.drawdown_curve.to_csv(results_dir / "drawdown_curve.csv")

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
        'duration_bars': t.duration_bars,
        'exit_reason': t.exit_reason
    } for t in result.trades]

    with open(results_dir / "trades.json", 'w') as f:
        json.dump(trades_data, f, indent=2)

    summary = {
        'total_return_pct': result.total_return_pct,
        'sharpe_ratio': result.sharpe_ratio,
        'sortino_ratio': result.sortino_ratio,
        'max_drawdown': result.max_drawdown,
        'win_rate': result.win_rate,
        'profit_factor': result.profit_factor,
        'total_trades': result.total_trades,
        'expectancy': result.expectancy,
        'confidence_threshold': confidence_threshold,
        'backtest_date': datetime.now().isoformat()
    }

    with open(results_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to: {results_dir}")

    # Verdict
    print("\n" + "=" * 70)
    if result.total_trades == 0:
        print("NO TRADES — confidence threshold too high or no signals in holdout")
    elif result.profit_factor > 1.0 and result.sharpe_ratio > 0.5:
        print(f"VIABLE SYSTEM: PF={result.profit_factor:.2f}, "
              f"Sharpe={result.sharpe_ratio:.2f}, "
              f"WR={result.win_rate:.1f}%")
        print("Next step: Paper trading for 2-4 weeks")
    elif result.profit_factor > 1.0:
        print(f"MARGINAL: Profitable but weak (PF={result.profit_factor:.2f}, "
              f"Sharpe={result.sharpe_ratio:.2f})")
        print("Consider: Higher confidence threshold or model retraining")
    else:
        print(f"NOT VIABLE: PF={result.profit_factor:.2f}, "
              f"Sharpe={result.sharpe_ratio:.2f}")
        print("System loses money after costs. Needs fundamental improvement.")
    print("=" * 70)

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Gold System Backtest")
    parser.add_argument('--threshold', type=float, default=0.55,
                        help='Confidence threshold (default: 0.55)')
    parser.add_argument('--meta-threshold', type=float, default=None,
                        help='Meta-model threshold (default: use model recommendation)')
    args = parser.parse_args()

    run_backtest(confidence_threshold=args.threshold,
                 meta_threshold_override=args.meta_threshold)
