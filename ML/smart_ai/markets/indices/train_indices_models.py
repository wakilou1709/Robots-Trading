"""
Indices Model Training Script
Multi-timeframe training for US500, US100, US30, DE40, UK100
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import warnings
import joblib

warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project path - go up 5 levels: indices -> markets -> smart_ai -> ML -> Robot trading MT5
project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from indices_feature_engine import IndicesFeatureEngine


class IndicesTrainer:
    """
    Multi-timeframe indices trainer
    Uses H1, H4, D1 for comprehensive analysis
    """

    # Indices symbols
    SYMBOLS = ['US500', 'US100', 'US30', 'DE40', 'UK100']

    # Alternative symbol names for MT5
    SYMBOL_ALIASES = {
        'US500': ['US500', 'SPX500', 'SP500', 'US500.cash'],
        'US100': ['US100', 'NAS100', 'USTEC', 'US100.cash'],
        'US30': ['US30', 'DJ30', 'DOW30', 'US30.cash'],
        'DE40': ['DE40', 'GER40', 'DAX40', 'DE40.cash'],
        'UK100': ['UK100', 'FTSE100', 'UK100.cash']
    }

    def __init__(self, fred_api_key: Optional[str] = None):
        self.fred_api_key = fred_api_key
        self.feature_engine = IndicesFeatureEngine(fred_api_key)
        self.models_dir = project_root / 'ML' / 'saved_models' / 'indices_optimized'
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def load_mt5_data(self, symbol: str, timeframe: str, bars: int = 50000) -> Optional[pd.DataFrame]:
        """Load data from MT5"""
        try:
            import MetaTrader5 as mt5

            if not mt5.initialize():
                logger.warning("MT5 not initialized")
                return None

            # Try symbol aliases
            aliases = self.SYMBOL_ALIASES.get(symbol, [symbol])
            actual_symbol = None

            for alias in aliases:
                if mt5.symbol_info(alias) is not None:
                    actual_symbol = alias
                    break

            if actual_symbol is None:
                logger.warning(f"Symbol {symbol} not found in MT5")
                return None

            # Map timeframe
            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }

            rates = mt5.copy_rates_from_pos(actual_symbol, tf_map[timeframe], 0, bars)

            if rates is None or len(rates) == 0:
                logger.warning(f"No data for {actual_symbol} {timeframe}")
                return None

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)

            # Standardize columns
            df.columns = df.columns.str.lower()
            if 'tick_volume' in df.columns:
                df['volume'] = df['tick_volume']

            logger.info(f"Loaded {len(df)} bars for {actual_symbol} {timeframe}")
            return df

        except Exception as e:
            logger.warning(f"MT5 error: {e}")
            return None

    def generate_synthetic_data(self, symbol: str, bars: int = 50000) -> pd.DataFrame:
        """Generate synthetic indices data"""
        logger.info(f"Generating synthetic data for {symbol}")

        np.random.seed(hash(symbol) % 2**32)

        # Base prices for each index
        base_prices = {
            'US500': 4800,
            'US100': 17000,
            'US30': 38000,
            'DE40': 17500,
            'UK100': 7800
        }

        base_price = base_prices.get(symbol, 5000)

        # Generate returns with realistic properties
        dates = pd.date_range(end=datetime.now(), periods=bars, freq='h')

        # Mean-reverting with trend
        returns = np.random.normal(0.00002, 0.0008, bars)  # Slight upward bias

        # Add some momentum
        for i in range(1, len(returns)):
            returns[i] += 0.1 * returns[i-1]

        # Add regime changes
        regime_changes = np.random.choice(bars, size=20, replace=False)
        for rc in regime_changes:
            returns[rc:rc+50] *= np.random.choice([0.5, 1.5, 2.0])

        # Generate prices
        prices = base_price * np.exp(np.cumsum(returns))

        # Generate OHLCV
        df = pd.DataFrame(index=dates)
        df['close'] = prices

        # Generate high/low with realistic range
        volatility = pd.Series(returns).rolling(20).std().fillna(0.001).values
        df['high'] = df['close'] * (1 + np.abs(np.random.normal(0, 1, bars) * volatility))
        df['low'] = df['close'] * (1 - np.abs(np.random.normal(0, 1, bars) * volatility))
        df['open'] = df['close'].shift(1).fillna(df['close'].iloc[0])

        # Ensure high > low
        df['high'] = df[['high', 'close', 'open']].max(axis=1)
        df['low'] = df[['low', 'close', 'open']].min(axis=1)

        # Volume with session patterns
        hour = dates.hour
        session_volume = np.where((hour >= 14) & (hour < 21), 1.5, 0.7)  # US session higher
        df['volume'] = np.random.lognormal(15, 1, bars) * session_volume

        df['tick_volume'] = df['volume']

        return df

    def create_labels(self, df: pd.DataFrame, horizon: int = 8,
                      tp_atr: float = 2.0, sl_atr: float = 1.5,
                      method: str = 'triple_barrier') -> pd.Series:
        """
        Create labels using triple-barrier method (aligned with WF backtest).
        Falls back to simple threshold if method='simple'.

        1 = bullish (TP hit first, or price up at horizon)
        0 = bearish (SL hit first, or price down at horizon)
        """
        if method == 'simple':
            future_returns = df['close'].shift(-horizon) / df['close'] - 1
            return (future_returns > 0.003).astype(int)

        high = df['high']
        low = df['low']
        close = df['close']

        # ATR(14)
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        labels = pd.Series(index=df.index, dtype=float)

        for i in range(len(df) - horizon):
            entry_price = close.iloc[i]
            if pd.isna(atr.iloc[i]) or atr.iloc[i] <= 0:
                continue

            take_profit = entry_price + tp_atr * atr.iloc[i]
            stop_loss = entry_price - sl_atr * atr.iloc[i]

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

        labels = labels.dropna().astype(int)
        logger.info(f"Triple-barrier labels: {len(labels)} samples, "
                    f"{labels.mean()*100:.1f}% bullish, horizon={horizon}, "
                    f"tp_atr={tp_atr}, sl_atr={sl_atr}")
        return labels

    def train_symbol(self, symbol: str) -> Dict:
        """Train models for a single index"""
        logger.info(f"\n{'='*60}")
        logger.info(f"TRAINING: {symbol}")
        logger.info(f"{'='*60}")

        # Load multi-timeframe data
        df_h1 = self.load_mt5_data(symbol, 'H1')
        df_h4 = self.load_mt5_data(symbol, 'H4')
        df_d1 = self.load_mt5_data(symbol, 'D1')

        # Fallback to synthetic if needed
        if df_h1 is None:
            df_h1 = self.generate_synthetic_data(symbol, 50000)
            df_h4 = self.generate_synthetic_data(symbol, 12500)
            df_d1 = self.generate_synthetic_data(symbol, 2500)
        elif df_h4 is None:
            df_h4 = df_h1.resample('4h').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()
        if df_d1 is None:
            df_d1 = df_h1.resample('D').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()

        # Generate features for H1
        features_df, feature_names = self.feature_engine.generate_all_features(df_h1, symbol)

        # Add higher timeframe features
        df_h1 = self.feature_engine.add_higher_timeframe_features(df_h1, df_h4, df_d1)

        # Add HTF features to features_df
        for col in ['h4_trend', 'h4_rsi', 'd1_trend', 'd1_rsi']:
            if col in df_h1.columns:
                features_df[col] = df_h1[col]
                feature_names.append(col)

        # Create triple-barrier labels (aligned with WF backtest)
        labels = self.create_labels(df_h1, horizon=8, tp_atr=2.0, sl_atr=1.5)

        # Align data - only keep indices present in both features and labels
        common_idx = features_df.index.intersection(labels.index)
        features_df = features_df.loc[common_idx]
        labels = labels.loc[common_idx]

        valid_idx = ~features_df.isna().any(axis=1)
        X = features_df[valid_idx]
        y = labels[valid_idx]

        # Remove last rows (no future data)
        X = X.iloc[:-10]
        y = y.iloc[:-10]

        logger.info(f"Dataset: {len(X)} samples, {X.shape[1]} features")

        # Feature selection
        from sklearn.feature_selection import mutual_info_classif
        mi_scores = mutual_info_classif(X.fillna(0), y, random_state=42)
        mi_df = pd.DataFrame({'feature': X.columns, 'score': mi_scores})
        mi_df = mi_df.sort_values('score', ascending=False)

        # Select top 100 features
        top_features = mi_df.head(100)['feature'].tolist()
        X = X[top_features]

        logger.info(f"Selected {len(top_features)} features")
        logger.info(f"Top 10: {top_features[:10]}")

        # Train/test split (time-based)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # RobustScaler - handles outliers better than StandardScaler
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test), index=X_test.index, columns=X_test.columns
        )

        # Early stopping: internal train/val split (80/20 of training set)
        val_split = int(len(X_train_scaled) * 0.8)
        X_tr = X_train_scaled.iloc[:val_split]
        y_tr = y_train.iloc[:val_split]
        X_va = X_train_scaled.iloc[val_split:]
        y_va = y_train.iloc[val_split:]

        # Train models
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.neural_network import MLPClassifier
        import lightgbm as lgb_module

        models = {}
        results = {}

        # XGBoost - stronger regularisation
        logger.info("Training XGBoost...")
        xgb_model = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.2,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            verbosity=0,
            early_stopping_rounds=50,
            eval_metric='logloss'
        )
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_acc = xgb_model.score(X_test_scaled, y_test)
        models['xgb'] = xgb_model
        results['xgb_acc'] = xgb_acc
        logger.info(f"  XGBoost: {xgb_acc:.4f} (best_iter={xgb_model.best_iteration})")

        # LightGBM - stronger regularisation + early stopping
        logger.info("Training LightGBM...")
        lgb_model = LGBMClassifier(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            verbose=-1
        )
        lgb_model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb_module.early_stopping(50, verbose=False)]
        )
        lgb_acc = lgb_model.score(X_test_scaled, y_test)
        models['lgb'] = lgb_model
        results['lgb_acc'] = lgb_acc
        logger.info(f"  LightGBM: {lgb_acc:.4f} (best_iter={lgb_model.best_iteration_})")

        # Random Forest - stronger regularisation
        logger.info("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=6,
            min_samples_split=15,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        rf_acc = rf_model.score(X_test_scaled, y_test)
        models['rf'] = rf_model
        results['rf_acc'] = rf_acc
        logger.info(f"  Random Forest: {rf_acc:.4f}")

        # Gradient Boosting - stronger regularisation
        logger.info("Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.7,
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)
        gb_acc = gb_model.score(X_test_scaled, y_test)
        models['gb'] = gb_model
        results['gb_acc'] = gb_acc
        logger.info(f"  Gradient Boosting: {gb_acc:.4f}")

        # MLP - 5th model
        logger.info("Training MLP...")
        mlp_model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.15,
            alpha=0.01,
            random_state=42
        )
        mlp_model.fit(X_train_scaled, y_train)
        mlp_acc = mlp_model.score(X_test_scaled, y_test)
        models['mlp'] = mlp_model
        results['mlp_acc'] = mlp_acc
        logger.info(f"  MLP: {mlp_acc:.4f}")

        # Ensemble predictions (5 models)
        pred_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
        pred_lgb = lgb_model.predict_proba(X_test_scaled)[:, 1]
        pred_rf = rf_model.predict_proba(X_test_scaled)[:, 1]
        pred_gb = gb_model.predict_proba(X_test_scaled)[:, 1]
        pred_mlp = mlp_model.predict_proba(X_test_scaled)[:, 1]

        # Weighted ensemble (5 models)
        accuracies = np.array([xgb_acc, lgb_acc, rf_acc, gb_acc, mlp_acc])
        weights = accuracies / accuracies.sum()

        ensemble_proba = (
            weights[0] * pred_xgb +
            weights[1] * pred_lgb +
            weights[2] * pred_rf +
            weights[3] * pred_gb +
            weights[4] * pred_mlp
        )
        ensemble_pred = (ensemble_proba > 0.5).astype(int)
        ensemble_acc = (ensemble_pred == y_test).mean()
        results['ensemble_acc'] = ensemble_acc
        logger.info(f"  Ensemble (5 models): {ensemble_acc:.4f}")

        # Confidence analysis
        logger.info("\nConfidence Analysis:")
        confidence_results = {}
        for threshold in [0.55, 0.60, 0.65, 0.70, 0.75]:
            mask = ensemble_proba >= threshold
            if mask.sum() > 0:
                conf_acc = (ensemble_pred[mask] == y_test.values[mask]).mean()
                coverage = mask.mean()
                logger.info(f"  >= {int(threshold*100)}%: Acc={conf_acc*100:.2f}%, Coverage={coverage*100:.1f}%")
                confidence_results[f"{int(threshold*100)}%"] = {
                    'acc': float(conf_acc),
                    'coverage': float(coverage)
                }

        # Save models + scaler
        symbol_dir = self.models_dir / symbol.lower()
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for name, model in models.items():
            joblib.dump(model, symbol_dir / f'{symbol.lower()}_{name}.joblib')

        # Save scaler
        joblib.dump(scaler, symbol_dir / f'{symbol.lower()}_scaler.joblib')

        # Save metadata (updated with new fields)
        metadata = {
            'symbol': symbol,
            'n_samples': len(X),
            'n_features': len(top_features),
            'features': top_features,
            'xgb_acc': float(xgb_acc),
            'lgb_acc': float(lgb_acc),
            'rf_acc': float(rf_acc),
            'gb_acc': float(gb_acc),
            'mlp_acc': float(mlp_acc),
            'ensemble_acc': float(ensemble_acc),
            'weights': weights.tolist(),
            'has_scaler': True,
            'has_mlp': True,
            'label_method': 'triple_barrier',
            'label_horizon': 8,
            'tp_atr': 2.0,
            'sl_atr': 1.5,
            'confidence_analysis': confidence_results,
            'trained_at': datetime.now().isoformat()
        }

        with open(symbol_dir / f'{symbol.lower()}_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Models saved to {symbol_dir}")

        return results

    def train_all(self) -> Dict:
        """Train models for all indices"""
        logger.info("\n" + "="*70)
        logger.info("INDICES OPTIMIZED TRAINING")
        logger.info("="*70)

        all_results = {}

        for symbol in self.SYMBOLS:
            try:
                results = self.train_symbol(symbol)
                all_results[symbol] = results
            except Exception as e:
                logger.error(f"Error training {symbol}: {e}")
                import traceback
                traceback.print_exc()

        # Print summary
        print("\n" + "="*70)
        print("INDICES TRAINING SUMMARY")
        print("="*70)
        print(f"\n{'Symbol':<12} {'XGB':<10} {'LGB':<10} {'RF':<10} {'GB':<10} {'MLP':<10} {'Ensemble':<10}")
        print("-"*72)

        ensemble_accs = []
        for symbol, results in all_results.items():
            if results:
                print(f"{symbol:<12} {results['xgb_acc']*100:<10.2f} {results['lgb_acc']*100:<10.2f} "
                      f"{results['rf_acc']*100:<10.2f} {results['gb_acc']*100:<10.2f} "
                      f"{results.get('mlp_acc', 0)*100:<10.2f} {results['ensemble_acc']*100:<10.2f}")
                ensemble_accs.append(results['ensemble_acc'])

        if ensemble_accs:
            avg_acc = np.mean(ensemble_accs)
            print("-"*72)
            print(f"{'AVERAGE':<62} {avg_acc*100:<10.2f}")

            print("\n" + "="*70)
            if avg_acc >= 0.55:
                print(f"TARGET REACHED: {avg_acc*100:.2f}% >= 55%")
            else:
                print(f"TARGET NOT MET: {avg_acc*100:.2f}% < 55%")
            print("="*70)

        return all_results


def main():
    """Main training function"""
    # Get FRED API key from environment
    fred_api_key = os.environ.get('FRED_API_KEY')

    trainer = IndicesTrainer(fred_api_key)
    results = trainer.train_all()

    return results


if __name__ == '__main__':
    main()
