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

    def create_labels(self, df: pd.DataFrame, horizon: int = 5, threshold: float = 0.003) -> pd.Series:
        """
        Create labels based on future returns
        1 = bullish (price goes up > threshold)
        0 = bearish/neutral
        """
        future_returns = df['close'].shift(-horizon) / df['close'] - 1
        labels = (future_returns > threshold).astype(int)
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

        # Create labels
        labels = self.create_labels(df_h1)

        # Align data
        valid_idx = ~(features_df.isna().any(axis=1) | labels.isna())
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

        # Train models
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

        models = {}
        results = {}

        # XGBoost
        logger.info("Training XGBoost...")
        xgb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0
        )
        xgb.fit(X_train, y_train)
        xgb_acc = xgb.score(X_test, y_test)
        models['xgb'] = xgb
        results['xgb_acc'] = xgb_acc
        logger.info(f"  XGBoost: {xgb_acc:.4f}")

        # LightGBM
        logger.info("Training LightGBM...")
        lgb = LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        lgb.fit(X_train, y_train)
        lgb_acc = lgb.score(X_test, y_test)
        models['lgb'] = lgb
        results['lgb_acc'] = lgb_acc
        logger.info(f"  LightGBM: {lgb_acc:.4f}")

        # Random Forest
        logger.info("Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=20,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        rf_acc = rf.score(X_test, y_test)
        models['rf'] = rf
        results['rf_acc'] = rf_acc
        logger.info(f"  Random Forest: {rf_acc:.4f}")

        # Gradient Boosting
        logger.info("Training Gradient Boosting...")
        gb = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42
        )
        gb.fit(X_train, y_train)
        gb_acc = gb.score(X_test, y_test)
        models['gb'] = gb
        results['gb_acc'] = gb_acc
        logger.info(f"  Gradient Boosting: {gb_acc:.4f}")

        # Ensemble predictions
        pred_xgb = xgb.predict_proba(X_test)[:, 1]
        pred_lgb = lgb.predict_proba(X_test)[:, 1]
        pred_rf = rf.predict_proba(X_test)[:, 1]
        pred_gb = gb.predict_proba(X_test)[:, 1]

        # Weighted ensemble
        accuracies = np.array([xgb_acc, lgb_acc, rf_acc, gb_acc])
        weights = accuracies / accuracies.sum()

        ensemble_proba = (
            weights[0] * pred_xgb +
            weights[1] * pred_lgb +
            weights[2] * pred_rf +
            weights[3] * pred_gb
        )
        ensemble_pred = (ensemble_proba > 0.5).astype(int)
        ensemble_acc = (ensemble_pred == y_test).mean()
        results['ensemble_acc'] = ensemble_acc
        logger.info(f"  Ensemble: {ensemble_acc:.4f}")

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
                    'acc': conf_acc,
                    'coverage': coverage
                }

        # Save models
        symbol_dir = self.models_dir / symbol.lower()
        symbol_dir.mkdir(parents=True, exist_ok=True)

        for name, model in models.items():
            joblib.dump(model, symbol_dir / f'{symbol.lower()}_{name}.joblib')

        # Save metadata
        metadata = {
            'symbol': symbol,
            'n_samples': len(X),
            'n_features': len(top_features),
            'features': top_features,
            'xgb_acc': float(xgb_acc),
            'lgb_acc': float(lgb_acc),
            'rf_acc': float(rf_acc),
            'gb_acc': float(gb_acc),
            'ensemble_acc': float(ensemble_acc),
            'weights': weights.tolist(),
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
        print(f"\n{'Symbol':<12} {'XGB':<10} {'LGB':<10} {'RF':<10} {'GB':<10} {'Ensemble':<10}")
        print("-"*62)

        ensemble_accs = []
        for symbol, results in all_results.items():
            if results:
                print(f"{symbol:<12} {results['xgb_acc']*100:<10.2f} {results['lgb_acc']*100:<10.2f} "
                      f"{results['rf_acc']*100:<10.2f} {results['gb_acc']*100:<10.2f} "
                      f"{results['ensemble_acc']*100:<10.2f}")
                ensemble_accs.append(results['ensemble_acc'])

        if ensemble_accs:
            avg_acc = np.mean(ensemble_accs)
            print("-"*62)
            print(f"{'AVERAGE':<52} {avg_acc*100:<10.2f}")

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
