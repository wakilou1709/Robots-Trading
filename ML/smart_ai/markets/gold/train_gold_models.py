"""
Gold Model Trainer - Professional Gold Trading System
Uses institutional techniques for XAUUSD trading
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML imports
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import mutual_info_classif
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
import joblib

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

try:
    from gold_feature_engine import GoldFeatureEngine
    from gold_collectors import GoldMacroCollector, GoldSilverRatioCollector, GoldSessionCollector, GoldSeasonalCollector
except ImportError:
    from .gold_feature_engine import GoldFeatureEngine
    from .gold_collectors import GoldMacroCollector, GoldSilverRatioCollector, GoldSessionCollector, GoldSeasonalCollector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class GoldModelTrainer:
    """
    Professional Gold Model Trainer

    Implements institutional gold trading techniques:
    - Multi-timeframe analysis
    - Macro-driven features (DXY, yields, inflation)
    - Session-specific patterns (London Fix, COMEX)
    - Seasonal patterns (Chinese NY, Diwali)
    - Ensemble of XGBoost, LightGBM, Random Forest
    """

    def __init__(self,
                 symbol: str = "XAUUSD",
                 timeframe: str = "H1",
                 lookback_bars: int = 100000,
                 fred_api_key: Optional[str] = None):
        """
        Initialize Gold Trainer

        Args:
            symbol: Trading symbol (XAUUSD or GOLD)
            timeframe: Timeframe for analysis
            lookback_bars: Number of bars to load
            fred_api_key: FRED API key for macro data
        """
        self.symbol = symbol
        self.timeframe = timeframe
        self.lookback_bars = lookback_bars
        self.fred_api_key = fred_api_key

        # Initialize components
        self.feature_engine = GoldFeatureEngine(fred_api_key=fred_api_key)

        # Initialize collectors (already initialized in feature_engine)
        self.collectors = {
            'session': GoldSessionCollector(),
            'seasonal': GoldSeasonalCollector()
        }

        if fred_api_key:
            self.collectors['macro'] = GoldMacroCollector(fred_api_key=fred_api_key)

        # Model storage
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.training_results = {}

        # Paths
        self.base_path = Path(__file__).parent.parent.parent.parent
        self.model_save_path = self.base_path / "saved_models" / "gold_pro"
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Gold Trainer initialized for {symbol} {timeframe}")

    def load_data_from_mt5(self) -> pd.DataFrame:
        """Load OHLCV data from MT5"""
        try:
            import MetaTrader5 as mt5

            if not mt5.initialize():
                raise RuntimeError(f"MT5 initialization failed: {mt5.last_error()}")

            # Map timeframe string to MT5 constant
            tf_map = {
                'M1': mt5.TIMEFRAME_M1,
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }

            tf = tf_map.get(self.timeframe, mt5.TIMEFRAME_H1)

            # Try different gold symbols
            symbols_to_try = [self.symbol, "XAUUSD", "GOLD", "XAUUSD.a", "GOLD.a"]
            rates = None
            used_symbol = None

            for sym in symbols_to_try:
                rates = mt5.copy_rates_from_pos(sym, tf, 0, self.lookback_bars)
                if rates is not None and len(rates) > 0:
                    used_symbol = sym
                    break

            if rates is None:
                mt5.shutdown()
                logger.warning("No gold data available from MT5, using synthetic data")
                return self._generate_synthetic_gold_data()

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            # Keep lowercase column names for feature engine compatibility
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)
            # Ensure required columns exist
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            for col in required_cols:
                if col not in df.columns:
                    logger.warning(f"Missing column: {col}")

            mt5.shutdown()
            logger.info(f"Loaded {len(df)} bars for {used_symbol} from MT5")
            return df

        except ImportError:
            logger.warning("MT5 not available, generating synthetic data for testing")
            return self._generate_synthetic_gold_data()

    def _generate_synthetic_gold_data(self) -> pd.DataFrame:
        """Generate synthetic gold data for testing"""
        np.random.seed(42)
        n_bars = self.lookback_bars

        # Realistic gold price starting point
        start_price = 1950.0

        # Generate returns with gold-like characteristics
        # Gold tends to have:
        # - Lower volatility than crypto but higher than forex
        # - Mean reversion tendencies around round numbers
        # - Correlation with risk-off events

        daily_vol = 0.012  # ~1.2% daily volatility for gold
        hourly_vol = daily_vol / np.sqrt(24)

        returns = np.random.normal(0, hourly_vol, n_bars)

        # Add some momentum
        for i in range(1, len(returns)):
            returns[i] += 0.1 * returns[i-1]

        # Generate prices
        prices = start_price * np.exp(np.cumsum(returns))

        # Add mean reversion around round numbers
        round_levels = [1800, 1850, 1900, 1950, 2000, 2050, 2100]
        for level in round_levels:
            mask = (prices > level - 20) & (prices < level + 20)
            attraction = (level - prices[mask]) * 0.001
            prices[mask] += attraction

        # Generate OHLC from close prices
        high = prices * (1 + np.abs(np.random.normal(0, 0.003, n_bars)))
        low = prices * (1 - np.abs(np.random.normal(0, 0.003, n_bars)))
        open_prices = np.roll(prices, 1)
        open_prices[0] = start_price

        # Generate volume with session patterns
        base_volume = 1000
        hours = np.arange(n_bars) % 24

        # Higher volume during London and NY sessions
        volume_multiplier = np.ones(n_bars)
        london_hours = (hours >= 8) & (hours < 16)
        ny_hours = (hours >= 13) & (hours < 21)
        volume_multiplier[london_hours] *= 1.5
        volume_multiplier[ny_hours] *= 1.8

        volume = base_volume * volume_multiplier * (1 + np.random.exponential(0.5, n_bars))

        # Create DataFrame
        dates = pd.date_range(end=datetime.now(), periods=n_bars, freq='1h')

        df = pd.DataFrame({
            'open': open_prices,
            'high': high,
            'low': low,
            'close': prices,
            'volume': volume.astype(int)
        }, index=dates)

        logger.info(f"Generated {len(df)} synthetic gold bars")
        return df

    def create_labels(self, df: pd.DataFrame,
                      horizon: int = 5,
                      method: str = 'triple_barrier') -> pd.Series:
        """
        Create trading labels for gold

        Args:
            df: OHLCV DataFrame
            horizon: Prediction horizon in bars
            method: Labeling method ('simple', 'triple_barrier', 'pro')

        Returns:
            Series of labels (1=bullish, 0=bearish)
        """
        if method == 'simple':
            # Simple future return
            future_return = df['close'].pct_change(horizon).shift(-horizon)
            labels = (future_return > 0).astype(int)

        elif method == 'triple_barrier':
            # Triple barrier method with ATR-based thresholds
            atr = self._calculate_atr(df, 14)

            labels = pd.Series(index=df.index, dtype=float)

            for i in range(len(df) - horizon):
                entry_price = df['close'].iloc[i]

                # Dynamic barriers based on ATR
                take_profit = entry_price + 1.5 * atr.iloc[i]
                stop_loss = entry_price - 1.0 * atr.iloc[i]

                # Check which barrier is hit first
                future_prices = df['close'].iloc[i+1:i+horizon+1]
                future_highs = df['high'].iloc[i+1:i+horizon+1]
                future_lows = df['low'].iloc[i+1:i+horizon+1]

                tp_hit = (future_highs >= take_profit).any()
                sl_hit = (future_lows <= stop_loss).any()

                if tp_hit and not sl_hit:
                    labels.iloc[i] = 1
                elif sl_hit and not tp_hit:
                    labels.iloc[i] = 0
                elif tp_hit and sl_hit:
                    # Check which was hit first
                    tp_idx = (future_highs >= take_profit).idxmax() if tp_hit else None
                    sl_idx = (future_lows <= stop_loss).idxmax() if sl_hit else None
                    labels.iloc[i] = 1 if tp_idx < sl_idx else 0
                else:
                    # Neither hit - use final return
                    labels.iloc[i] = 1 if future_prices.iloc[-1] > entry_price else 0

        elif method == 'pro':
            # Professional labeling considering gold-specific factors
            atr = self._calculate_atr(df, 14)

            # Adjust threshold based on volatility regime
            vol_percentile = atr.rolling(100).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1]
            )

            labels = pd.Series(index=df.index, dtype=float)

            for i in range(len(df) - horizon):
                entry_price = df['close'].iloc[i]
                vol_regime = vol_percentile.iloc[i] if not pd.isna(vol_percentile.iloc[i]) else 0.5

                # Higher thresholds in high vol, lower in low vol
                vol_multiplier = 0.8 + 0.4 * vol_regime

                take_profit = entry_price + 1.5 * atr.iloc[i] * vol_multiplier
                stop_loss = entry_price - 1.0 * atr.iloc[i] * vol_multiplier

                future_highs = df['high'].iloc[i+1:i+horizon+1]
                future_lows = df['low'].iloc[i+1:i+horizon+1]
                future_close = df['close'].iloc[min(i+horizon, len(df)-1)]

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

        else:
            raise ValueError(f"Unknown labeling method: {method}")

        return labels.dropna().astype(int)

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period).mean()

        return atr

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features using GoldFeatureEngine

        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        logger.info("Extracting gold-specific features...")

        # Extract features (returns tuple of DataFrame and feature names)
        features, feature_names = self.feature_engine.generate_all_features(df)

        # Create labels
        labels = self.create_labels(df, horizon=5, method='pro')

        # Align features and labels
        common_idx = features.index.intersection(labels.index)
        features = features.loc[common_idx]
        labels = labels.loc[common_idx]

        # Remove NaN
        valid_mask = ~features.isna().any(axis=1) & ~labels.isna()
        features = features[valid_mask]
        labels = labels[valid_mask]

        # Replace infinities
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(method='ffill').fillna(0)

        logger.info(f"Prepared {len(features)} samples with {len(features.columns)} features")
        return features, labels

    def select_features(self, X: pd.DataFrame, y: pd.Series,
                        n_features: int = 80) -> Tuple[pd.DataFrame, List[str]]:
        """
        Select most important features using mutual information

        Args:
            X: Feature DataFrame
            y: Labels
            n_features: Number of features to select

        Returns:
            Tuple of (selected features DataFrame, feature names)
        """
        logger.info(f"Selecting top {n_features} features from {len(X.columns)}...")

        # Calculate mutual information
        mi_scores = mutual_info_classif(X, y, random_state=42)

        # Create feature importance DataFrame
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance': mi_scores
        }).sort_values('importance', ascending=False)

        # Select top features
        selected_features = importance_df.head(n_features)['feature'].tolist()

        # Store importance
        self.feature_importance = {
            'features': selected_features,
            'scores': importance_df.head(n_features)['importance'].tolist(),
            'all_features': importance_df.to_dict('records')
        }

        logger.info(f"Top 10 features: {selected_features[:10]}")

        return X[selected_features], selected_features

    def train_models(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, Any]:
        """
        Train ensemble of models optimized for gold trading

        Returns:
            Dictionary with trained models and metrics
        """
        results = {}

        # Scale features
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        self.scalers['main'] = scaler

        # 1. XGBoost - Optimized for gold
        logger.info("Training XGBoost...")
        xgb_params = {
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.03,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'eval_metric': 'logloss'
        }

        xgb_model = xgb.XGBClassifier(**xgb_params)
        xgb_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )

        xgb_pred = xgb_model.predict(X_val_scaled)
        xgb_proba = xgb_model.predict_proba(X_val_scaled)
        xgb_acc = accuracy_score(y_val, xgb_pred)
        results['xgboost'] = {'model': xgb_model, 'accuracy': xgb_acc, 'proba': xgb_proba}
        logger.info(f"  XGBoost Accuracy: {xgb_acc:.4f}")

        # 2. LightGBM - Fast and effective
        logger.info("Training LightGBM...")
        lgb_params = {
            'n_estimators': 500,
            'max_depth': 8,
            'learning_rate': 0.03,
            'num_leaves': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1
        }

        lgb_model = lgb.LGBMClassifier(**lgb_params)
        lgb_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        lgb_pred = lgb_model.predict(X_val_scaled)
        lgb_proba = lgb_model.predict_proba(X_val_scaled)
        lgb_acc = accuracy_score(y_val, lgb_pred)
        results['lightgbm'] = {'model': lgb_model, 'accuracy': lgb_acc, 'proba': lgb_proba}
        logger.info(f"  LightGBM Accuracy: {lgb_acc:.4f}")

        # 3. Random Forest - Robust baseline
        logger.info("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)

        rf_pred = rf_model.predict(X_val_scaled)
        rf_proba = rf_model.predict_proba(X_val_scaled)
        rf_acc = accuracy_score(y_val, rf_pred)
        results['random_forest'] = {'model': rf_model, 'accuracy': rf_acc, 'proba': rf_proba}
        logger.info(f"  Random Forest Accuracy: {rf_acc:.4f}")

        # 4. Gradient Boosting - For diversity
        logger.info("Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=10,
            random_state=42
        )
        gb_model.fit(X_train_scaled, y_train)

        gb_pred = gb_model.predict(X_val_scaled)
        gb_proba = gb_model.predict_proba(X_val_scaled)
        gb_acc = accuracy_score(y_val, gb_pred)
        results['gradient_boosting'] = {'model': gb_model, 'accuracy': gb_acc, 'proba': gb_proba}
        logger.info(f"  Gradient Boosting Accuracy: {gb_acc:.4f}")

        # 5. Ensemble - Weighted average
        logger.info("Creating ensemble...")

        # Weight by accuracy
        weights = np.array([xgb_acc, lgb_acc, rf_acc, gb_acc])
        weights = weights / weights.sum()

        ensemble_proba = (
            weights[0] * xgb_proba +
            weights[1] * lgb_proba +
            weights[2] * rf_proba +
            weights[3] * gb_proba
        )

        ensemble_pred = (ensemble_proba[:, 1] > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_val, ensemble_pred)

        results['ensemble'] = {
            'accuracy': ensemble_acc,
            'proba': ensemble_proba,
            'weights': weights.tolist()
        }
        logger.info(f"  Ensemble Accuracy: {ensemble_acc:.4f}")

        # Store models
        self.models = {
            'xgboost': xgb_model,
            'lightgbm': lgb_model,
            'random_forest': rf_model,
            'gradient_boosting': gb_model,
            'ensemble_weights': weights
        }

        return results

    def analyze_confidence(self, y_val: np.ndarray, proba: np.ndarray) -> Dict[str, Any]:
        """
        Analyze accuracy at different confidence thresholds

        Returns:
            Dictionary with confidence analysis
        """
        analysis = {}

        thresholds = [0.55, 0.60, 0.65, 0.70, 0.75]

        for thresh in thresholds:
            # Get high confidence predictions
            confidence = np.maximum(proba[:, 0], proba[:, 1])
            high_conf_mask = confidence >= thresh

            if high_conf_mask.sum() > 0:
                high_conf_pred = (proba[high_conf_mask, 1] > 0.5).astype(int)
                high_conf_acc = accuracy_score(y_val[high_conf_mask], high_conf_pred)
                coverage = high_conf_mask.sum() / len(y_val)

                analysis[f'{int(thresh*100)}%'] = {
                    'accuracy': high_conf_acc,
                    'coverage': coverage,
                    'n_samples': int(high_conf_mask.sum())
                }

                logger.info(f"  Confidence >= {thresh:.0%}: Acc={high_conf_acc:.2%}, Coverage={coverage:.1%}")

        return analysis

    def train(self, validation_split: float = 0.2) -> Dict[str, Any]:
        """
        Full training pipeline

        Args:
            validation_split: Fraction for validation

        Returns:
            Training results dictionary
        """
        logger.info("="*60)
        logger.info(f"GOLD MODEL TRAINING - {self.symbol}")
        logger.info("="*60)

        # Load data
        df = self.load_data_from_mt5()
        logger.info(f"Loaded {len(df)} bars")

        # Prepare features
        X, y = self.prepare_features(df)
        logger.info(f"Dataset: {len(X)} samples, {len(X.columns)} features")

        # Feature selection
        X_selected, selected_features = self.select_features(X, y, n_features=80)

        # Time series split
        split_idx = int(len(X_selected) * (1 - validation_split))
        X_train = X_selected.iloc[:split_idx].values
        y_train = y.iloc[:split_idx].values
        X_val = X_selected.iloc[split_idx:].values
        y_val = y.iloc[split_idx:].values

        logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}")

        # Train models
        results = self.train_models(X_train, y_train, X_val, y_val)

        # Confidence analysis
        logger.info("\nConfidence Analysis:")
        confidence_analysis = self.analyze_confidence(y_val, results['ensemble']['proba'])
        results['confidence_analysis'] = confidence_analysis

        # Store results
        self.training_results = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'n_samples': len(X),
            'n_features': len(selected_features),
            'selected_features': selected_features,
            'train_size': len(X_train),
            'val_size': len(X_val),
            'xgb_accuracy': results['xgboost']['accuracy'],
            'lgb_accuracy': results['lightgbm']['accuracy'],
            'rf_accuracy': results['random_forest']['accuracy'],
            'gb_accuracy': results['gradient_boosting']['accuracy'],
            'ensemble_accuracy': results['ensemble']['accuracy'],
            'ensemble_weights': results['ensemble']['weights'],
            'confidence_analysis': confidence_analysis,
            'trained_at': datetime.now().isoformat()
        }

        return self.training_results

    def save_models(self):
        """Save trained models and metadata"""
        if not self.models:
            raise RuntimeError("No models trained yet")

        logger.info(f"\nSaving models to {self.model_save_path}")

        # Save individual models
        joblib.dump(self.models['xgboost'], self.model_save_path / 'gold_xgboost.joblib')
        joblib.dump(self.models['lightgbm'], self.model_save_path / 'gold_lightgbm.joblib')
        joblib.dump(self.models['random_forest'], self.model_save_path / 'gold_random_forest.joblib')
        joblib.dump(self.models['gradient_boosting'], self.model_save_path / 'gold_gradient_boosting.joblib')

        # Save scaler
        joblib.dump(self.scalers['main'], self.model_save_path / 'gold_scaler.joblib')

        # Save metadata
        metadata = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'training_results': self.training_results,
            'feature_importance': self.feature_importance,
            'ensemble_weights': self.models['ensemble_weights'].tolist(),
            'saved_at': datetime.now().isoformat()
        }

        with open(self.model_save_path / 'gold_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info("Models saved successfully")

    def print_summary(self):
        """Print training summary"""
        if not self.training_results:
            print("No training results available")
            return

        r = self.training_results

        print("\n" + "="*60)
        print("GOLD TRADING MODEL - TRAINING SUMMARY")
        print("="*60)

        print(f"\nSymbol: {r['symbol']} | Timeframe: {r['timeframe']}")
        print(f"Samples: {r['n_samples']} | Features: {r['n_features']}")
        print(f"Train/Val Split: {r['train_size']}/{r['val_size']}")

        print("\n" + "-"*60)
        print("MODEL PERFORMANCE")
        print("-"*60)
        print(f"  XGBoost:           {r['xgb_accuracy']:.2%}")
        print(f"  LightGBM:          {r['lgb_accuracy']:.2%}")
        print(f"  Random Forest:     {r['rf_accuracy']:.2%}")
        print(f"  Gradient Boosting: {r['gb_accuracy']:.2%}")
        print(f"  ENSEMBLE:          {r['ensemble_accuracy']:.2%}")

        print("\n" + "-"*60)
        print("CONFIDENCE FILTERING")
        print("-"*60)

        for thresh, data in r.get('confidence_analysis', {}).items():
            print(f"  >= {thresh}: Accuracy={data['accuracy']:.2%}, Coverage={data['coverage']:.1%}")

        print("\n" + "-"*60)
        print("TOP 10 FEATURES")
        print("-"*60)

        for i, feat in enumerate(r['selected_features'][:10], 1):
            print(f"  {i:2d}. {feat}")

        # Status
        best_acc = r['ensemble_accuracy']
        target = 0.55

        print("\n" + "="*60)
        if best_acc >= target:
            print(f"TARGET REACHED: {best_acc:.2%} >= {target:.0%}")
        else:
            print(f"TARGET NOT REACHED: {best_acc:.2%} < {target:.0%}")
        print("="*60)


class GoldPredictor:
    """
    Gold Predictor for live trading
    Loads trained models and makes predictions
    """

    def __init__(self, model_path: Optional[Path] = None):
        """Initialize predictor with trained models"""
        if model_path is None:
            model_path = Path(__file__).parent.parent.parent.parent / "saved_models" / "gold_pro"

        self.model_path = Path(model_path)
        self.models = {}
        self.scaler = None
        self.metadata = None
        self.feature_engine = GoldFeatureEngine()

        self._load_models()

    def _load_models(self):
        """Load trained models"""
        if not self.model_path.exists():
            raise RuntimeError(f"Model path does not exist: {self.model_path}")

        # Load models
        self.models['xgboost'] = joblib.load(self.model_path / 'gold_xgboost.joblib')
        self.models['lightgbm'] = joblib.load(self.model_path / 'gold_lightgbm.joblib')
        self.models['random_forest'] = joblib.load(self.model_path / 'gold_random_forest.joblib')
        self.models['gradient_boosting'] = joblib.load(self.model_path / 'gold_gradient_boosting.joblib')

        # Load scaler
        self.scaler = joblib.load(self.model_path / 'gold_scaler.joblib')

        # Load metadata
        with open(self.model_path / 'gold_metadata.json', 'r') as f:
            self.metadata = json.load(f)

        self.ensemble_weights = np.array(self.metadata['ensemble_weights'])
        self.selected_features = self.metadata['training_results']['selected_features']

        logger.info(f"Loaded Gold models from {self.model_path}")

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make prediction for current market state

        Args:
            df: Recent OHLCV data (at least 250 bars)

        Returns:
            Prediction dictionary
        """
        # Extract features
        features, _ = self.feature_engine.generate_all_features(df)

        # Get last row (current state)
        current_features = features.iloc[-1:]

        # Select features
        current_features = current_features[self.selected_features]

        # Handle NaN
        current_features = current_features.fillna(0)

        # Scale
        X = self.scaler.transform(current_features.values)

        # Get predictions from each model
        xgb_proba = self.models['xgboost'].predict_proba(X)
        lgb_proba = self.models['lightgbm'].predict_proba(X)
        rf_proba = self.models['random_forest'].predict_proba(X)
        gb_proba = self.models['gradient_boosting'].predict_proba(X)

        # Ensemble prediction
        ensemble_proba = (
            self.ensemble_weights[0] * xgb_proba +
            self.ensemble_weights[1] * lgb_proba +
            self.ensemble_weights[2] * rf_proba +
            self.ensemble_weights[3] * gb_proba
        )

        bullish_prob = float(ensemble_proba[0, 1])
        bearish_prob = float(ensemble_proba[0, 0])
        confidence = max(bullish_prob, bearish_prob)
        direction = "BULLISH" if bullish_prob > 0.5 else "BEARISH"

        return {
            'direction': direction,
            'confidence': confidence,
            'bullish_probability': bullish_prob,
            'bearish_probability': bearish_prob,
            'model_predictions': {
                'xgboost': float(xgb_proba[0, 1]),
                'lightgbm': float(lgb_proba[0, 1]),
                'random_forest': float(rf_proba[0, 1]),
                'gradient_boosting': float(gb_proba[0, 1])
            },
            'high_confidence': confidence >= 0.60,
            'timestamp': datetime.now().isoformat()
        }


def main():
    """Main training function"""
    # Try to load FRED API key from config
    fred_key = None
    config_path = Path(__file__).parent.parent.parent / "config" / "api_keys.yaml"

    if config_path.exists():
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                fred_key = config.get('fred_api_key')
        except:
            pass

    # Initialize trainer
    trainer = GoldModelTrainer(
        symbol="XAUUSD",
        timeframe="H1",
        lookback_bars=100000,
        fred_api_key=fred_key
    )

    # Train
    results = trainer.train(validation_split=0.2)

    # Print summary
    trainer.print_summary()

    # Save models
    trainer.save_models()

    print(f"\nModels saved to: {trainer.model_save_path}")

    return results


if __name__ == "__main__":
    main()
