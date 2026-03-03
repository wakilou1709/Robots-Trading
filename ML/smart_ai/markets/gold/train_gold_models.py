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
from sklearn.linear_model import LogisticRegression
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

try:
    from training.walk_forward import WalkForwardValidator, WalkForwardConfig
except ImportError:
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
        from training.walk_forward import WalkForwardValidator, WalkForwardConfig
    except ImportError:
        WalkForwardValidator = None
        WalkForwardConfig = None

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
                # Try requested amount first, then reduce if MT5 rejects
                for n_bars in [self.lookback_bars, 50000, 20000, 10000]:
                    rates = mt5.copy_rates_from_pos(sym, tf, 0, n_bars)
                    if rates is not None and len(rates) > 0:
                        used_symbol = sym
                        if n_bars < self.lookback_bars:
                            logger.info(f"MT5 limited to {n_bars} bars (requested {self.lookback_bars})")
                        break
                if used_symbol:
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
                      method: str = 'triple_barrier',
                      tp_atr: float = 1.5,
                      sl_atr: float = 1.5) -> pd.Series:
        """
        Create trading labels for gold

        Args:
            df: OHLCV DataFrame
            horizon: Prediction horizon in bars
            method: Labeling method ('simple', 'triple_barrier', 'pro')
            tp_atr: Take profit barrier in ATR multiples
            sl_atr: Stop loss barrier in ATR multiples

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
                stop_loss = entry_price - 1.5 * atr.iloc[i]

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
            # Professional labeling with configurable barriers
            atr = self._calculate_atr(df, 14)

            labels = pd.Series(index=df.index, dtype=float)

            logger.info(f"  Labels: TP={tp_atr} ATR, SL={sl_atr} ATR "
                       f"({'asymmetric' if tp_atr != sl_atr else 'symmetric'})")

            for i in range(len(df) - horizon):
                entry_price = df['close'].iloc[i]

                # Configurable barriers (asymmetric when tp_atr != sl_atr)
                take_profit = entry_price + tp_atr * atr.iloc[i]
                stop_loss = entry_price - sl_atr * atr.iloc[i]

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

    def create_regime_labels(self, df: pd.DataFrame) -> pd.Series:
        """
        Create regime labels from raw OHLCV data.

        Regimes:
            0 = TRENDING  (ADX > 25)
            1 = RANGING   (ADX <= 25, default)
            2 = VOLATILE  (ATR percentile > 0.8, overrides TRENDING)

        Returns:
            Series of regime labels (0, 1, or 2)
        """
        # Calculate ADX(14)
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

        atr_14 = self._calculate_atr(df, 14)

        plus_di = 100 * (plus_dm.rolling(14).mean() / atr_14)
        minus_di = 100 * (minus_dm.rolling(14).mean() / atr_14)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = dx.rolling(14).mean()

        # Calculate ATR percentile (rolling 100-bar window)
        atr_pct = atr_14.rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
        )

        # Assign regimes
        regime = pd.Series(1, index=df.index, dtype=int)  # Default: RANGING
        regime[adx > 25] = 0  # TRENDING
        regime[atr_pct > 0.8] = 2  # VOLATILE (overrides TRENDING)

        # Log distribution
        counts = regime.value_counts().sort_index()
        labels_map = {0: 'TRENDING', 1: 'RANGING', 2: 'VOLATILE'}
        for r, count in counts.items():
            pct = count / len(regime) * 100
            logger.info(f"  Regime {labels_map.get(r, r)}: {count} ({pct:.1f}%)")

        return regime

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
        Prepare features using GoldFeatureEngine in training mode.

        Uses vectorized session/seasonal features and yfinance historical data
        instead of broadcast constants.

        Returns:
            Tuple of (features DataFrame, labels Series)
        """
        logger.info("Extracting gold-specific features (training mode)...")

        # Extract features in training mode (vectorized + historical)
        features, feature_names = self.feature_engine.generate_all_features(
            df, mode='training'
        )

        # Create labels with asymmetric barriers (wider TP for better R:R)
        labels = self.create_labels(df, horizon=12, method='pro',
                                    tp_atr=2.0, sl_atr=1.5)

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
        features = features.ffill().fillna(0)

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

        # 1. XGBoost - Stronger regularization to prevent overfitting
        logger.info("Training XGBoost...")
        xgb_params = {
            'n_estimators': 500,
            'max_depth': 4,
            'learning_rate': 0.03,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'min_child_weight': 5,
            'gamma': 0.2,
            'reg_alpha': 0.5,
            'reg_lambda': 2.0,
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

        # 2. LightGBM - Stronger regularization
        logger.info("Training LightGBM...")
        lgb_params = {
            'n_estimators': 500,
            'max_depth': 5,
            'learning_rate': 0.03,
            'num_leaves': 31,
            'subsample': 0.7,
            'colsample_bytree': 0.7,
            'min_child_samples': 30,
            'reg_alpha': 0.5,
            'reg_lambda': 2.0,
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

        # 3. Random Forest - Stronger regularization
        logger.info("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_split=15,
            min_samples_leaf=10,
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

        # 4. Gradient Boosting - Stronger regularization
        logger.info("Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            min_samples_split=15,
            min_samples_leaf=10,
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
        Full training pipeline with walk-forward validation and holdout.

        Structure:
        - 90% Training pool (for walk-forward cross-validation)
          - Feature selection on TRAIN portion of first fold only
          - Walk-forward: train_size=5000, test_size=1000, step=500, purge=72
        - 10% Holdout (last 10%) — never touched during optimization

        Args:
            validation_split: Fraction for final holdout test set

        Returns:
            Training results dictionary
        """
        logger.info("="*60)
        logger.info(f"GOLD MODEL TRAINING - {self.symbol}")
        logger.info("="*60)

        # Load data
        df = self.load_data_from_mt5()
        logger.info(f"Loaded {len(df)} bars")

        # Prepare features (training mode: vectorized + yfinance)
        X, y = self.prepare_features(df)
        logger.info(f"Dataset: {len(X)} samples, {len(X.columns)} features")

        # === Split: 90% training pool / 10% holdout ===
        holdout_size = int(len(X) * 0.10)
        pool_size = len(X) - holdout_size

        X_pool = X.iloc[:pool_size]
        y_pool = y.iloc[:pool_size]
        X_holdout = X.iloc[pool_size:]
        y_holdout = y.iloc[pool_size:]

        logger.info(f"Training pool: {len(X_pool)}, Holdout: {len(X_holdout)}")

        # === Feature selection on TRAIN portion of first fold ONLY ===
        # First fold train ends at train_size=5000 (or pool size if smaller)
        first_fold_train_end = min(5000, int(len(X_pool) * 0.6))
        X_fs = X_pool.iloc[:first_fold_train_end]
        y_fs = y_pool.iloc[:first_fold_train_end]

        logger.info(f"Feature selection on first fold train: {len(X_fs)} samples")
        X_fs_selected, selected_features = self.select_features(X_fs, y_fs, n_features=80)

        # Apply same feature selection to full pool and holdout
        X_pool_selected = X_pool[selected_features]
        X_holdout_selected = X_holdout[selected_features]

        # === Walk-forward validation ===
        wf_results = None
        if WalkForwardValidator is not None:
            logger.info("\n--- Walk-Forward Validation ---")
            wf_config = WalkForwardConfig(
                train_size=5000,
                test_size=1000,
                step_size=500,
                purge_size=168  # 1 week of H1 bars
            )
            wf_validator = WalkForwardValidator(wf_config)

            # Scale for walk-forward
            wf_scaler = RobustScaler()
            X_pool_scaled = wf_scaler.fit_transform(X_pool_selected.values)
            y_pool_arr = y_pool.values

            model_factories = {
                'xgboost': lambda: xgb.XGBClassifier(
                    n_estimators=500, max_depth=4, learning_rate=0.03,
                    subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
                    gamma=0.2, reg_alpha=0.5, reg_lambda=2.0,
                    random_state=42, n_jobs=-1, eval_metric='logloss'
                ),
                'lightgbm': lambda: lgb.LGBMClassifier(
                    n_estimators=500, max_depth=5, learning_rate=0.03,
                    num_leaves=31, subsample=0.7, colsample_bytree=0.7,
                    min_child_samples=30, reg_alpha=0.5, reg_lambda=2.0,
                    random_state=42, n_jobs=-1, verbose=-1
                ),
                'random_forest': lambda: RandomForestClassifier(
                    n_estimators=300, max_depth=6, min_samples_split=15,
                    min_samples_leaf=10, max_features='sqrt',
                    random_state=42, n_jobs=-1
                ),
                'gradient_boosting': lambda: GradientBoostingClassifier(
                    n_estimators=300, max_depth=4, learning_rate=0.03,
                    subsample=0.7, min_samples_split=15, min_samples_leaf=10,
                    random_state=42
                )
            }

            wf_results = wf_validator.validate_ensemble(
                X_pool_scaled, y_pool_arr, model_factories
            )

            logger.info(f"Walk-Forward Ensemble Accuracy: {wf_results['ensemble_accuracy']:.4f}")
            for name, stats in wf_results['individual_models'].items():
                logger.info(f"  {name}: {stats['mean_accuracy']:.4f} +/- {stats['std_accuracy']:.4f}")

            # === Meta-Labeling (Phase 2) ===
            logger.info("\n--- Meta-Labeling ---")
            oof_indices = wf_results['test_indices']
            oof_preds = wf_results['predictions']   # ensemble predictions (0/1)
            oof_actuals = wf_results['actuals']
            oof_features = X_pool_scaled[oof_indices]  # original features at OOF indices

            # Compute ensemble confidence from per-model probas
            oof_ensemble_proba = np.mean(
                [wf_results['model_probas'][n] for n in model_factories], axis=0
            )
            oof_confidence = np.maximum(oof_ensemble_proba, 1 - oof_ensemble_proba)

            # Meta-labels: 1=primary was correct, 0=primary was wrong
            meta_y = (oof_preds == oof_actuals).astype(int)
            logger.info(f"  OOF samples: {len(meta_y)}, primary correct: {meta_y.mean():.4f}")

            # Per-model probas at OOF indices (bullish probability from each model)
            oof_model_probas = np.column_stack([
                wf_results['model_probas'][n] for n in model_factories
            ])

            # Model agreement: count how many models agree on direction
            model_directions = (oof_model_probas > 0.5).astype(int)
            agreement_count = np.maximum(
                model_directions.sum(axis=1),       # bullish agreement
                (1 - model_directions).sum(axis=1)   # bearish agreement
            )  # Range: 2-4 (out of 4 models)

            # Meta-features: [base_features, confidence, per_model_probas, agreement_count]
            meta_X = np.column_stack([oof_features, oof_confidence, oof_model_probas, agreement_count])
            n_model_cols = oof_model_probas.shape[1]
            logger.info(f"  Meta-features: {meta_X.shape[1]} "
                       f"({oof_features.shape[1]} base + 1 confidence + "
                       f"{n_model_cols} model_probas + 1 agreement)")

            # Time-based 80/20 split for meta-model
            meta_split = int(len(meta_X) * 0.8)
            meta_X_train, meta_X_test = meta_X[:meta_split], meta_X[meta_split:]
            meta_y_train, meta_y_test = meta_y[:meta_split], meta_y[meta_split:]

            meta_model = xgb.XGBClassifier(
                max_depth=3, n_estimators=300, learning_rate=0.05,
                min_child_weight=10, reg_alpha=1.0, reg_lambda=2.0,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, eval_metric='logloss'
            )
            meta_model.fit(
                meta_X_train, meta_y_train,
                eval_set=[(meta_X_test, meta_y_test)],
                verbose=False
            )

            meta_proba_test = meta_model.predict_proba(meta_X_test)[:, 1]
            meta_n_features = meta_X.shape[1]

            # Evaluate at multiple thresholds
            best_score = 0
            recommended_threshold = 0.55
            for thresh in [0.55, 0.60, 0.65, 0.70]:
                mask = meta_proba_test >= thresh
                if mask.sum() > 0:
                    acc = (meta_proba_test[mask] >= thresh).sum()  # just count above threshold
                    meta_pred_at_thresh = (meta_proba_test >= thresh).astype(int)
                    acc_val = np.mean(meta_pred_at_thresh[mask] == meta_y_test[mask])
                    coverage = mask.sum() / len(meta_y_test)
                    score = acc_val * coverage
                    logger.info(f"  Meta threshold {thresh:.0%}: acc={acc_val:.4f}, "
                               f"coverage={coverage:.2%}, score={score:.4f}")
                    if score > best_score:
                        best_score = score
                        recommended_threshold = thresh

            meta_overall_acc = np.mean(
                (meta_proba_test >= 0.5).astype(int) == meta_y_test
            )
            logger.info(f"  Meta-model accuracy (0.50): {meta_overall_acc:.4f}")
            logger.info(f"  Recommended threshold: {recommended_threshold:.0%}")

            self.models['meta_model'] = meta_model
            self.meta_info = {
                'accuracy': float(meta_overall_acc),
                'threshold': float(recommended_threshold),
                'n_meta_features': int(meta_n_features),
            }

            # === Stacking Ensemble (Phase 3) ===
            logger.info("\n--- Stacking Ensemble ---")

            # Build stacking features from per-model probas
            stack_model_names = [n for n in ['xgboost', 'lightgbm', 'random_forest',
                                             'gradient_boosting'] if n in wf_results['model_probas']]
            stack_X = np.column_stack([
                wf_results['model_probas'][n] for n in stack_model_names
            ])
            stack_y = oof_actuals

            # Time-based 80/20 split
            stack_split = int(len(stack_X) * 0.8)
            stack_X_train, stack_X_test = stack_X[:stack_split], stack_X[stack_split:]
            stack_y_train, stack_y_test = stack_y[:stack_split], stack_y[stack_split:]

            stacking_meta = LogisticRegression(C=1.0, penalty='l2', max_iter=1000)
            stacking_meta.fit(stack_X_train, stack_y_train)

            stack_acc_train = stacking_meta.score(stack_X_train, stack_y_train)
            stack_acc_test = stacking_meta.score(stack_X_test, stack_y_test)

            logger.info(f"  Stacking train acc: {stack_acc_train:.4f}")
            logger.info(f"  Stacking test acc:  {stack_acc_test:.4f}")
            logger.info(f"  Learned coefficients: {dict(zip(stack_model_names, stacking_meta.coef_[0]))}")

            self.models['stacking_meta'] = stacking_meta

        else:
            logger.warning("WalkForwardValidator not available, skipping walk-forward validation")

        # === Train final models on full pool for holdout evaluation ===
        logger.info("\n--- Training final models on full pool ---")

        # Preserve meta/stacking models (train_models() overwrites self.models)
        _saved_meta = self.models.get('meta_model')
        _saved_stacking = self.models.get('stacking_meta')

        # Simple time-series split within pool for early stopping
        val_split_idx = int(len(X_pool_selected) * 0.8)
        X_train = X_pool_selected.iloc[:val_split_idx].values
        y_train = y_pool.iloc[:val_split_idx].values
        X_val = X_pool_selected.iloc[val_split_idx:].values
        y_val = y_pool.iloc[val_split_idx:].values

        logger.info(f"Final train: {len(X_train)}, Val (early stop): {len(X_val)}")

        results = self.train_models(X_train, y_train, X_val, y_val)

        # Restore meta/stacking models
        if _saved_meta is not None:
            self.models['meta_model'] = _saved_meta
        if _saved_stacking is not None:
            self.models['stacking_meta'] = _saved_stacking

        # === Evaluate on holdout ===
        logger.info("\n--- Holdout Evaluation (never seen during training) ---")
        holdout_scaled = self.scalers['main'].transform(X_holdout_selected.values)
        y_holdout_arr = y_holdout.values

        holdout_preds = {}
        holdout_probas = {}
        for name in ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']:
            model = self.models[name]
            pred = model.predict(holdout_scaled)
            proba = model.predict_proba(holdout_scaled)
            acc = accuracy_score(y_holdout_arr, pred)
            holdout_preds[name] = pred
            holdout_probas[name] = proba
            logger.info(f"  Holdout {name}: {acc:.4f}")

        # Ensemble on holdout (stacking if available, else weighted average)
        if 'stacking_meta' in self.models:
            holdout_stack_X = np.column_stack([
                holdout_probas[n][:, 1] for n in
                ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']
            ])
            holdout_ensemble_proba_col1 = self.models['stacking_meta'].predict_proba(holdout_stack_X)[:, 1]
            holdout_ensemble_proba = np.column_stack([
                1 - holdout_ensemble_proba_col1, holdout_ensemble_proba_col1
            ])
            holdout_ensemble_pred = (holdout_ensemble_proba_col1 > 0.5).astype(int)
            logger.info("  Using stacking ensemble for holdout evaluation")
        else:
            weights = self.models['ensemble_weights']
            holdout_ensemble_proba = (
                weights[0] * holdout_probas['xgboost'] +
                weights[1] * holdout_probas['lightgbm'] +
                weights[2] * holdout_probas['random_forest'] +
                weights[3] * holdout_probas['gradient_boosting']
            )
            holdout_ensemble_pred = (holdout_ensemble_proba[:, 1] > 0.5).astype(int)
        holdout_ensemble_acc = accuracy_score(y_holdout_arr, holdout_ensemble_pred)
        logger.info(f"  Holdout ENSEMBLE: {holdout_ensemble_acc:.4f}")

        # === Overfitting tracking ===
        overfitting_gap = results['ensemble']['accuracy'] - holdout_ensemble_acc
        if overfitting_gap > 0.10:
            logger.warning(f"OVERFITTING DETECTED: val_acc={results['ensemble']['accuracy']:.4f} "
                         f"holdout_acc={holdout_ensemble_acc:.4f} gap={overfitting_gap:.4f}")

        # Confidence analysis on holdout
        logger.info("\nConfidence Analysis (Holdout):")
        confidence_analysis = self.analyze_confidence(y_holdout_arr, holdout_ensemble_proba)
        results['confidence_analysis'] = confidence_analysis

        # === Train regime classifier ===
        logger.info("\n--- Training Regime Classifier ---")
        regime_labels = self.create_regime_labels(df)

        # Align regime labels with feature pool
        regime_common = regime_labels.index.intersection(X_pool_selected.index)
        X_regime = X_pool_selected.loc[regime_common]
        y_regime = regime_labels.loc[regime_common]

        # Remove NaN
        valid_regime = ~X_regime.isna().any(axis=1) & ~y_regime.isna()
        X_regime = X_regime[valid_regime]
        y_regime = y_regime[valid_regime]

        # Scale
        regime_scaler = RobustScaler()
        X_regime_scaled = regime_scaler.fit_transform(X_regime.values)

        # Time-based split for regime
        regime_split = int(len(X_regime) * 0.8)
        X_regime_train = X_regime_scaled[:regime_split]
        y_regime_train = y_regime.values[:regime_split]
        X_regime_val = X_regime_scaled[regime_split:]
        y_regime_val = y_regime.values[regime_split:]

        regime_model = xgb.XGBClassifier(
            objective='multi:softmax',
            num_class=3,
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        regime_model.fit(
            X_regime_train, y_regime_train,
            eval_set=[(X_regime_val, y_regime_val)],
            verbose=False
        )

        regime_pred = regime_model.predict(X_regime_val)
        regime_acc = accuracy_score(y_regime_val, regime_pred)
        logger.info(f"  Regime classifier accuracy: {regime_acc:.4f}")

        # Confusion matrix
        cm = confusion_matrix(y_regime_val, regime_pred)
        logger.info(f"  Regime confusion matrix:\n{cm}")

        self.models['regime'] = regime_model
        self.scalers['regime'] = regime_scaler
        self.training_results_regime_acc = regime_acc

        # Store results
        self.training_results = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'n_samples': len(X),
            'n_features': len(selected_features),
            'selected_features': selected_features,
            'train_pool_size': len(X_pool),
            'holdout_size': len(X_holdout),
            'train_size': len(X_train),
            'val_size': len(X_val),
            'xgb_accuracy': results['xgboost']['accuracy'],
            'lgb_accuracy': results['lightgbm']['accuracy'],
            'rf_accuracy': results['random_forest']['accuracy'],
            'gb_accuracy': results['gradient_boosting']['accuracy'],
            'ensemble_accuracy': results['ensemble']['accuracy'],
            'ensemble_weights': results['ensemble']['weights'],
            'holdout_accuracy': holdout_ensemble_acc,
            'holdout_xgb': float(accuracy_score(y_holdout_arr, holdout_preds['xgboost'])),
            'holdout_lgb': float(accuracy_score(y_holdout_arr, holdout_preds['lightgbm'])),
            'holdout_rf': float(accuracy_score(y_holdout_arr, holdout_preds['random_forest'])),
            'holdout_gb': float(accuracy_score(y_holdout_arr, holdout_preds['gradient_boosting'])),
            'overfitting_gap': overfitting_gap,
            'walk_forward_accuracy': wf_results['ensemble_accuracy'] if wf_results else None,
            'walk_forward_models': wf_results['individual_models'] if wf_results else None,
            'confidence_analysis': confidence_analysis,
            'regime_accuracy': regime_acc,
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

        # Save regime model and scaler
        if 'regime' in self.models:
            joblib.dump(self.models['regime'], self.model_save_path / 'gold_regime.joblib')
            joblib.dump(self.scalers['regime'], self.model_save_path / 'gold_regime_scaler.joblib')
            logger.info("Regime model saved")

        # Save meta-model
        if 'meta_model' in self.models:
            joblib.dump(self.models['meta_model'], self.model_save_path / 'gold_meta_model.joblib')
            with open(self.model_save_path / 'gold_meta_info.json', 'w') as f:
                json.dump(self.meta_info, f, indent=2)
            logger.info(f"Meta-model saved (acc={self.meta_info['accuracy']:.4f}, "
                       f"threshold={self.meta_info['threshold']:.0%})")

        # Save stacking model
        if 'stacking_meta' in self.models:
            joblib.dump(self.models['stacking_meta'], self.model_save_path / 'gold_stacking_meta.joblib')
            logger.info("Stacking meta-learner saved")

        # Save metadata
        metadata = {
            'symbol': self.symbol,
            'timeframe': self.timeframe,
            'training_results': self.training_results,
            'feature_importance': self.feature_importance,
            'ensemble_weights': self.models['ensemble_weights'].tolist(),
            'regime_accuracy': getattr(self, 'training_results_regime_acc', None),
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
        print(f"Pool: {r.get('train_pool_size', 'N/A')} | Holdout: {r.get('holdout_size', 'N/A')}")
        print(f"Train/Val (early stop): {r['train_size']}/{r['val_size']}")

        print("\n" + "-"*60)
        print("VALIDATION PERFORMANCE")
        print("-"*60)
        print(f"  XGBoost:           {r['xgb_accuracy']:.2%}")
        print(f"  LightGBM:          {r['lgb_accuracy']:.2%}")
        print(f"  Random Forest:     {r['rf_accuracy']:.2%}")
        print(f"  Gradient Boosting: {r['gb_accuracy']:.2%}")
        print(f"  ENSEMBLE:          {r['ensemble_accuracy']:.2%}")

        print("\n" + "-"*60)
        print("HOLDOUT PERFORMANCE (unseen data)")
        print("-"*60)
        print(f"  XGBoost:           {r.get('holdout_xgb', 0):.2%}")
        print(f"  LightGBM:          {r.get('holdout_lgb', 0):.2%}")
        print(f"  Random Forest:     {r.get('holdout_rf', 0):.2%}")
        print(f"  Gradient Boosting: {r.get('holdout_gb', 0):.2%}")
        print(f"  ENSEMBLE:          {r.get('holdout_accuracy', 0):.2%}")
        print(f"  Overfitting gap:   {r.get('overfitting_gap', 0):.2%}")

        if r.get('walk_forward_accuracy') is not None:
            print("\n" + "-"*60)
            print("WALK-FORWARD VALIDATION")
            print("-"*60)
            print(f"  Ensemble WF Accuracy: {r['walk_forward_accuracy']:.2%}")
            if r.get('walk_forward_models'):
                for name, stats in r['walk_forward_models'].items():
                    print(f"  {name}: {stats['mean_accuracy']:.2%} +/- {stats['std_accuracy']:.2%}")

        print("\n" + "-"*60)
        print("CONFIDENCE FILTERING (Holdout)")
        print("-"*60)

        for thresh, data in r.get('confidence_analysis', {}).items():
            print(f"  >= {thresh}: Accuracy={data['accuracy']:.2%}, Coverage={data['coverage']:.1%}")

        print("\n" + "-"*60)
        print("TOP 10 FEATURES")
        print("-"*60)

        for i, feat in enumerate(r['selected_features'][:10], 1):
            print(f"  {i:2d}. {feat}")

        # Status — use holdout as the real metric
        holdout_acc = r.get('holdout_accuracy', r['ensemble_accuracy'])
        target = 0.55

        print("\n" + "="*60)
        if holdout_acc >= target:
            print(f"TARGET REACHED: holdout={holdout_acc:.2%} >= {target:.0%}")
        else:
            print(f"TARGET NOT REACHED: holdout={holdout_acc:.2%} < {target:.0%}")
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
        """Load trained models with feature compatibility check."""
        if not self.model_path.exists():
            raise RuntimeError(f"Model path does not exist: {self.model_path}")

        try:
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
            logger.info(f"Expected {len(self.selected_features)} features "
                       f"(first 5: {self.selected_features[:5]})")

        except Exception as e:
            raise RuntimeError(
                f"Failed to load Gold models from {self.model_path}: {e}. "
                f"If feature names changed after code update, retrain with: "
                f"python -m smart_ai.markets.gold.train_gold_models"
            )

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
    # Load .env file (ML/.env)
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent.parent.parent.parent / '.env')
    except ImportError:
        pass

    # Try to load FRED API key from config or environment
    fred_key = None
    config_path = Path(__file__).parent.parent.parent / "config" / "api_keys.yaml"

    if config_path.exists():
        try:
            import yaml
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                fred_key = config.get('fred_api_key')
        except Exception:
            pass

    # Fallback: check environment variable (.env)
    if not fred_key:
        import os
        fred_key = os.environ.get('FRED_API_KEY')
        if fred_key and fred_key == 'your_fred_api_key_here':
            fred_key = None

    if fred_key:
        print(f"FRED API key loaded — macro features will use real data")
    else:
        print("WARNING: No FRED API key — macro features will be neutral (0.0)")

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
