"""
Complete Gold Training Pipeline
Trains models for all Gold pairs with comprehensive features
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML imports
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import mutual_info_classif
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GoldCompleteTrainer:
    """
    Complete Gold Training System

    Trains on multiple Gold pairs:
    - XAUUSD (Gold vs USD)
    - XAUEUR (Gold vs EUR)
    - XAUGBP (Gold vs GBP)
    - etc.
    """

    # Gold pairs to train
    GOLD_SYMBOLS = ['XAUUSD', 'XAUEUR', 'XAUGBP', 'XAUAUD', 'XAUCHF']

    # Timeframes
    TIMEFRAMES = ['H1', 'H4']

    def __init__(self, lookback_bars: int = 50000):
        """Initialize trainer"""
        self.lookback_bars = lookback_bars
        self.results = {}

        # Paths
        self.base_path = Path(__file__).parent.parent.parent.parent
        self.model_save_path = self.base_path / "saved_models" / "gold_complete"
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        logger.info("Gold Complete Trainer initialized")

    def load_mt5_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from MT5"""
        try:
            import MetaTrader5 as mt5

            if not mt5.initialize():
                logger.error("MT5 initialization failed")
                return None

            # Map timeframe
            tf_map = {
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }

            tf = tf_map.get(timeframe, mt5.TIMEFRAME_H1)

            # Get rates
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, self.lookback_bars)

            if rates is None or len(rates) == 0:
                logger.warning(f"No data for {symbol}")
                mt5.shutdown()
                return None

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.set_index('time', inplace=True)
            df.rename(columns={'tick_volume': 'volume'}, inplace=True)

            mt5.shutdown()
            logger.info(f"Loaded {len(df)} bars for {symbol} {timeframe}")
            return df

        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return None

    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate comprehensive gold features"""
        features = pd.DataFrame(index=df.index)

        # === PRICE ACTION ===
        for period in [1, 2, 3, 5, 10, 20]:
            features[f'returns_{period}'] = df['close'].pct_change(period)

        features['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)

        # Body and wicks
        body = df['close'] - df['open']
        features['body_ratio'] = body / (df['high'] - df['low'] + 1e-10)
        features['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / (df['high'] - df['low'] + 1e-10)
        features['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / (df['high'] - df['low'] + 1e-10)

        # === MOVING AVERAGES ===
        for period in [9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'sma_{period}_slope'] = sma.pct_change(5)

        # Golden cross
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['golden_cross_dist'] = (sma_50 - sma_200) / sma_200

        # === MOMENTUM ===
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        features['macd'] = macd / df['close']
        features['macd_signal'] = macd_signal / df['close']
        features['macd_hist'] = (macd - macd_signal) / df['close']

        # Stochastic
        for period in [5, 14, 21]:
            lowest_low = df['low'].rolling(period).min()
            highest_high = df['high'].rolling(period).max()
            features[f'stoch_k_{period}'] = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low + 1e-10)
            features[f'stoch_d_{period}'] = features[f'stoch_k_{period}'].rolling(3).mean()

        # Williams %R
        for period in [14, 21]:
            highest_high = df['high'].rolling(period).max()
            lowest_low = df['low'].rolling(period).min()
            features[f'williams_r_{period}'] = -100 * (highest_high - df['close']) / (highest_high - lowest_low + 1e-10)

        # === VOLATILITY ===
        for period in [7, 14, 21]:
            tr1 = df['high'] - df['low']
            tr2 = abs(df['high'] - df['close'].shift(1))
            tr3 = abs(df['low'] - df['close'].shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            features[f'atr_{period}'] = tr.rolling(period).mean() / df['close']

        # Bollinger Bands
        for period in [20]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            features[f'bb_upper_{period}'] = (sma + 2 * std - df['close']) / df['close']
            features[f'bb_lower_{period}'] = (df['close'] - sma + 2 * std) / df['close']
            features[f'bb_width_{period}'] = (4 * std) / sma
            features[f'bb_position_{period}'] = (df['close'] - sma) / (2 * std + 1e-10)

        # Historical volatility
        for period in [10, 20, 50]:
            features[f'hist_vol_{period}'] = df['close'].pct_change().rolling(period).std() * np.sqrt(252)

        # === TREND ===
        for period in [14, 21]:
            plus_dm = df['high'].diff()
            minus_dm = -df['low'].diff()
            plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
            minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

            tr = pd.concat([
                df['high'] - df['low'],
                abs(df['high'] - df['close'].shift(1)),
                abs(df['low'] - df['close'].shift(1))
            ], axis=1).max(axis=1)

            atr = tr.rolling(period).mean()
            plus_di = 100 * (plus_dm.rolling(period).mean() / (atr + 1e-10))
            minus_di = 100 * (minus_dm.rolling(period).mean() / (atr + 1e-10))
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
            features[f'adx_{period}'] = dx.rolling(period).mean()
            features[f'plus_di_{period}'] = plus_di
            features[f'minus_di_{period}'] = minus_di

        # === VOLUME ===
        if 'volume' in df.columns:
            features['volume_sma_ratio'] = df['volume'] / (df['volume'].rolling(20).mean() + 1)
            features['volume_trend'] = df['volume'].rolling(5).mean() / (df['volume'].rolling(20).mean() + 1)

            # OBV
            obv = (np.sign(df['close'].diff()) * df['volume']).cumsum()
            features['obv_slope'] = obv.pct_change(5)

            # Volume-Price Trend
            features['vpt'] = (df['volume'] * df['close'].pct_change()).cumsum()
            features['vpt_slope'] = features['vpt'].pct_change(5)

        # === ROUND NUMBERS (Gold specific) ===
        round_levels = [1800, 1850, 1900, 1950, 2000, 2050, 2100, 2150, 2200, 2250, 2300, 2400, 2500, 2600, 2700, 2800, 2900, 3000]

        price = df['close']

        # Distance to nearest round number
        distances = [abs(price - level) for level in round_levels]
        min_distance = pd.concat(distances, axis=1).min(axis=1)
        features['dist_to_round'] = min_distance / price

        # Above/below nearest levels
        for level in round_levels:
            if price.mean() > level - 200 and price.mean() < level + 200:
                features[f'above_{level}'] = (price > level).astype(int)
                features[f'dist_{level}'] = (price - level) / price

        # === SESSION FEATURES ===
        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour
            dow = df.index.dayofweek

            # Session indicators
            features['asian_session'] = ((hour >= 0) & (hour < 8)).astype(int)
            features['london_session'] = ((hour >= 8) & (hour < 16)).astype(int)
            features['ny_session'] = ((hour >= 13) & (hour < 21)).astype(int)
            features['overlap_session'] = ((hour >= 13) & (hour < 16)).astype(int)

            # London Fix times (10:30 and 15:00 London)
            features['london_fix_window'] = (((hour == 10) | (hour == 15)) & (dow < 5)).astype(int)

            # COMEX hours (8:20 - 13:30 NY = 13:20 - 18:30 UTC)
            features['comex_active'] = ((hour >= 13) & (hour < 19)).astype(int)

            # Cyclical encoding
            features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
            features['dow_sin'] = np.sin(2 * np.pi * dow / 5)
            features['dow_cos'] = np.cos(2 * np.pi * dow / 5)

            # Month for seasonality
            month = df.index.month
            features['month_sin'] = np.sin(2 * np.pi * month / 12)
            features['month_cos'] = np.cos(2 * np.pi * month / 12)

            # Q1 effect (historically bullish for gold)
            features['q1'] = (month <= 3).astype(int)
            features['q4'] = (month >= 10).astype(int)

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(method='ffill').fillna(0)

        # Remove warmup period
        features = features.iloc[200:]

        return features

    def create_labels(self, df: pd.DataFrame, horizon: int = 5) -> pd.Series:
        """Create labels using triple barrier method"""
        # ATR for dynamic thresholds
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        labels = pd.Series(index=df.index, dtype=float)

        for i in range(len(df) - horizon):
            entry_price = df['close'].iloc[i]
            current_atr = atr.iloc[i]

            if pd.isna(current_atr):
                continue

            take_profit = entry_price + 1.5 * current_atr
            stop_loss = entry_price - 1.0 * current_atr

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

        return labels.dropna().astype(int)

    def train_symbol(self, symbol: str, timeframe: str = 'H1') -> Optional[Dict]:
        """Train models for a single symbol"""
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {symbol} {timeframe}")
        logger.info(f"{'='*60}")

        # Load data
        df = self.load_mt5_data(symbol, timeframe)
        if df is None or len(df) < 1000:
            logger.warning(f"Insufficient data for {symbol}")
            return None

        # Generate features
        features = self.generate_features(df)
        labels = self.create_labels(df)

        # Align
        common_idx = features.index.intersection(labels.index)
        X = features.loc[common_idx]
        y = labels.loc[common_idx]

        # Remove NaN
        valid_mask = ~X.isna().any(axis=1) & ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]

        logger.info(f"Dataset: {len(X)} samples, {len(X.columns)} features")

        # Feature selection
        n_features = min(80, len(X.columns))
        mi_scores = mutual_info_classif(X, y, random_state=42)
        top_features = X.columns[np.argsort(mi_scores)[-n_features:]].tolist()
        X = X[top_features]

        logger.info(f"Selected {len(top_features)} features")
        logger.info(f"Top 5: {top_features[-5:]}")

        # Split
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        # Scale
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Train models
        results = {}

        # XGBoost
        logger.info("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
        xgb_model.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)], verbose=False)
        xgb_pred = xgb_model.predict(X_val_scaled)
        xgb_proba = xgb_model.predict_proba(X_val_scaled)
        xgb_acc = accuracy_score(y_val, xgb_pred)
        results['xgboost'] = {'model': xgb_model, 'accuracy': xgb_acc, 'proba': xgb_proba}
        logger.info(f"  XGBoost: {xgb_acc:.4f}")

        # LightGBM
        logger.info("Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=8, learning_rate=0.03,
            num_leaves=50, subsample=0.8, random_state=42, verbose=-1
        )
        lgb_model.fit(X_train_scaled, y_train, eval_set=[(X_val_scaled, y_val)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        lgb_pred = lgb_model.predict(X_val_scaled)
        lgb_proba = lgb_model.predict_proba(X_val_scaled)
        lgb_acc = accuracy_score(y_val, lgb_pred)
        results['lightgbm'] = {'model': lgb_model, 'accuracy': lgb_acc, 'proba': lgb_proba}
        logger.info(f"  LightGBM: {lgb_acc:.4f}")

        # Random Forest
        logger.info("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_split=10,
            random_state=42, n_jobs=-1
        )
        rf_model.fit(X_train_scaled, y_train)
        rf_pred = rf_model.predict(X_val_scaled)
        rf_proba = rf_model.predict_proba(X_val_scaled)
        rf_acc = accuracy_score(y_val, rf_pred)
        results['random_forest'] = {'model': rf_model, 'accuracy': rf_acc, 'proba': rf_proba}
        logger.info(f"  Random Forest: {rf_acc:.4f}")

        # Ensemble
        weights = np.array([xgb_acc, lgb_acc, rf_acc])
        weights = weights / weights.sum()
        ensemble_proba = weights[0] * xgb_proba + weights[1] * lgb_proba + weights[2] * rf_proba
        ensemble_pred = (ensemble_proba[:, 1] > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_val, ensemble_pred)
        logger.info(f"  Ensemble: {ensemble_acc:.4f}")

        # Confidence analysis
        logger.info("Confidence Analysis:")
        for thresh in [0.55, 0.60, 0.65, 0.70]:
            conf = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])
            mask = conf >= thresh
            if mask.sum() > 0:
                high_conf_acc = accuracy_score(y_val[mask], ensemble_pred[mask])
                coverage = mask.sum() / len(y_val)
                logger.info(f"  >= {thresh:.0%}: Acc={high_conf_acc:.2%}, Coverage={coverage:.1%}")

        # Save models
        symbol_path = self.model_save_path / symbol.lower()
        symbol_path.mkdir(exist_ok=True)

        joblib.dump(xgb_model, symbol_path / f'{symbol.lower()}_xgboost.joblib')
        joblib.dump(lgb_model, symbol_path / f'{symbol.lower()}_lightgbm.joblib')
        joblib.dump(rf_model, symbol_path / f'{symbol.lower()}_rf.joblib')
        joblib.dump(scaler, symbol_path / f'{symbol.lower()}_scaler.joblib')

        # Save metadata
        metadata = {
            'symbol': symbol,
            'timeframe': timeframe,
            'n_samples': len(X),
            'n_features': len(top_features),
            'features': top_features,
            'xgb_accuracy': float(xgb_acc),
            'lgb_accuracy': float(lgb_acc),
            'rf_accuracy': float(rf_acc),
            'ensemble_accuracy': float(ensemble_acc),
            'weights': weights.tolist(),
            'trained_at': datetime.now().isoformat()
        }

        with open(symbol_path / f'{symbol.lower()}_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        return metadata

    def train_all(self) -> Dict[str, Any]:
        """Train all Gold symbols"""
        logger.info("="*60)
        logger.info("GOLD COMPLETE TRAINING")
        logger.info("="*60)

        all_results = {}

        for symbol in self.GOLD_SYMBOLS:
            try:
                result = self.train_symbol(symbol, 'H1')
                if result:
                    all_results[symbol] = result
            except Exception as e:
                logger.error(f"Error training {symbol}: {e}")

        # Print summary
        self.print_summary(all_results)

        # Save global metadata
        with open(self.model_save_path / 'training_summary.json', 'w') as f:
            json.dump({
                'symbols_trained': list(all_results.keys()),
                'results': all_results,
                'trained_at': datetime.now().isoformat()
            }, f, indent=2)

        return all_results

    def print_summary(self, results: Dict):
        """Print training summary"""
        print("\n" + "="*70)
        print("GOLD COMPLETE TRAINING SUMMARY")
        print("="*70)

        print(f"\n{'Symbol':<12} {'XGB':<10} {'LGB':<10} {'RF':<10} {'Ensemble':<10}")
        print("-"*52)

        total_acc = 0
        count = 0

        for symbol, data in results.items():
            xgb_acc = data.get('xgb_accuracy', 0) * 100
            lgb_acc = data.get('lgb_accuracy', 0) * 100
            rf_acc = data.get('rf_accuracy', 0) * 100
            ens_acc = data.get('ensemble_accuracy', 0) * 100

            print(f"{symbol:<12} {xgb_acc:<10.2f} {lgb_acc:<10.2f} {rf_acc:<10.2f} {ens_acc:<10.2f}")
            total_acc += ens_acc
            count += 1

        print("-"*52)
        if count > 0:
            avg_acc = total_acc / count
            print(f"{'AVERAGE':<12} {'':<10} {'':<10} {'':<10} {avg_acc:<10.2f}")

            print("\n" + "="*70)
            if avg_acc >= 55:
                print(f"TARGET REACHED: {avg_acc:.2f}% >= 55%")
            else:
                print(f"TARGET NOT REACHED: {avg_acc:.2f}% < 55%")
            print("="*70)

        print(f"\nModels saved to: {self.model_save_path}")


def main():
    """Main training function"""
    trainer = GoldCompleteTrainer(lookback_bars=50000)
    results = trainer.train_all()
    return results


if __name__ == "__main__":
    main()
