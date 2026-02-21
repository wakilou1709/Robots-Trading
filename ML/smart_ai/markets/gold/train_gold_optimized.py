"""
Optimized Gold Training Pipeline
Uses full feature set including macro data for maximum accuracy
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
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import accuracy_score
from sklearn.feature_selection import mutual_info_classif
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
import joblib

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class GoldOptimizedTrainer:
    """
    Optimized Gold Training with Full Feature Set

    Key improvements:
    1. Multi-timeframe features (H1 + H4 + D1)
    2. Macro features simulation (DXY proxy, yields proxy)
    3. Advanced labeling with volatility adjustment
    4. Stacking ensemble for better generalization
    5. More aggressive hyperparameter tuning
    """

    def __init__(self, lookback_bars: int = 50000):
        self.lookback_bars = lookback_bars
        self.results = {}

        self.base_path = Path(__file__).parent.parent.parent.parent
        self.model_save_path = self.base_path / "saved_models" / "gold_optimized"
        self.model_save_path.mkdir(parents=True, exist_ok=True)

        logger.info("Gold Optimized Trainer initialized")

    def load_mt5_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Load data from MT5"""
        try:
            import MetaTrader5 as mt5

            if not mt5.initialize():
                logger.error("MT5 initialization failed")
                return None

            tf_map = {
                'M5': mt5.TIMEFRAME_M5,
                'M15': mt5.TIMEFRAME_M15,
                'M30': mt5.TIMEFRAME_M30,
                'H1': mt5.TIMEFRAME_H1,
                'H4': mt5.TIMEFRAME_H4,
                'D1': mt5.TIMEFRAME_D1
            }

            tf = tf_map.get(timeframe, mt5.TIMEFRAME_H1)
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, self.lookback_bars)

            if rates is None or len(rates) == 0:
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

    def load_multi_timeframe(self, symbol: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load multiple timeframes for MTF analysis"""
        df_h1 = self.load_mt5_data(symbol, 'H1')
        df_h4 = self.load_mt5_data(symbol, 'H4')
        df_d1 = self.load_mt5_data(symbol, 'D1')
        return df_h1, df_h4, df_d1

    def generate_comprehensive_features(self, df: pd.DataFrame,
                                          df_h4: Optional[pd.DataFrame] = None,
                                          df_d1: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate comprehensive feature set including MTF and macro proxies"""
        features = pd.DataFrame(index=df.index)

        # === PRICE ACTION (Enhanced) ===
        for period in [1, 2, 3, 5, 10, 20, 50]:
            features[f'returns_{period}'] = df['close'].pct_change(period)

        # Momentum
        features['momentum_5'] = df['close'] / df['close'].shift(5) - 1
        features['momentum_10'] = df['close'] / df['close'].shift(10) - 1
        features['momentum_20'] = df['close'] / df['close'].shift(20) - 1

        # Log returns and realized volatility
        log_ret = np.log(df['close'] / df['close'].shift(1))
        features['log_returns'] = log_ret
        features['realized_vol_5'] = log_ret.rolling(5).std() * np.sqrt(252 * 24)
        features['realized_vol_20'] = log_ret.rolling(20).std() * np.sqrt(252 * 24)
        features['vol_ratio'] = features['realized_vol_5'] / (features['realized_vol_20'] + 1e-10)

        # Range features
        features['high_low_range'] = (df['high'] - df['low']) / df['close']
        features['close_position'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-10)
        features['open_close_range'] = (df['close'] - df['open']) / df['close']

        # Candle patterns
        body = abs(df['close'] - df['open'])
        upper_wick = df['high'] - df[['open', 'close']].max(axis=1)
        lower_wick = df[['open', 'close']].min(axis=1) - df['low']
        total_range = df['high'] - df['low'] + 1e-10

        features['body_ratio'] = body / total_range
        features['upper_wick_ratio'] = upper_wick / total_range
        features['lower_wick_ratio'] = lower_wick / total_range
        features['doji'] = (features['body_ratio'] < 0.1).astype(int)
        features['hammer'] = ((features['lower_wick_ratio'] > 0.6) & (features['body_ratio'] < 0.3)).astype(int)
        features['shooting_star'] = ((features['upper_wick_ratio'] > 0.6) & (features['body_ratio'] < 0.3)).astype(int)

        # === MOVING AVERAGES (Extended) ===
        for period in [5, 9, 21, 50, 100, 200]:
            sma = df['close'].rolling(period).mean()
            ema = df['close'].ewm(span=period).mean()
            features[f'sma_{period}_dist'] = (df['close'] - sma) / sma
            features[f'ema_{period}_dist'] = (df['close'] - ema) / ema
            features[f'price_above_sma_{period}'] = (df['close'] > sma).astype(int)

        # Moving average slopes
        for period in [21, 50, 200]:
            sma = df['close'].rolling(period).mean()
            features[f'sma_{period}_slope_5'] = sma.pct_change(5)
            features[f'sma_{period}_slope_10'] = sma.pct_change(10)

        # EMA crossovers
        ema_9 = df['close'].ewm(span=9).mean()
        ema_21 = df['close'].ewm(span=21).mean()
        ema_50 = df['close'].ewm(span=50).mean()
        features['ema_9_21_cross'] = (ema_9 > ema_21).astype(int)
        features['ema_21_50_cross'] = (ema_21 > ema_50).astype(int)
        features['ema_9_21_dist'] = (ema_9 - ema_21) / ema_21

        # Golden/Death cross
        sma_50 = df['close'].rolling(50).mean()
        sma_200 = df['close'].rolling(200).mean()
        features['golden_cross'] = (sma_50 > sma_200).astype(int)
        features['golden_cross_dist'] = (sma_50 - sma_200) / sma_200
        features['golden_cross_recent'] = ((sma_50 > sma_200) & (sma_50.shift(5) <= sma_200.shift(5))).astype(int)

        # === MOMENTUM INDICATORS (Enhanced) ===
        # RSI with multiple periods
        for period in [7, 14, 21]:
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / (loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            features[f'rsi_{period}'] = rsi
            features[f'rsi_{period}_oversold'] = (rsi < 30).astype(int)
            features[f'rsi_{period}_overbought'] = (rsi > 70).astype(int)

        # RSI divergence
        rsi_14 = features['rsi_14']
        features['rsi_divergence'] = np.where(
            (df['close'] > df['close'].shift(10)) & (rsi_14 < rsi_14.shift(10)), -1,
            np.where((df['close'] < df['close'].shift(10)) & (rsi_14 > rsi_14.shift(10)), 1, 0)
        )

        # MACD
        ema_12 = df['close'].ewm(span=12).mean()
        ema_26 = df['close'].ewm(span=26).mean()
        macd = ema_12 - ema_26
        macd_signal = macd.ewm(span=9).mean()
        macd_hist = macd - macd_signal
        features['macd_norm'] = macd / df['close']
        features['macd_signal_norm'] = macd_signal / df['close']
        features['macd_hist_norm'] = macd_hist / df['close']
        features['macd_cross'] = (macd > macd_signal).astype(int)
        features['macd_hist_increasing'] = (macd_hist > macd_hist.shift(1)).astype(int)

        # Stochastic
        for period in [5, 14, 21]:
            lowest_low = df['low'].rolling(period).min()
            highest_high = df['high'].rolling(period).max()
            stoch_k = 100 * (df['close'] - lowest_low) / (highest_high - lowest_low + 1e-10)
            stoch_d = stoch_k.rolling(3).mean()
            features[f'stoch_k_{period}'] = stoch_k
            features[f'stoch_d_{period}'] = stoch_d
            features[f'stoch_cross_{period}'] = (stoch_k > stoch_d).astype(int)

        # Williams %R
        for period in [14, 21]:
            highest_high = df['high'].rolling(period).max()
            lowest_low = df['low'].rolling(period).min()
            features[f'williams_r_{period}'] = -100 * (highest_high - df['close']) / (highest_high - lowest_low + 1e-10)

        # CCI
        for period in [14, 20]:
            tp = (df['high'] + df['low'] + df['close']) / 3
            sma_tp = tp.rolling(period).mean()
            mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
            features[f'cci_{period}'] = (tp - sma_tp) / (0.015 * mad + 1e-10)

        # === VOLATILITY (Enhanced) ===
        # ATR
        for period in [7, 14, 21]:
            tr1 = df['high'] - df['low']
            tr2 = abs(df['high'] - df['close'].shift(1))
            tr3 = abs(df['low'] - df['close'].shift(1))
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr = tr.rolling(period).mean()
            features[f'atr_{period}_pct'] = atr / df['close']
            features[f'atr_{period}_sma'] = atr / atr.rolling(50).mean()

        # ATR expansion/contraction
        atr_14 = features['atr_14_pct']
        features['atr_expansion'] = (atr_14 > atr_14.rolling(20).mean()).astype(int)
        features['atr_percentile'] = atr_14.rolling(100).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])

        # Bollinger Bands
        for period in [20]:
            sma = df['close'].rolling(period).mean()
            std = df['close'].rolling(period).std()
            upper = sma + 2 * std
            lower = sma - 2 * std
            features[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower + 1e-10)
            features[f'bb_width_{period}'] = (upper - lower) / sma
            features[f'bb_squeeze_{period}'] = (features[f'bb_width_{period}'] < features[f'bb_width_{period}'].rolling(50).quantile(0.2)).astype(int)

        # Keltner Channels
        ema_20 = df['close'].ewm(span=20).mean()
        atr_10 = features['atr_14_pct'] * df['close']
        kc_upper = ema_20 + 2 * atr_10
        kc_lower = ema_20 - 2 * atr_10
        features['kc_position'] = (df['close'] - kc_lower) / (kc_upper - kc_lower + 1e-10)

        # === TREND (Enhanced) ===
        # ADX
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
            adx = dx.rolling(period).mean()
            features[f'adx_{period}'] = adx
            features[f'plus_di_{period}'] = plus_di
            features[f'minus_di_{period}'] = minus_di
            features[f'di_cross_{period}'] = (plus_di > minus_di).astype(int)
            features[f'trend_strength_{period}'] = adx * features[f'di_cross_{period}'].replace(0, -1)

        # Aroon
        for period in [14, 25]:
            aroon_up = 100 * df['high'].rolling(period).apply(lambda x: (period - x.argmax()) / period)
            aroon_down = 100 * df['low'].rolling(period).apply(lambda x: (period - x.argmin()) / period)
            features[f'aroon_up_{period}'] = aroon_up
            features[f'aroon_down_{period}'] = aroon_down
            features[f'aroon_osc_{period}'] = aroon_up - aroon_down

        # === VOLUME (Enhanced) ===
        if 'volume' in df.columns and df['volume'].sum() > 0:
            vol = df['volume']
            vol_sma_20 = vol.rolling(20).mean()
            features['volume_ratio'] = vol / (vol_sma_20 + 1)
            features['volume_trend'] = vol.rolling(5).mean() / (vol_sma_20 + 1)
            features['volume_spike'] = (vol > 2 * vol_sma_20).astype(int)

            # OBV
            obv = (np.sign(df['close'].diff()) * vol).cumsum()
            features['obv_slope_5'] = obv.pct_change(5)
            features['obv_slope_20'] = obv.pct_change(20)

            # Volume-weighted features
            features['vwap_dist'] = (df['close'] - (df['close'] * vol).rolling(20).sum() / vol.rolling(20).sum()) / df['close']

            # Money Flow Index
            tp = (df['high'] + df['low'] + df['close']) / 3
            mf = tp * vol
            pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
            neg_mf = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
            features['mfi'] = 100 - (100 / (1 + pos_mf / (neg_mf + 1e-10)))

        # === GOLD-SPECIFIC ROUND NUMBERS ===
        price = df['close']
        current_price = price.iloc[-1] if len(price) > 0 else 2000

        # Dynamic round numbers based on current price range
        base_levels = list(range(1700, 3100, 50))

        distances = []
        for level in base_levels:
            distances.append(abs(price - level))

        min_dist = pd.concat(distances, axis=1).min(axis=1)
        features['dist_to_round'] = min_dist / price
        features['at_round_number'] = (min_dist < 5).astype(int)

        # Nearest support/resistance
        for level in base_levels:
            if abs(current_price - level) < 200:
                features[f'above_{level}'] = (price > level).astype(int)
                features[f'dist_{level}'] = (price - level) / price

        # === SESSION FEATURES ===
        if isinstance(df.index, pd.DatetimeIndex):
            hour = df.index.hour
            dow = df.index.dayofweek
            month = df.index.month

            # Sessions
            features['asian'] = ((hour >= 0) & (hour < 8)).astype(int)
            features['london'] = ((hour >= 8) & (hour < 16)).astype(int)
            features['ny'] = ((hour >= 13) & (hour < 21)).astype(int)
            features['overlap'] = ((hour >= 13) & (hour < 16)).astype(int)

            # London Fix (10:30 and 15:00)
            features['london_fix'] = (((hour == 10) | (hour == 15)) & (dow < 5)).astype(int)

            # COMEX
            features['comex'] = ((hour >= 13) & (hour < 19)).astype(int)

            # Cyclical
            features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
            features['dow_sin'] = np.sin(2 * np.pi * dow / 5)
            features['dow_cos'] = np.cos(2 * np.pi * dow / 5)
            features['month_sin'] = np.sin(2 * np.pi * month / 12)
            features['month_cos'] = np.cos(2 * np.pi * month / 12)

            # Seasonal
            features['q1'] = (month <= 3).astype(int)
            features['q4'] = (month >= 10).astype(int)
            features['summer'] = ((month >= 6) & (month <= 8)).astype(int)

        # === MACRO PROXIES (Using price patterns) ===
        # DXY proxy: inverse correlation with gold
        features['gold_20d_trend'] = df['close'].pct_change(20)
        features['gold_50d_trend'] = df['close'].pct_change(50)

        # Volatility regime (VIX proxy)
        vol_20 = log_ret.rolling(20).std() * np.sqrt(252 * 24)
        vol_percentile = vol_20.rolling(100).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
        features['vol_regime'] = vol_percentile
        features['high_vol_regime'] = (vol_percentile > 0.8).astype(int)
        features['low_vol_regime'] = (vol_percentile < 0.2).astype(int)

        # Safe haven proxy (big moves after drops)
        features['fear_proxy'] = (df['close'].pct_change(5) > 0.02).astype(int)

        # === MULTI-TIMEFRAME FEATURES ===
        if df_h4 is not None and len(df_h4) > 50:
            h4_sma_50 = df_h4['close'].rolling(50).mean()
            h4_trend = (df_h4['close'] > h4_sma_50).astype(int)
            h4_trend = h4_trend.reindex(df.index, method='ffill')
            features['h4_trend'] = h4_trend

            h4_rsi = self._calc_rsi(df_h4['close'], 14)
            h4_rsi = h4_rsi.reindex(df.index, method='ffill')
            features['h4_rsi'] = h4_rsi

        if df_d1 is not None and len(df_d1) > 50:
            d1_sma_50 = df_d1['close'].rolling(50).mean()
            d1_trend = (df_d1['close'] > d1_sma_50).astype(int)
            d1_trend = d1_trend.reindex(df.index, method='ffill')
            features['d1_trend'] = d1_trend

            d1_rsi = self._calc_rsi(df_d1['close'], 14)
            d1_rsi = d1_rsi.reindex(df.index, method='ffill')
            features['d1_rsi'] = d1_rsi

        # Clean up
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.ffill().fillna(0)
        features = features.iloc[200:]

        return features

    def _calc_rsi(self, series, period=14):
        """Calculate RSI"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def create_advanced_labels(self, df: pd.DataFrame, horizon: int = 5) -> pd.Series:
        """Create labels with volatility-adjusted thresholds"""
        # ATR for dynamic thresholds
        tr = pd.concat([
            df['high'] - df['low'],
            abs(df['high'] - df['close'].shift(1)),
            abs(df['low'] - df['close'].shift(1))
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()

        # Volatility percentile
        vol_pct = atr.rolling(100).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])

        labels = pd.Series(index=df.index, dtype=float)

        for i in range(len(df) - horizon):
            entry = df['close'].iloc[i]
            curr_atr = atr.iloc[i]
            curr_vol = vol_pct.iloc[i] if not pd.isna(vol_pct.iloc[i]) else 0.5

            if pd.isna(curr_atr):
                continue

            # Adjust thresholds based on volatility
            # Higher vol = wider stops, lower vol = tighter stops
            vol_mult = 0.7 + 0.6 * curr_vol  # 0.7 to 1.3

            tp = entry + 1.5 * curr_atr * vol_mult
            sl = entry - 1.0 * curr_atr * vol_mult

            future_highs = df['high'].iloc[i+1:i+horizon+1]
            future_lows = df['low'].iloc[i+1:i+horizon+1]

            if len(future_highs) == 0:
                continue

            tp_hit = (future_highs >= tp).any()
            sl_hit = (future_lows <= sl).any()

            if tp_hit and not sl_hit:
                labels.iloc[i] = 1
            elif sl_hit and not tp_hit:
                labels.iloc[i] = 0
            elif tp_hit and sl_hit:
                # First hit wins
                for j in range(len(future_highs)):
                    if future_highs.iloc[j] >= tp:
                        labels.iloc[i] = 1
                        break
                    if future_lows.iloc[j] <= sl:
                        labels.iloc[i] = 0
                        break
            else:
                # Use final return
                final = df['close'].iloc[min(i+horizon, len(df)-1)]
                labels.iloc[i] = 1 if final > entry else 0

        return labels.dropna().astype(int)

    def train_symbol(self, symbol: str = 'XAUUSD') -> Optional[Dict]:
        """Train optimized model for symbol"""
        logger.info(f"\n{'='*60}")
        logger.info(f"OPTIMIZED TRAINING: {symbol}")
        logger.info(f"{'='*60}")

        # Load multi-timeframe data
        df_h1, df_h4, df_d1 = self.load_multi_timeframe(symbol)

        if df_h1 is None or len(df_h1) < 1000:
            logger.warning(f"Insufficient H1 data for {symbol}")
            return None

        # Generate features
        features = self.generate_comprehensive_features(df_h1, df_h4, df_d1)
        labels = self.create_advanced_labels(df_h1)

        # Align
        common_idx = features.index.intersection(labels.index)
        X = features.loc[common_idx]
        y = labels.loc[common_idx]

        valid_mask = ~X.isna().any(axis=1) & ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]

        logger.info(f"Dataset: {len(X)} samples, {len(X.columns)} features")

        # Feature selection
        n_features = min(100, len(X.columns))
        mi_scores = mutual_info_classif(X, y, random_state=42)
        top_idx = np.argsort(mi_scores)[-n_features:]
        top_features = X.columns[top_idx].tolist()
        X = X[top_features]

        logger.info(f"Selected {len(top_features)} features")
        logger.info(f"Top 10: {top_features[-10:]}")

        # Time-based split
        split = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y.iloc[:split], y.iloc[split:]

        # Scale
        scaler = RobustScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        # === Train Models ===
        results = {}

        # XGBoost (Tuned for gold)
        logger.info("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=800,
            max_depth=7,
            learning_rate=0.02,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            eval_metric='logloss'
        )
        xgb_model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)], verbose=False)
        xgb_pred = xgb_model.predict(X_val_s)
        xgb_proba = xgb_model.predict_proba(X_val_s)
        xgb_acc = accuracy_score(y_val, xgb_pred)
        results['xgb'] = {'model': xgb_model, 'acc': xgb_acc, 'proba': xgb_proba}
        logger.info(f"  XGBoost: {xgb_acc:.4f}")

        # LightGBM
        logger.info("Training LightGBM...")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=800,
            max_depth=9,
            learning_rate=0.02,
            num_leaves=60,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1
        )
        lgb_model.fit(X_train_s, y_train, eval_set=[(X_val_s, y_val)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        lgb_pred = lgb_model.predict(X_val_s)
        lgb_proba = lgb_model.predict_proba(X_val_s)
        lgb_acc = accuracy_score(y_val, lgb_pred)
        results['lgb'] = {'model': lgb_model, 'acc': lgb_acc, 'proba': lgb_proba}
        logger.info(f"  LightGBM: {lgb_acc:.4f}")

        # Random Forest
        logger.info("Training Random Forest...")
        rf_model = RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train_s, y_train)
        rf_pred = rf_model.predict(X_val_s)
        rf_proba = rf_model.predict_proba(X_val_s)
        rf_acc = accuracy_score(y_val, rf_pred)
        results['rf'] = {'model': rf_model, 'acc': rf_acc, 'proba': rf_proba}
        logger.info(f"  Random Forest: {rf_acc:.4f}")

        # Gradient Boosting
        logger.info("Training Gradient Boosting...")
        gb_model = GradientBoostingClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.85,
            min_samples_split=10,
            random_state=42
        )
        gb_model.fit(X_train_s, y_train)
        gb_pred = gb_model.predict(X_val_s)
        gb_proba = gb_model.predict_proba(X_val_s)
        gb_acc = accuracy_score(y_val, gb_pred)
        results['gb'] = {'model': gb_model, 'acc': gb_acc, 'proba': gb_proba}
        logger.info(f"  Gradient Boosting: {gb_acc:.4f}")

        # === Weighted Ensemble ===
        accs = np.array([xgb_acc, lgb_acc, rf_acc, gb_acc])
        weights = accs / accs.sum()

        ensemble_proba = (
            weights[0] * xgb_proba +
            weights[1] * lgb_proba +
            weights[2] * rf_proba +
            weights[3] * gb_proba
        )
        ensemble_pred = (ensemble_proba[:, 1] > 0.5).astype(int)
        ensemble_acc = accuracy_score(y_val, ensemble_pred)
        logger.info(f"  Ensemble: {ensemble_acc:.4f}")

        # === Confidence Analysis ===
        logger.info("\nConfidence Analysis:")
        conf_results = {}
        for thresh in [0.55, 0.60, 0.65, 0.70, 0.75]:
            conf = np.maximum(ensemble_proba[:, 0], ensemble_proba[:, 1])
            mask = conf >= thresh
            if mask.sum() > 10:
                acc = accuracy_score(y_val[mask], ensemble_pred[mask])
                cov = mask.sum() / len(y_val)
                conf_results[f'{int(thresh*100)}%'] = {'acc': acc, 'coverage': cov}
                logger.info(f"  >= {thresh:.0%}: Acc={acc:.2%}, Coverage={cov:.1%}")

        # Save models
        symbol_path = self.model_save_path / symbol.lower()
        symbol_path.mkdir(exist_ok=True)

        joblib.dump(xgb_model, symbol_path / f'{symbol.lower()}_xgb.joblib')
        joblib.dump(lgb_model, symbol_path / f'{symbol.lower()}_lgb.joblib')
        joblib.dump(rf_model, symbol_path / f'{symbol.lower()}_rf.joblib')
        joblib.dump(gb_model, symbol_path / f'{symbol.lower()}_gb.joblib')
        joblib.dump(scaler, symbol_path / f'{symbol.lower()}_scaler.joblib')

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
            'confidence_analysis': conf_results,
            'trained_at': datetime.now().isoformat()
        }

        with open(symbol_path / f'{symbol.lower()}_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Models saved to {symbol_path}")

        return metadata

    def train_all_gold(self):
        """Train all gold symbols"""
        symbols = ['XAUUSD', 'XAUEUR', 'XAUGBP', 'XAUAUD', 'XAUCHF']
        all_results = {}

        for symbol in symbols:
            try:
                result = self.train_symbol(symbol)
                if result:
                    all_results[symbol] = result
            except Exception as e:
                logger.error(f"Error training {symbol}: {e}")

        # Summary
        self.print_summary(all_results)
        return all_results

    def print_summary(self, results: Dict):
        """Print summary"""
        print("\n" + "="*70)
        print("GOLD OPTIMIZED TRAINING SUMMARY")
        print("="*70)

        print(f"\n{'Symbol':<12} {'XGB':<10} {'LGB':<10} {'RF':<10} {'GB':<10} {'Ensemble':<10}")
        print("-"*62)

        total = 0
        count = 0

        for symbol, data in results.items():
            xgb = data.get('xgb_acc', 0) * 100
            lgb = data.get('lgb_acc', 0) * 100
            rf = data.get('rf_acc', 0) * 100
            gb = data.get('gb_acc', 0) * 100
            ens = data.get('ensemble_acc', 0) * 100

            print(f"{symbol:<12} {xgb:<10.2f} {lgb:<10.2f} {rf:<10.2f} {gb:<10.2f} {ens:<10.2f}")
            total += ens
            count += 1

        print("-"*62)
        if count > 0:
            avg = total / count
            print(f"{'AVERAGE':<12} {'':<10} {'':<10} {'':<10} {'':<10} {avg:<10.2f}")

            print("\n" + "="*70)
            if avg >= 55:
                print(f"TARGET REACHED: {avg:.2f}% >= 55%")
            else:
                print(f"TARGET NOT REACHED: {avg:.2f}% < 55%")
            print("="*70)


def main():
    trainer = GoldOptimizedTrainer(lookback_bars=50000)
    results = trainer.train_all_gold()
    return results


if __name__ == "__main__":
    main()
