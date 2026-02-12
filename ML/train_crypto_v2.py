"""
train_crypto_v2.py - IA Expert Crypto Trading Model
=====================================================
Self-contained training pipeline with 160+ crypto-specific features,
binary triple-barrier labeling, walk-forward validation, and ensemble models.

Architecture based on train_forex_expert.py with crypto adaptations:
- 4 assets: BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT
- Binance API data fetch + CSV cache
- No forex sessions/killzones/carry trade/spread/COT
- Crypto-specific: funding rate proxy, whale activity, 24/7 weekend flag
- Binary labels (BUY/SELL), symmetric TP/SL
- Walk-forward validation, feature selection, confidence analysis

Models saved to: ML/saved_models/crypto_expert/
Data source: Binance API -> ML/data/crypto/{SYMBOL}_15m.csv
"""

import os
import sys
import json
import warnings
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("[WARN] xgboost not installed - skipping XGBoost model")

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("[WARN] lightgbm not installed - skipping LightGBM model")

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers, callbacks
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False
    print("[WARN] tensorflow not installed - skipping neural net models")

warnings.filterwarnings('ignore')

# ===========================================================================
# Configuration
# ===========================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "crypto")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models", "crypto_expert")

CRYPTO_ASSETS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]

SEQUENCE_LENGTH = 30
TP_MULTIPLIER = 1.5
SL_MULTIPLIER = 1.5
MAX_HOLDING = 10
FEATURE_SELECTION_K = 50
CORRELATION_THRESHOLD = 0.95
WALK_FORWARD_SPLITS = 5

# Round number levels per asset
ROUND_NUMBERS = {
    "BTCUSDT": (1000.0, 500.0),   # $1000 / $500
    "ETHUSDT": (100.0, 50.0),     # $100 / $50
    "SOLUSDT": (10.0, 5.0),       # $10 / $5
    "XRPUSDT": (0.10, 0.05),      # $0.10 / $0.05
}


# ===========================================================================
# Data Collection (Binance API + CSV cache)
# ===========================================================================
class CryptoDataFetcher:
    """Fetches crypto OHLCV data from Binance API with CSV caching."""

    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def fetch_binance(self, symbol, interval='15m', lookback_days=365):
        """Fetch klines from Binance API (public, no auth needed)."""
        try:
            from binance.client import Client
            client = Client("", "")  # Public endpoints, no auth needed

            start_date = datetime.now() - timedelta(days=lookback_days)
            print(f"  Fetching {symbol} {interval} from Binance ({lookback_days} days)...")

            klines = client.get_historical_klines(
                symbol=symbol,
                interval=interval,
                start_str=start_date.strftime('%d %b %Y'),
                end_str=datetime.now().strftime('%d %b %Y')
            )

            if not klines:
                print(f"  [WARN] No data from Binance for {symbol}")
                return None

            df = pd.DataFrame(klines, columns=[
                'open_time', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])

            df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume', 'quote_volume']:
                df[col] = df[col].astype(float)
            df['trades'] = df['trades'].astype(int)

            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume',
                      'quote_volume', 'trades']].copy()

            # Save to CSV cache
            filepath = os.path.join(self.data_dir, f"{symbol}_15m.csv")
            df.to_csv(filepath, index=False)
            print(f"    -> {len(df)} bars fetched and cached")
            return df

        except ImportError:
            print("  [WARN] python-binance not installed. Run: pip install python-binance")
            return None
        except Exception as e:
            print(f"  [ERROR] Binance fetch failed for {symbol}: {e}")
            return None

    def load_or_fetch(self, symbol, interval='15m', lookback_days=365):
        """Load from CSV cache or fetch from Binance."""
        # Try per-symbol CSV cache first
        filepath = os.path.join(self.data_dir, f"{symbol}_15m.csv")
        if os.path.exists(filepath):
            print(f"  Loading cached {filepath}...")
            df = pd.read_csv(filepath)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            print(f"    -> {len(df)} bars loaded from cache")
            return df

        # Try Binance fetch
        df = self.fetch_binance(symbol, interval, lookback_days)
        if df is not None:
            return df

        # Fallback: try legacy expert_training_data.csv
        legacy_path = os.path.join(self.data_dir, "expert_training_data.csv")
        if os.path.exists(legacy_path):
            print(f"  [FALLBACK] Loading {symbol} from expert_training_data.csv...")
            legacy_df = pd.read_csv(legacy_path)
            if 'symbol' in legacy_df.columns:
                df = legacy_df[legacy_df['symbol'] == symbol].copy()
                if len(df) > 0:
                    print(f"    -> {len(df)} bars from legacy data")
                    return df

        print(f"  [ERROR] No data available for {symbol}")
        return None

    def ensure_all_data(self, lookback_days=365):
        """Ensure data exists for all crypto assets."""
        for symbol in CRYPTO_ASSETS:
            self.load_or_fetch(symbol, lookback_days=lookback_days)


# ===========================================================================
# Phase 1: CryptoExpertIndicators
# ===========================================================================
class CryptoExpertIndicators:
    """
    Generates 160+ crypto-specific features.
    No forex sessions, killzones, carry trade, spread, or COT proxy.
    Adds: funding rate proxy, whale activity, round numbers, 24/7 flags.
    """

    @staticmethod
    def _safe(series):
        return series.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

    # --- Static indicator helpers ---

    @staticmethod
    def rsi(close, period=14):
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return (100 - 100 / (1 + rs)).fillna(50)

    @staticmethod
    def stochastic(high, low, close, k_period=14, d_period=3):
        lowest = low.rolling(k_period).min()
        highest = high.rolling(k_period).max()
        denom = (highest - lowest).replace(0, np.nan)
        k = 100 * (close - lowest) / denom
        d = k.rolling(d_period).mean()
        return k.fillna(50), d.fillna(50)

    @staticmethod
    def macd(close, fast=12, slow=26, signal=9):
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(close, period=20, std_mult=2):
        middle = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = middle + std_mult * std
        lower = middle - std_mult * std
        pct = (close - lower) / (upper - lower).replace(0, np.nan)
        width = (upper - lower) / middle.replace(0, np.nan)
        return upper, middle, lower, pct.fillna(0.5), width.fillna(0)

    @staticmethod
    def ema(close, span):
        return close.ewm(span=span, adjust=False).mean()

    @staticmethod
    def sma(close, period):
        return close.rolling(period).mean()

    @staticmethod
    def atr(high, low, close, period=14):
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(period).mean().bfill()

    @staticmethod
    def williams_r(high, low, close, period=14):
        highest = high.rolling(period).max()
        lowest = low.rolling(period).min()
        denom = (highest - lowest).replace(0, np.nan)
        wr = -100 * (highest - close) / denom
        return wr.fillna(-50)

    @staticmethod
    def cci(high, low, close, period=20):
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(period).mean()
        mad = tp.rolling(period).std() * 0.7979
        return ((tp - sma_tp) / (0.015 * mad).replace(0, np.nan)).fillna(0)

    @staticmethod
    def adx(high, low, close, period=14):
        plus_dm = high.diff().clip(lower=0)
        minus_dm = (-low.diff()).clip(lower=0)
        mask = plus_dm > minus_dm
        plus_dm = plus_dm.where(mask, 0)
        minus_dm = minus_dm.where(~mask, 0)
        atr_val = CryptoExpertIndicators.atr(high, low, close, period)
        plus_di = 100 * plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr_val.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr_val.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx_val = dx.ewm(alpha=1/period, min_periods=period).mean()
        return adx_val.fillna(25), plus_di.fillna(0), minus_di.fillna(0)

    @staticmethod
    def mfi(high, low, close, volume, period=14):
        tp = (high + low + close) / 3
        raw_mf = tp * volume
        pos_mf = raw_mf.where(tp > tp.shift(1), 0).rolling(period).sum()
        neg_mf = raw_mf.where(tp <= tp.shift(1), 0).rolling(period).sum()
        ratio = pos_mf / neg_mf.replace(0, np.nan)
        return (100 - 100 / (1 + ratio)).fillna(50)

    @staticmethod
    def obv(close, volume):
        direction = np.sign(close.diff()).fillna(0)
        return (direction * volume).cumsum()

    # -------------------------------------------------------------------
    # 1A. Base Indicators (~30 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _base_indicators(df):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1.0, index=df.index)
        if volume.sum() == 0:
            volume = pd.Series(1.0, index=df.index)

        result['rsi_7'] = CryptoExpertIndicators.rsi(close, 7)
        result['rsi_14'] = CryptoExpertIndicators.rsi(close, 14)
        result['rsi_21'] = CryptoExpertIndicators.rsi(close, 21)

        result['stoch_k'], result['stoch_d'] = CryptoExpertIndicators.stochastic(high, low, close)

        macd_line, macd_sig, macd_hist = CryptoExpertIndicators.macd(close)
        result['macd'] = macd_line
        result['macd_signal'] = macd_sig
        result['macd_histogram'] = macd_hist

        bb_upper, bb_middle, bb_lower, bb_pct, bb_width = CryptoExpertIndicators.bollinger_bands(close)
        result['bb_upper'] = bb_upper
        result['bb_middle'] = bb_middle
        result['bb_lower'] = bb_lower
        result['bb_percent'] = bb_pct
        result['bb_width'] = bb_width

        for span in [8, 13, 21, 55, 200]:
            ema_val = CryptoExpertIndicators.ema(close, span)
            result[f'ema_{span}'] = ema_val
            result[f'price_vs_ema_{span}'] = (close - ema_val) / ema_val.replace(0, np.nan)

        result['atr_14'] = CryptoExpertIndicators.atr(high, low, close, 14)
        result['atr_7'] = CryptoExpertIndicators.atr(high, low, close, 7)
        result['atr_percent'] = result['atr_14'] / close.replace(0, np.nan)

        result['williams_r'] = CryptoExpertIndicators.williams_r(high, low, close)
        result['cci'] = CryptoExpertIndicators.cci(high, low, close)
        adx_val, plus_di, minus_di = CryptoExpertIndicators.adx(high, low, close)
        result['adx'] = adx_val
        result['adx_plus_di'] = plus_di
        result['adx_minus_di'] = minus_di

        result['momentum_5'] = close.pct_change(5)
        result['momentum_10'] = close.pct_change(10)
        result['momentum_20'] = close.pct_change(20)

        return result

    # -------------------------------------------------------------------
    # 1B. Smart Money Features (~16 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _smart_money_features(df, atr):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        lookback = 5

        rolling_high = high.rolling(lookback).max()
        rolling_low = low.rolling(lookback).min()
        prev_rolling_high = rolling_high.shift(lookback)
        prev_rolling_low = rolling_low.shift(lookback)

        result['higher_high'] = (rolling_high > prev_rolling_high).astype(float)
        result['lower_low'] = (rolling_low < prev_rolling_low).astype(float)
        result['higher_low'] = (rolling_low > prev_rolling_low).astype(float)
        result['lower_high'] = (rolling_high < prev_rolling_high).astype(float)

        body = (close - df['open']).abs()
        big_move = body > 1.5 * atr
        bull_candle = close > df['open']
        bear_candle = close < df['open']

        result['bull_ob'] = (big_move & bull_candle).astype(float)
        result['bear_ob'] = (big_move & bear_candle).astype(float)

        gap_up = low - high.shift(2)
        gap_down = low.shift(2) - high
        safe_atr = atr.replace(0, np.nan)
        result['fvg_bull'] = (gap_up / safe_atr).clip(-5, 5).fillna(0)
        result['fvg_bear'] = (gap_down / safe_atr).clip(-5, 5).fillna(0)

        for period in [20, 50]:
            rh = high.rolling(period).max()
            rl = low.rolling(period).min()
            result[f'dist_high_{period}'] = ((close - rh) / safe_atr).fillna(0)
            result[f'dist_low_{period}'] = ((close - rl) / safe_atr).fillna(0)

        swing_high = high.rolling(lookback, center=False).max()
        swing_low = low.rolling(lookback, center=False).min()
        prev_swing_high = swing_high.shift(lookback)
        prev_swing_low = swing_low.shift(lookback)

        bos_bull = (close > prev_swing_high).astype(float)
        bos_bear = (close < prev_swing_low).astype(float)
        result['bos_bull'] = bos_bull
        result['bos_bear'] = bos_bear
        result['choch_bull'] = (bos_bull.diff() > 0).astype(float)
        result['choch_bear'] = (bos_bear.diff() > 0).astype(float)

        return result

    # -------------------------------------------------------------------
    # 1C. Price Action Features (~12 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _price_action_features(df, atr):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        open_ = df['open']
        safe_atr = atr.replace(0, np.nan)

        pivot = (high.shift(1) + low.shift(1) + close.shift(1)) / 3
        r1 = 2 * pivot - low.shift(1)
        s1 = 2 * pivot - high.shift(1)
        result['pivot_dist'] = ((close - pivot) / safe_atr).fillna(0)
        result['r1_dist'] = ((close - r1) / safe_atr).fillna(0)
        result['s1_dist'] = ((close - s1) / safe_atr).fillna(0)

        ema20 = CryptoExpertIndicators.ema(close, 20)
        ema50 = CryptoExpertIndicators.ema(close, 50)
        result['ema20_slope'] = ((ema20 - ema20.shift(5)) / safe_atr).fillna(0)
        result['ema50_slope'] = ((ema50 - ema50.shift(5)) / safe_atr).fillna(0)

        full_range = (high - low).replace(0, np.nan)
        body = (close - open_).abs()
        body_ratio = body / full_range
        upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
        lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low

        is_small_body = body_ratio < 0.3
        result['pin_bar_bull'] = (is_small_body & (lower_wick / full_range > 0.6)).astype(float)
        result['pin_bar_bear'] = (is_small_body & (upper_wick / full_range > 0.6)).astype(float)

        prev_body = (close.shift(1) - open_.shift(1))
        curr_body = (close - open_)
        result['engulfing_bull'] = (
            (prev_body < 0) & (curr_body > 0) &
            (open_ < close.shift(1)) & (close > open_.shift(1))
        ).astype(float)
        result['engulfing_bear'] = (
            (prev_body > 0) & (curr_body < 0) &
            (open_ > close.shift(1)) & (close < open_.shift(1))
        ).astype(float)

        result['inside_bar'] = (
            (high < high.shift(1)) & (low > low.shift(1))
        ).astype(float)
        result['outside_bar'] = (
            (high > high.shift(1)) & (low < low.shift(1))
        ).astype(float)

        result['body_ratio'] = body_ratio.fillna(0.5)

        return result

    # -------------------------------------------------------------------
    # 1D. Volume & Momentum Features (~10 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _volume_momentum_features(df, atr):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1.0, index=df.index)
        safe_atr = atr.replace(0, np.nan)

        obv_val = CryptoExpertIndicators.obv(close, volume)
        result['obv'] = obv_val
        result['obv_slope'] = (obv_val - obv_val.shift(14)).fillna(0)

        vol_sma = volume.rolling(20).mean().replace(0, np.nan)
        result['volume_ratio'] = (volume / vol_sma).fillna(1)

        result['mfi'] = CryptoExpertIndicators.mfi(high, low, close, volume)

        tp = (high + low + close) / 3
        cum_vol = volume.cumsum().replace(0, np.nan)
        vwap = (tp * volume).cumsum() / cum_vol
        result['vwap_deviation'] = ((close - vwap) / safe_atr).fillna(0)

        rsi_14 = CryptoExpertIndicators.rsi(close, 14)
        price_dir = np.sign(close - close.shift(14))
        rsi_dir = np.sign(rsi_14 - rsi_14.shift(14))
        result['rsi_divergence'] = (price_dir != rsi_dir).astype(float)

        mom = close.pct_change(5)
        result['momentum_accel'] = (mom - mom.shift(5)).fillna(0)

        result['vol_price_corr'] = volume.rolling(20).corr(close).fillna(0)

        direction = np.sign(close - close.shift(1)).fillna(0)
        cvd = (direction * volume).cumsum()
        result['cvd'] = cvd

        result['volume_spike'] = (volume > 2 * vol_sma.fillna(volume)).astype(float)

        return result

    # -------------------------------------------------------------------
    # 1E. Volatility Regime Features (~5 features, no spread)
    # -------------------------------------------------------------------
    @staticmethod
    def _volatility_regime_features(df, atr):
        result = pd.DataFrame(index=df.index)
        close = df['close']

        atr_min = atr.rolling(100, min_periods=20).min()
        atr_max = atr.rolling(100, min_periods=20).max()
        atr_range = (atr_max - atr_min).replace(0, np.nan)
        result['atr_percentile'] = ((atr - atr_min) / atr_range).fillna(0.5)

        _, _, _, _, bb_width = CryptoExpertIndicators.bollinger_bands(close)
        bbw_min = bb_width.rolling(100, min_periods=20).min()
        bbw_max = bb_width.rolling(100, min_periods=20).max()
        bbw_range = (bbw_max - bbw_min).replace(0, np.nan)
        result['bb_width_percentile'] = ((bb_width - bbw_min) / bbw_range).fillna(0.5)

        atr_pct = result['atr_percentile']
        result['vol_regime'] = pd.cut(
            atr_pct, bins=[-0.01, 0.25, 0.5, 0.75, 1.01],
            labels=[0, 1, 2, 3]
        ).astype(float).fillna(1)

        log_ret = np.log(close / close.shift(1))
        result['hist_volatility'] = log_ret.rolling(20).std().fillna(0)

        result['vol_change'] = (atr / atr.shift(10).replace(0, np.nan) - 1).fillna(0)

        return result

    # -------------------------------------------------------------------
    # 1F. Multi-Timeframe Features (~5 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _multi_timeframe_features(df, atr):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        safe_atr = atr.replace(0, np.nan)

        # Proxy MTF: 15m base -> 1H(4), 4H(16), Daily(96)
        ema_1h = CryptoExpertIndicators.ema(close, 4)
        ema_4h = CryptoExpertIndicators.ema(close, 16)
        ema_daily = CryptoExpertIndicators.ema(close, 96)

        result['trend_1h'] = np.sign(close - ema_1h).fillna(0)
        result['trend_4h'] = np.sign(close - ema_4h).fillna(0)
        result['trend_daily'] = np.sign(close - ema_daily).fillna(0)

        result['mtf_alignment'] = (
            result['trend_1h'] + result['trend_4h'] + result['trend_daily']
        ) / 3

        result['dist_daily_ema'] = ((close - ema_daily) / safe_atr).fillna(0)

        return result

    # -------------------------------------------------------------------
    # 1G. Confluence Scores (~5 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _confluence_scores(df, result_df, atr):
        conf = pd.DataFrame(index=df.index)
        close = df['close']

        ema_8 = result_df.get('ema_8', close)
        ema_21 = result_df.get('ema_21', close)
        ema_55 = result_df.get('ema_55', close)
        adx_val = result_df.get('adx', pd.Series(25, index=df.index))
        mtf = result_df.get('mtf_alignment', pd.Series(0, index=df.index))

        ema_align = (np.sign(ema_8 - ema_21) + np.sign(ema_21 - ema_55)) / 2
        adx_factor = (adx_val / 50).clip(0, 1)
        conf['cf_trend'] = (ema_align * 0.4 + mtf * 0.3 + adx_factor * 0.3).fillna(0)

        rsi_14 = result_df.get('rsi_14', pd.Series(50, index=df.index))
        macd_hist = result_df.get('macd_histogram', pd.Series(0, index=df.index))
        mom = result_df.get('momentum_10', pd.Series(0, index=df.index))

        rsi_norm = (rsi_14 - 50) / 50
        macd_norm = np.sign(macd_hist)
        mom_norm = np.sign(mom)
        conf['cf_momentum'] = (rsi_norm * 0.4 + macd_norm * 0.3 + mom_norm * 0.3).fillna(0)

        obv_slope = result_df.get('obv_slope', pd.Series(0, index=df.index))
        vol_ratio = result_df.get('volume_ratio', pd.Series(1, index=df.index))
        mfi_val = result_df.get('mfi', pd.Series(50, index=df.index))

        obv_dir = np.sign(obv_slope)
        vol_factor = (vol_ratio - 1).clip(-1, 1)
        mfi_norm = (mfi_val - 50) / 50
        conf['cf_volume'] = (obv_dir * 0.4 + vol_factor * 0.3 + mfi_norm * 0.3).fillna(0)

        conf['cf_setup_quality'] = (
            conf['cf_trend'].abs() * 0.4 +
            conf['cf_momentum'].abs() * 0.3 +
            conf['cf_volume'].abs() * 0.3
        )

        conf['cf_direction'] = np.sign(
            conf['cf_trend'] + conf['cf_momentum'] + conf['cf_volume']
        ).fillna(0)

        return conf

    # -------------------------------------------------------------------
    # 1H. Crypto-Specific Features (~20 features)
    # -------------------------------------------------------------------
    @staticmethod
    def _crypto_specific_features(df, atr, symbol="BTCUSDT"):
        result = pd.DataFrame(index=df.index)
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume'] if 'volume' in df.columns else pd.Series(1.0, index=df.index)
        safe_atr = atr.replace(0, np.nan)

        # Parse time
        hour = None
        dow = None
        if hasattr(df.index, 'hour'):
            hour = df.index.hour
            dow = df.index.dayofweek
        elif 'timestamp' in df.columns:
            dt = pd.to_datetime(df['timestamp'])
            hour = dt.dt.hour
            dow = dt.dt.dayofweek

        if hour is not None:
            hour_s = pd.Series(hour, index=df.index)
            dow_s = pd.Series(dow, index=df.index)

            # Cyclic time encoding
            result['hour_sin'] = np.sin(2 * np.pi * hour_s / 24)
            result['hour_cos'] = np.cos(2 * np.pi * hour_s / 24)
            result['dow_sin'] = np.sin(2 * np.pi * dow_s / 7)
            result['dow_cos'] = np.cos(2 * np.pi * dow_s / 7)

            # US market hours (higher volume periods)
            result['us_market_hours'] = ((hour_s >= 13) & (hour_s < 21)).astype(float)
            result['asia_hours'] = ((hour_s >= 0) & (hour_s < 8)).astype(float)

            # Weekend active (crypto trades 24/7)
            result['weekend_active'] = ((dow_s >= 5)).astype(float)

        # --- Funding rate proxy: price deviation from 8h EMA ---
        # 8h = 32 bars at 15min
        ema_8h = CryptoExpertIndicators.ema(close, 32)
        funding_proxy = (close - ema_8h) / ema_8h.replace(0, np.nan)
        result['funding_rate_proxy'] = funding_proxy.fillna(0).clip(-0.05, 0.05)

        # --- Round numbers ---
        major, minor = ROUND_NUMBERS.get(symbol, (100.0, 50.0))
        round_major = np.round(close / major) * major
        round_minor = np.round(close / minor) * minor
        result['dist_round_100'] = ((close - round_major) / safe_atr).fillna(0)
        result['dist_round_50'] = ((close - round_minor) / safe_atr).fillna(0)

        # --- Volume 24h ratio: volume / SMA(96 bars) ---
        # 96 bars = 24h at 15min
        vol_sma_24h = volume.rolling(96).mean().replace(0, np.nan)
        result['volume_24h_ratio'] = (volume / vol_sma_24h).fillna(1)

        # --- Whale activity proxy: quote_volume / volume ---
        if 'quote_volume' in df.columns:
            qv = df['quote_volume'].astype(float)
            whale_raw = qv / volume.replace(0, np.nan)
            whale_sma = whale_raw.rolling(20).mean().replace(0, np.nan)
            result['whale_activity'] = (whale_raw / whale_sma).fillna(1).clip(0, 5)
        else:
            result['whale_activity'] = 1.0

        # --- Fibonacci proximity ---
        swing_high = high.rolling(50).max()
        swing_low = low.rolling(50).min()
        swing_range = (swing_high - swing_low).replace(0, np.nan)
        for fib_level, name in [(0.382, 'fib_382'), (0.5, 'fib_500'), (0.618, 'fib_618')]:
            fib_price = swing_high - fib_level * swing_range
            result[f'dist_{name}'] = ((close - fib_price) / safe_atr).fillna(0).clip(-5, 5)

        # Range position
        for period in [20, 50]:
            rh = high.rolling(period).max()
            rl = low.rolling(period).min()
            rng = (rh - rl).replace(0, np.nan)
            result[f'range_pos_{period}'] = ((close - rl) / rng).fillna(0.5)

        # ATR as percentage of price (crypto-specific normalization)
        result['atr_pct_price'] = (atr / close.replace(0, np.nan)).fillna(0)

        # Order flow proxy
        direction = np.sign(close - close.shift(1)).fillna(0)
        cvd_short = (direction * volume).rolling(14).sum()
        result['order_flow_proxy'] = (cvd_short / cvd_short.rolling(50).std().replace(0, np.nan)).fillna(0).clip(-3, 3)

        # AD line slope
        clv = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
        ad = (clv.fillna(0) * volume).cumsum()
        result['ad_slope'] = (ad - ad.shift(14)).fillna(0)

        return result

    # -------------------------------------------------------------------
    # 1J. ATR Normalization
    # -------------------------------------------------------------------
    @staticmethod
    def _atr_normalize(result_df, atr):
        norm = pd.DataFrame(index=result_df.index)
        safe_atr = atr.replace(0, np.nan)
        for col in ['macd', 'macd_signal', 'macd_histogram', 'bb_upper', 'bb_middle', 'bb_lower']:
            if col in result_df.columns:
                norm[f'{col}_norm'] = (result_df[col] / safe_atr).fillna(0)
        return norm

    # -------------------------------------------------------------------
    # 1K. Interaction Features (~12 crypto-specific)
    # -------------------------------------------------------------------
    @staticmethod
    def _interaction_features(result_df):
        inter = pd.DataFrame(index=result_df.index)

        def _safe_mul(a_name, b_name):
            a = result_df.get(a_name, pd.Series(0, index=result_df.index))
            b = result_df.get(b_name, pd.Series(0, index=result_df.index))
            return (a * b).fillna(0)

        # volume_24h * structure
        inter['vol24_x_struct'] = _safe_mul('volume_24h_ratio', 'higher_high') - \
                                   _safe_mul('volume_24h_ratio', 'lower_low')

        # funding * momentum
        inter['funding_x_momentum'] = _safe_mul('funding_rate_proxy', 'cf_momentum')

        # whale * vol_regime
        inter['whale_x_vol'] = _safe_mul('whale_activity', 'vol_regime')

        # us_hours * momentum
        inter['us_hours_x_momentum'] = _safe_mul('us_market_hours', 'cf_momentum')

        # vol_regime * mtf_alignment
        inter['vol_x_mtf'] = _safe_mul('vol_regime', 'mtf_alignment')

        # volume * structure
        inter['vol_x_struct'] = _safe_mul('volume_ratio', 'higher_high') - \
                                 _safe_mul('volume_ratio', 'lower_low')

        # fib * pinbar
        inter['fib_x_pinbar'] = _safe_mul('dist_fib_500', 'pin_bar_bull') + \
                                 _safe_mul('dist_fib_500', 'pin_bar_bear')

        # mtf * momentum
        inter['mtf_x_momentum'] = _safe_mul('mtf_alignment', 'momentum_10')

        # round_number * liquidity
        inter['round_x_liq'] = _safe_mul('dist_round_100', 'dist_low_20')

        # funding * trend_daily
        inter['funding_x_trend'] = _safe_mul('funding_rate_proxy', 'trend_daily')

        # whale * bos
        inter['whale_x_bos'] = _safe_mul('whale_activity', 'bos_bull') - \
                                _safe_mul('whale_activity', 'bos_bear')

        # volume_24h * setup quality
        inter['vol24_x_quality'] = _safe_mul('volume_24h_ratio', 'cf_setup_quality')

        return inter

    # -------------------------------------------------------------------
    # Master: calculate_all()
    # -------------------------------------------------------------------
    @classmethod
    def calculate_all(cls, df, symbol="BTCUSDT"):
        atr_val = cls.atr(df['high'], df['low'], df['close'], 14)

        result = cls._base_indicators(df)

        sm = cls._smart_money_features(df, atr_val)
        result = pd.concat([result, sm], axis=1)

        pa = cls._price_action_features(df, atr_val)
        result = pd.concat([result, pa], axis=1)

        vm = cls._volume_momentum_features(df, atr_val)
        result = pd.concat([result, vm], axis=1)

        vr = cls._volatility_regime_features(df, atr_val)
        result = pd.concat([result, vr], axis=1)

        mtf = cls._multi_timeframe_features(df, atr_val)
        result = pd.concat([result, mtf], axis=1)

        conf = cls._confluence_scores(df, result, atr_val)
        result = pd.concat([result, conf], axis=1)

        crypto = cls._crypto_specific_features(df, atr_val, symbol)
        result = pd.concat([result, crypto], axis=1)

        norm = cls._atr_normalize(result, atr_val)
        result = pd.concat([result, norm], axis=1)

        inter = cls._interaction_features(result)
        result = pd.concat([result, inter], axis=1)

        result = result.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        return result


# ===========================================================================
# Phase 2: CryptoTripleBarrierLabeler (binary, symmetric)
# ===========================================================================
class CryptoTripleBarrierLabeler:
    """
    Triple barrier labeling for crypto: 1=BUY, 0=SELL, NaN=excluded.
    Symmetric TP/SL (1.5x ATR each), no spread filter.
    """

    @staticmethod
    def generate_labels(df, tp_mult=TP_MULTIPLIER, sl_mult=SL_MULTIPLIER,
                        max_holding=MAX_HOLDING):
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values

        atr_val = CryptoExpertIndicators.atr(
            df['high'], df['low'], df['close'], 14
        ).values

        labels = np.full(len(df), np.nan)
        n = len(df)

        for i in range(n - max_holding):
            current_atr = atr_val[i]
            if np.isnan(current_atr) or current_atr <= 0:
                continue

            entry = close[i]
            tp_level = entry + tp_mult * current_atr
            sl_level = entry - sl_mult * current_atr

            for j in range(i + 1, min(i + max_holding + 1, n)):
                if high[j] >= tp_level:
                    labels[i] = 1  # BUY
                    break
                if low[j] <= sl_level:
                    labels[i] = 0  # SELL
                    break

        return labels


# ===========================================================================
# Phase 3-8: CryptoExpertTrainer
# ===========================================================================
class CryptoExpertTrainer:
    """
    Main training pipeline for crypto: data loading, feature engineering,
    feature selection, walk-forward validation, model training, and evaluation.
    """

    def __init__(self):
        self.feature_names = None
        self.selected_indices = None
        self.scaler_2d = None
        self.scaler_3d = None
        self.models = {}
        self.results = {}

    # -------------------------------------------------------------------
    # Phase 3: Data Loading & Preparation
    # -------------------------------------------------------------------
    def load_crypto_data(self, symbol):
        """Load data for a single crypto asset."""
        fetcher = CryptoDataFetcher()
        df = fetcher.load_or_fetch(symbol)

        if df is None or len(df) == 0:
            return None

        # Parse timestamp
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.set_index('timestamp')
            df = df.sort_index()

        # Normalize column names
        df.columns = [str(c).lower().strip() for c in df.columns]

        # Ensure required columns
        required = ['open', 'high', 'low', 'close']
        for col in required:
            if col not in df.columns:
                print(f"  [WARN] Missing column '{col}' for {symbol}")
                return None

        # Ensure numeric
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

        df = df.dropna(subset=['open', 'high', 'low', 'close'])

        if 'volume' not in df.columns:
            df['volume'] = 1.0

        print(f"  Loaded {symbol}: {len(df)} bars")
        return df

    def prepare_data(self, df, symbol, return_sequences=False, seq_len=SEQUENCE_LENGTH):
        """Prepare features and labels for a single crypto asset."""
        features_df = CryptoExpertIndicators.calculate_all(df, symbol)
        labels = CryptoTripleBarrierLabeler.generate_labels(df)

        feature_cols = features_df.columns.tolist()
        X = features_df[feature_cols].values
        y = labels

        warmup = max(100, seq_len + 10) if return_sequences else 100
        X = X[warmup:]
        y = y[warmup:]

        if return_sequences:
            X_seq, y_seq = [], []
            for i in range(len(X) - seq_len):
                label = y[i + seq_len - 1]
                if not np.isnan(label):
                    X_seq.append(X[i:i + seq_len])
                    y_seq.append(int(label))
            if len(X_seq) == 0:
                return np.array([]), np.array([]), feature_cols
            return np.array(X_seq), np.array(y_seq), feature_cols
        else:
            valid_mask = ~np.isnan(y)
            X = X[valid_mask]
            y = y[valid_mask].astype(int)
            return X, y, feature_cols

    def prepare_all_assets(self):
        """Load and prepare data for all crypto assets. NO shuffle."""
        all_X_2d, all_y_2d = [], []
        all_X_3d, all_y_3d = [], []
        feature_names = None

        for symbol in CRYPTO_ASSETS:
            print(f"\n  Processing {symbol}...")
            df = self.load_crypto_data(symbol)
            if df is None or len(df) < 500:
                print(f"  [SKIP] {symbol}: insufficient data")
                continue

            X_2d, y_2d, feat_cols = self.prepare_data(df, symbol, return_sequences=False)
            if len(X_2d) == 0:
                print(f"  [SKIP] {symbol}: no valid 2D samples")
                continue

            X_3d, y_3d, _ = self.prepare_data(df, symbol, return_sequences=True)

            if feature_names is None:
                feature_names = feat_cols

            # Asset one-hot encoding
            asset_idx = CRYPTO_ASSETS.index(symbol)
            asset_onehot = np.zeros((len(X_2d), len(CRYPTO_ASSETS)))
            asset_onehot[:, asset_idx] = 1.0
            X_2d_with_asset = np.hstack([X_2d, asset_onehot])

            all_X_2d.append(X_2d_with_asset)
            all_y_2d.append(y_2d)

            if len(X_3d) > 0:
                asset_3d = np.zeros((len(X_3d), SEQUENCE_LENGTH, len(CRYPTO_ASSETS)))
                asset_3d[:, :, asset_idx] = 1.0
                X_3d_with_asset = np.concatenate([X_3d, asset_3d], axis=2)
                all_X_3d.append(X_3d_with_asset)
                all_y_3d.append(y_3d)

            print(f"  {symbol}: {len(X_2d)} 2D samples, {len(X_3d)} 3D samples")
            class_dist = np.bincount(y_2d, minlength=2)
            print(f"    Class distribution: SELL={class_dist[0]}, BUY={class_dist[1]}")

        if feature_names is not None:
            feature_names = feature_names + [f'asset_{p}' for p in CRYPTO_ASSETS]

        X_2d = np.vstack(all_X_2d) if all_X_2d else np.array([])
        y_2d = np.concatenate(all_y_2d) if all_y_2d else np.array([])
        X_3d = np.vstack(all_X_3d) if all_X_3d else np.array([])
        y_3d = np.concatenate(all_y_3d) if all_y_3d else np.array([])

        self.feature_names = feature_names

        print(f"\n  Total 2D: {len(X_2d)} samples, Total 3D: {len(X_3d)} samples")
        print(f"  Features: {len(feature_names)}")
        if len(y_2d) > 0:
            dist = np.bincount(y_2d.astype(int), minlength=2)
            print(f"  Overall class dist: SELL={dist[0]} ({dist[0]/len(y_2d)*100:.1f}%), "
                  f"BUY={dist[1]} ({dist[1]/len(y_2d)*100:.1f}%)")

        return X_2d, y_2d, X_3d, y_3d, feature_names

    # -------------------------------------------------------------------
    # Phase 4: Feature Selection
    # -------------------------------------------------------------------
    def select_features(self, X_train, y_train, feature_names,
                        top_k=FEATURE_SELECTION_K, corr_threshold=CORRELATION_THRESHOLD):
        print(f"\n  Feature selection: {X_train.shape[1]} features -> top {top_k}")

        if not HAS_XGBOOST:
            print("  [WARN] XGBoost not available, using all features")
            self.selected_indices = list(range(min(top_k, X_train.shape[1])))
            return self.selected_indices

        # XGBoost with stronger regularization for crypto
        xgb_quick = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            min_child_weight=5, gamma=0.2,
            use_label_encoder=False, eval_metric='logloss',
            verbosity=0, random_state=42
        )
        xgb_quick.fit(X_train, y_train)
        importances = xgb_quick.feature_importances_

        print("  Computing correlation matrix...")
        corr_matrix = np.corrcoef(X_train.T)
        corr_matrix = np.nan_to_num(corr_matrix, nan=0)

        to_remove = set()
        n_features = X_train.shape[1]
        for i in range(n_features):
            if i in to_remove:
                continue
            for j in range(i + 1, n_features):
                if j in to_remove:
                    continue
                if abs(corr_matrix[i, j]) > corr_threshold:
                    if importances[i] >= importances[j]:
                        to_remove.add(j)
                    else:
                        to_remove.add(i)
                        break

        remaining = [i for i in range(n_features) if i not in to_remove]
        print(f"  After correlation filter: {len(remaining)} features (removed {len(to_remove)})")

        remaining_importances = [(idx, importances[idx]) for idx in remaining]
        remaining_importances.sort(key=lambda x: x[1], reverse=True)
        selected = [idx for idx, _ in remaining_importances[:top_k]]

        self.selected_indices = sorted(selected)
        print(f"  Selected {len(self.selected_indices)} features")

        if feature_names is not None:
            print("\n  Top 20 features by importance:")
            for rank, (idx, imp) in enumerate(remaining_importances[:20], 1):
                name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
                print(f"    {rank:2d}. {name}: {imp:.4f}")

        return self.selected_indices

    def apply_feature_selection(self, X, indices=None):
        if indices is None:
            indices = self.selected_indices
        if indices is None:
            return X
        if X.ndim == 2:
            return X[:, indices]
        elif X.ndim == 3:
            return X[:, :, indices]
        return X

    # -------------------------------------------------------------------
    # Phase 5: Walk-Forward Validation
    # -------------------------------------------------------------------
    def walk_forward_evaluate(self, X, y, n_splits=WALK_FORWARD_SPLITS):
        print(f"\n  Walk-Forward Validation ({n_splits} splits)...")

        if not HAS_XGBOOST:
            print("  [WARN] XGBoost not available, skipping walk-forward")
            return 0.5, 0.0, []

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_accuracies = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            scaler = RobustScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s = scaler.transform(X_val)

            # Stronger regularization for crypto
            model = xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.03,
                min_child_weight=5, gamma=0.3,
                subsample=0.7, colsample_bytree=0.6,
                reg_alpha=0.5, reg_lambda=2.0,
                use_label_encoder=False, eval_metric='logloss',
                verbosity=0, random_state=42
            )
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_val_s)
            acc = accuracy_score(y_val, y_pred)
            fold_accuracies.append(acc)
            print(f"    Fold {fold}: accuracy = {acc:.4f} "
                  f"(train={len(X_train)}, val={len(X_val)})")

        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)
        print(f"\n  Walk-Forward Result: {mean_acc:.4f} +/- {std_acc:.4f}")

        return mean_acc, std_acc, fold_accuracies

    # -------------------------------------------------------------------
    # Phase 6: Model Training
    # -------------------------------------------------------------------
    def _compute_class_weights(self, y):
        classes = np.unique(y)
        weights = compute_class_weight('balanced', classes=classes, y=y)
        return dict(zip(classes.astype(int), weights))

    def train_xgboost(self, X_train, y_train, X_val, y_val, class_weights):
        if not HAS_XGBOOST:
            return None

        print("\n  Training XGBoost (regularized for crypto)...")
        weight_ratio = class_weights.get(1, 1.0) / class_weights.get(0, 1.0)

        model = xgb.XGBClassifier(
            n_estimators=800, max_depth=4, learning_rate=0.03,
            min_child_weight=5, gamma=0.3,
            subsample=0.7, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=2.0,
            scale_pos_weight=weight_ratio,
            use_label_encoder=False, eval_metric='logloss',
            verbosity=0, random_state=42,
            early_stopping_rounds=50
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, y_pred)

        train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)

        print(f"  XGBoost: train_acc={train_acc:.4f}, val_acc={acc:.4f}, gap={train_acc - acc:.4f}")

        self.models['xgboost'] = model
        return {'model': model, 'val_acc': acc, 'train_acc': train_acc,
                'y_pred': y_pred, 'y_proba': y_proba}

    def train_lightgbm(self, X_train, y_train, X_val, y_val, class_weights):
        if not HAS_LIGHTGBM:
            return None

        print("\n  Training LightGBM...")
        model = lgb.LGBMClassifier(
            n_estimators=800, max_depth=4, learning_rate=0.03,
            min_child_weight=5, min_child_samples=50,
            subsample=0.7, colsample_bytree=0.6,
            reg_alpha=0.5, reg_lambda=2.0,
            class_weight=class_weights,
            verbosity=-1, random_state=42
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
        )

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, y_pred)

        train_pred = model.predict(X_train)
        train_acc = accuracy_score(y_train, train_pred)

        print(f"  LightGBM: train_acc={train_acc:.4f}, val_acc={acc:.4f}, gap={train_acc - acc:.4f}")

        self.models['lightgbm'] = model
        return {'model': model, 'val_acc': acc, 'train_acc': train_acc,
                'y_pred': y_pred, 'y_proba': y_proba}

    def train_catboost(self, X_train, y_train, X_val, y_val, class_weights):
        if not HAS_CATBOOST:
            print("\n  [SKIP] CatBoost not installed")
            return None

        print("\n  Training CatBoost...")
        model = CatBoostClassifier(
            iterations=500, depth=6, learning_rate=0.05,
            class_weights=class_weights,
            verbose=0, random_seed=42,
            early_stopping_rounds=30
        )
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)

        y_pred = model.predict(X_val).flatten().astype(int)
        y_proba = model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, y_pred)

        train_pred = model.predict(X_train).flatten().astype(int)
        train_acc = accuracy_score(y_train, train_pred)

        print(f"  CatBoost: train_acc={train_acc:.4f}, val_acc={acc:.4f}, gap={train_acc - acc:.4f}")

        self.models['catboost'] = model
        return {'model': model, 'val_acc': acc, 'train_acc': train_acc,
                'y_pred': y_pred, 'y_proba': y_proba}

    # --- Neural Net Builders ---

    def build_lstm_model(self, input_shape):
        model = keras.Sequential([
            layers.LSTM(64, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4),
                        input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.LSTM(32, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.LSTM(16, kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_gru_model(self, input_shape):
        model = keras.Sequential([
            layers.GRU(64, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4),
                        input_shape=input_shape),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.GRU(32, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.GRU(16, kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dropout(0.3),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_cnn_lstm_model(self, input_shape):
        model = keras.Sequential([
            layers.Conv1D(32, 3, activation='relu', padding='same',
                          input_shape=input_shape),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Conv1D(64, 3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.LSTM(32, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4)),
            layers.Dropout(0.4),
            layers.LSTM(16, kernel_regularizer=regularizers.l2(1e-4)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_attention_model(self, input_shape):
        inputs = keras.Input(shape=input_shape)
        x = layers.Bidirectional(
            layers.LSTM(32, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4))
        )(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)

        attn_output = layers.MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
        x = layers.Add()([x, attn_output])
        x = layers.LayerNormalization()(x)

        x = layers.Bidirectional(
            layers.LSTM(16, return_sequences=True,
                        kernel_regularizer=regularizers.l2(1e-4))
        )(x)
        x = layers.Dropout(0.4)(x)

        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(16, activation='relu')(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = keras.Model(inputs, outputs)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def _get_callbacks(self, model_name):
        return [
            callbacks.EarlyStopping(
                monitor='val_loss', patience=20,
                restore_best_weights=True, verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=7,
                factor=0.5, min_lr=1e-6, verbose=1
            ),
            callbacks.ModelCheckpoint(
                os.path.join(MODEL_DIR, f'crypto_{model_name}_best.keras'),
                monitor='val_loss', save_best_only=True, verbose=0
            )
        ]

    def train_neural_net(self, model_name, build_fn, X_train, y_train,
                         X_val, y_val, class_weights, epochs=100, batch_size=64):
        if not HAS_TENSORFLOW:
            return None

        print(f"\n  Training {model_name}...")
        input_shape = (X_train.shape[1], X_train.shape[2])
        model = build_fn(input_shape)
        model.summary(print_fn=lambda x: None)

        cb = self._get_callbacks(model_name)

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size,
            class_weight=class_weights,
            callbacks=cb, verbose=1
        )

        y_proba = model.predict(X_val, verbose=0).flatten()
        y_pred = (y_proba >= 0.5).astype(int)
        val_acc = accuracy_score(y_val, y_pred)

        train_proba = model.predict(X_train, verbose=0).flatten()
        train_pred = (train_proba >= 0.5).astype(int)
        train_acc = accuracy_score(y_train, train_pred)

        print(f"  {model_name}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, "
              f"gap={train_acc - val_acc:.4f}")

        self.models[model_name] = model
        return {
            'model': model, 'val_acc': val_acc, 'train_acc': train_acc,
            'y_pred': y_pred, 'y_proba': y_proba,
            'history': {
                'val_accuracy': [float(v) for v in history.history.get('val_accuracy', [])],
                'accuracy': [float(v) for v in history.history.get('accuracy', [])],
                'val_loss': [float(v) for v in history.history.get('val_loss', [])],
                'loss': [float(v) for v in history.history.get('loss', [])],
            }
        }

    def train_all_models(self, X_2d, y_2d, X_3d, y_3d, feature_names):
        """Train all models with chronological 80/20 split."""
        results = {}

        split_2d = int(len(X_2d) * 0.8)
        X_train_2d = X_2d[:split_2d]
        X_val_2d = X_2d[split_2d:]
        y_train_2d = y_2d[:split_2d]
        y_val_2d = y_2d[split_2d:]

        print(f"\n  2D split: train={len(X_train_2d)}, val={len(X_val_2d)}")

        self.select_features(X_train_2d, y_train_2d, feature_names)

        X_train_2d_sel = self.apply_feature_selection(X_train_2d)
        X_val_2d_sel = self.apply_feature_selection(X_val_2d)

        self.scaler_2d = RobustScaler()
        X_train_2d_s = self.scaler_2d.fit_transform(X_train_2d_sel)
        X_val_2d_s = self.scaler_2d.transform(X_val_2d_sel)

        class_weights = self._compute_class_weights(y_train_2d)
        print(f"  Class weights: {class_weights}")

        # Tabular models
        xgb_result = self.train_xgboost(X_train_2d_s, y_train_2d, X_val_2d_s, y_val_2d, class_weights)
        if xgb_result:
            results['xgboost'] = {k: v for k, v in xgb_result.items() if k != 'model'}

        lgb_result = self.train_lightgbm(X_train_2d_s, y_train_2d, X_val_2d_s, y_val_2d, class_weights)
        if lgb_result:
            results['lightgbm'] = {k: v for k, v in lgb_result.items() if k != 'model'}

        cat_result = self.train_catboost(X_train_2d_s, y_train_2d, X_val_2d_s, y_val_2d, class_weights)
        if cat_result:
            results['catboost'] = {k: v for k, v in cat_result.items() if k != 'model'}

        # Neural nets (3D)
        if len(X_3d) > 0 and HAS_TENSORFLOW:
            split_3d = int(len(X_3d) * 0.8)
            X_train_3d = X_3d[:split_3d]
            X_val_3d = X_3d[split_3d:]
            y_train_3d = y_3d[:split_3d]
            y_val_3d = y_3d[split_3d:]

            X_train_3d_sel = self.apply_feature_selection(X_train_3d)
            X_val_3d_sel = self.apply_feature_selection(X_val_3d)

            print(f"\n  3D split: train={len(X_train_3d)}, val={len(X_val_3d)}")
            print(f"  3D shape: {X_train_3d_sel.shape}")

            n_train, seq_len, n_feat = X_train_3d_sel.shape
            n_val = X_val_3d_sel.shape[0]

            self.scaler_3d = RobustScaler()
            X_train_3d_flat = X_train_3d_sel.reshape(-1, n_feat)
            self.scaler_3d.fit(X_train_3d_flat)
            X_train_3d_s = self.scaler_3d.transform(X_train_3d_flat).reshape(n_train, seq_len, n_feat)
            X_val_3d_s = self.scaler_3d.transform(
                X_val_3d_sel.reshape(-1, n_feat)
            ).reshape(n_val, seq_len, n_feat)

            X_train_3d_s = np.nan_to_num(X_train_3d_s, nan=0, posinf=0, neginf=0)
            X_val_3d_s = np.nan_to_num(X_val_3d_s, nan=0, posinf=0, neginf=0)

            class_weights_3d = self._compute_class_weights(y_train_3d)

            nn_models = {
                'lstm': self.build_lstm_model,
                'gru': self.build_gru_model,
                'cnn_lstm': self.build_cnn_lstm_model,
                'attention': self.build_attention_model,
            }

            nn_predictions = {}
            for name, build_fn in nn_models.items():
                try:
                    nn_result = self.train_neural_net(
                        name, build_fn,
                        X_train_3d_s, y_train_3d,
                        X_val_3d_s, y_val_3d,
                        class_weights_3d
                    )
                    if nn_result:
                        results[name] = {k: v for k, v in nn_result.items() if k != 'model'}
                        nn_predictions[name] = nn_result['y_pred']
                except Exception as e:
                    print(f"  [ERROR] {name}: {e}")
                    traceback.print_exc()

            if len(nn_predictions) >= 2:
                print("\n  Computing neural net ensemble...")
                preds_matrix = np.column_stack(list(nn_predictions.values()))
                ensemble_pred = (preds_matrix.mean(axis=1) >= 0.5).astype(int)
                ensemble_acc = accuracy_score(y_val_3d, ensemble_pred)
                print(f"  Neural net ensemble accuracy: {ensemble_acc:.4f}")
                results['nn_ensemble'] = {'val_acc': ensemble_acc}

        # --- STACKING META-LEARNER (all models) ---
        print("\n  Building stacking meta-learner (all models)...")
        meta_features_train = []
        meta_features_val = []
        meta_model_names = []

        for name in ['xgboost', 'lightgbm', 'catboost']:
            if name in self.models:
                proba_train = self.models[name].predict_proba(X_train_2d_s)[:, 1]
                proba_val = self.models[name].predict_proba(X_val_2d_s)[:, 1]
                meta_features_train.append(proba_train)
                meta_features_val.append(proba_val)
                meta_model_names.append(name)

        if len(X_3d) > 0 and HAS_TENSORFLOW:
            for name in ['lstm', 'gru', 'cnn_lstm', 'attention']:
                if name in self.models:
                    try:
                        proba_3d_train = self.models[name].predict(X_train_3d_s, verbose=0).flatten()
                        proba_3d_val = self.models[name].predict(X_val_3d_s, verbose=0).flatten()
                        if len(proba_3d_train) == len(X_train_2d_s) and len(proba_3d_val) == len(X_val_2d_s):
                            meta_features_train.append(proba_3d_train)
                            meta_features_val.append(proba_3d_val)
                            meta_model_names.append(name)
                        else:
                            print(f"    [SKIP stacking] {name}: size mismatch")
                    except Exception as e:
                        print(f"    [SKIP stacking] {name}: {e}")

        if len(meta_features_train) >= 2:
            X_meta_train = np.column_stack(meta_features_train)
            X_meta_val = np.column_stack(meta_features_val)
            y_meta_train = y_train_2d
            y_meta_val = y_val_2d

            meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            meta_model.fit(X_meta_train, y_meta_train)

            meta_pred = meta_model.predict(X_meta_val)
            meta_proba = meta_model.predict_proba(X_meta_val)[:, 1]
            meta_acc = accuracy_score(y_meta_val, meta_pred)
            meta_train_acc = accuracy_score(y_meta_train, meta_model.predict(X_meta_train))

            print(f"  Stacking meta-learner: train_acc={meta_train_acc:.4f}, "
                  f"val_acc={meta_acc:.4f}, gap={meta_train_acc - meta_acc:.4f}")
            print(f"  Meta-learner models: {meta_model_names}")
            print(f"  Meta-learner weights: {dict(zip(meta_model_names, meta_model.coef_[0].round(4)))}")

            self.models['meta_learner'] = meta_model
            self.meta_model_names = meta_model_names
            results['stacking_ensemble'] = {
                'val_acc': float(meta_acc), 'train_acc': float(meta_train_acc),
                'y_pred': meta_pred, 'y_proba': meta_proba,
                'models_used': meta_model_names,
                'weights': dict(zip(meta_model_names, meta_model.coef_[0].tolist()))
            }
        else:
            self.meta_model_names = []

        self.results = results
        return results

    # -------------------------------------------------------------------
    # Phase 7: Confidence Analysis
    # -------------------------------------------------------------------
    @staticmethod
    def analyze_confidence(model_name, y_true, y_proba):
        thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]
        best_thresh = 0.50
        best_acc = 0.0
        analysis = []

        for thresh in thresholds:
            confident_mask = (y_proba >= thresh) | (y_proba <= (1.0 - thresh))
            coverage = confident_mask.mean()

            if coverage < 0.01:
                continue

            y_pred_conf = (y_proba[confident_mask] >= 0.5).astype(int)
            y_true_conf = y_true[confident_mask]
            acc = accuracy_score(y_true_conf, y_pred_conf)

            analysis.append({
                'threshold': thresh,
                'accuracy': float(acc),
                'coverage': float(coverage),
                'n_samples': int(confident_mask.sum())
            })

            if acc > best_acc and coverage >= 0.20:
                best_acc = acc
                best_thresh = thresh

        print(f"\n  Confidence Analysis - {model_name}:")
        for a in analysis:
            marker = " <-- optimal" if a['threshold'] == best_thresh else ""
            print(f"    Threshold {a['threshold']:.2f}: "
                  f"acc={a['accuracy']:.4f}, coverage={a['coverage']:.1%}, "
                  f"n={a['n_samples']}{marker}")

        return {
            'optimal_threshold': float(best_thresh),
            'optimal_accuracy': float(best_acc),
            'analysis': analysis
        }

    # -------------------------------------------------------------------
    # Phase 8: Save & Report
    # -------------------------------------------------------------------
    def save_all(self, results):
        os.makedirs(MODEL_DIR, exist_ok=True)

        # Tabular models
        if 'xgboost' in self.models:
            joblib.dump(self.models['xgboost'],
                        os.path.join(MODEL_DIR, 'crypto_xgboost.pkl'))
            print("  Saved crypto_xgboost.pkl")

        if 'lightgbm' in self.models:
            joblib.dump(self.models['lightgbm'],
                        os.path.join(MODEL_DIR, 'crypto_lightgbm.pkl'))
            print("  Saved crypto_lightgbm.pkl")

        if 'catboost' in self.models:
            joblib.dump(self.models['catboost'],
                        os.path.join(MODEL_DIR, 'crypto_catboost.pkl'))
            print("  Saved crypto_catboost.pkl")

        # Neural net models
        for name in ['lstm', 'gru', 'cnn_lstm', 'attention']:
            if name in self.models:
                path = os.path.join(MODEL_DIR, f'crypto_{name}.keras')
                self.models[name].save(path)
                print(f"  Saved crypto_{name}.keras")

        # Scalers
        if self.scaler_2d is not None:
            joblib.dump(self.scaler_2d,
                        os.path.join(MODEL_DIR, 'crypto_scaler_2d.pkl'))
            print("  Saved crypto_scaler_2d.pkl")

        if self.scaler_3d is not None:
            joblib.dump(self.scaler_3d,
                        os.path.join(MODEL_DIR, 'crypto_scaler_3d.pkl'))
            print("  Saved crypto_scaler_3d.pkl")

        # Feature names & selection
        if self.feature_names is not None:
            joblib.dump(self.feature_names,
                        os.path.join(MODEL_DIR, 'crypto_features.pkl'))
            print("  Saved crypto_features.pkl")

        if self.selected_indices is not None:
            joblib.dump(self.selected_indices,
                        os.path.join(MODEL_DIR, 'selected_feature_indices.pkl'))
            print("  Saved selected_feature_indices.pkl")

        # Meta-learner
        if 'meta_learner' in self.models:
            joblib.dump(self.models['meta_learner'],
                        os.path.join(MODEL_DIR, 'crypto_meta_learner.pkl'))
            print("  Saved crypto_meta_learner.pkl")

        # Ensemble config
        nn_models = [name for name in ['lstm', 'gru', 'cnn_lstm', 'attention']
                     if name in self.models]
        stacking_res = results.get('stacking_ensemble', {})
        ensemble_config = {
            'models': nn_models,
            'method': 'stacking',
            'nn_ensemble_accuracy': results.get('nn_ensemble', {}).get('val_acc', 0.0),
            'stacking_accuracy': stacking_res.get('val_acc', 0.0),
            'stacking_models': getattr(self, 'meta_model_names', []),
            'stacking_weights': stacking_res.get('weights', {}),
            'min_confidence': 0.55
        }
        with open(os.path.join(MODEL_DIR, 'ensemble_config.json'), 'w') as f:
            json.dump(ensemble_config, f, indent=2)
        print("  Saved ensemble_config.json")

        # Full results JSON
        serializable_results = {}
        for k, v in results.items():
            sr = {}
            for kk, vv in v.items():
                if isinstance(vv, np.ndarray):
                    sr[kk] = vv.tolist()
                elif isinstance(vv, (np.float32, np.float64)):
                    sr[kk] = float(vv)
                elif isinstance(vv, (np.int32, np.int64)):
                    sr[kk] = int(vv)
                elif isinstance(vv, dict):
                    sr[kk] = {str(kkk): float(vvv) if isinstance(vvv, (np.floating,)) else vvv
                              for kkk, vvv in vv.items()}
                else:
                    try:
                        json.dumps(vv)
                        sr[kk] = vv
                    except (TypeError, ValueError):
                        sr[kk] = str(vv)
            serializable_results[k] = sr

        results_path = os.path.join(MODEL_DIR, 'crypto_training_results.json')
        with open(results_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        print(f"  Saved crypto_training_results.json")


# ===========================================================================
# Main Pipeline
# ===========================================================================
def main():
    print("=" * 70)
    print("  CRYPTO EXPERT - Crypto Trading Model Pipeline")
    print("=" * 70)
    start_time = datetime.now()

    # Ensure data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    trainer = CryptoExpertTrainer()

    # [1/8] Load data
    print(f"\n[1/8] Loading Crypto data (4 assets)...")
    print(f"  Data directory: {DATA_DIR}")

    # [2/8] Feature Engineering + [3/8] Labels
    print("\n[2/8] Feature Engineering Expert (~160 crypto features)")
    print("[3/8] Triple Barrier Labels (TP={:.1f}*ATR, SL={:.1f}*ATR, max_hold={})".format(
        TP_MULTIPLIER, SL_MULTIPLIER, MAX_HOLDING))

    X_2d, y_2d, X_3d, y_3d, feature_names = trainer.prepare_all_assets()

    if len(X_2d) == 0:
        print("\n  [ERROR] No data to train on!")
        return

    print(f"\n  Feature count: {len(feature_names)}")

    # [4/8] Feature Selection
    print("\n[4/8] Feature Selection ({} -> ~{} features)".format(
        len(feature_names), FEATURE_SELECTION_K))

    # [5/8] Walk-Forward Validation
    print("\n[5/8] Walk-Forward Validation ({} folds TimeSeriesSplit)".format(
        WALK_FORWARD_SPLITS))

    split_wf = int(len(X_2d) * 0.8)
    X_wf_train = X_2d[:split_wf]
    y_wf_train = y_2d[:split_wf]
    trainer.select_features(X_wf_train, y_wf_train, feature_names)
    X_2d_sel = trainer.apply_feature_selection(X_2d)

    wf_mean, wf_std, wf_folds = trainer.walk_forward_evaluate(X_2d_sel, y_2d)

    all_results = {
        'walk_forward': {
            'mean_accuracy': float(wf_mean),
            'std': float(wf_std),
            'fold_accuracies': [float(f) for f in wf_folds],
            'target': '>52%',
            'passed': wf_mean > 0.52
        }
    }

    # [6/8] Model Training
    print("\n[6/8] Training Models (XGBoost + LightGBM + CatBoost + LSTM + GRU + CNN-LSTM + Attention)")
    model_results = trainer.train_all_models(X_2d, y_2d, X_3d, y_3d, feature_names)
    all_results.update(model_results)

    # [7/8] Confidence Analysis
    print("\n[7/8] Confidence Analysis (optimal thresholds per model)")
    confidence_results = {}
    for model_name, res in model_results.items():
        if 'y_proba' in res and 'y_pred' in res:
            if model_name in ['lstm', 'gru', 'cnn_lstm', 'attention']:
                split_3d = int(len(y_3d) * 0.8)
                y_true = y_3d[split_3d:]
            else:
                split_2d = int(len(y_2d) * 0.8)
                y_true = y_2d[split_2d:]

            y_proba = np.array(res['y_proba'])
            if len(y_true) == len(y_proba):
                conf = trainer.analyze_confidence(model_name, y_true, y_proba)
                confidence_results[model_name] = conf

    all_results['confidence'] = confidence_results

    # [8/8] Save
    print("\n[8/8] Saving results and models...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    trainer.save_all(all_results)

    # --- Final Summary ---
    elapsed = (datetime.now() - start_time).total_seconds()
    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE - Summary")
    print("=" * 70)
    print(f"  Duration: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  Models saved to: {MODEL_DIR}")
    print(f"  Feature count: {len(feature_names)} -> {len(trainer.selected_indices or [])} selected")
    print(f"\n  Walk-Forward: {wf_mean:.4f} +/- {wf_std:.4f} "
          f"({'PASS' if wf_mean > 0.52 else 'BELOW TARGET'})")

    print("\n  Model Results:")
    for name in ['xgboost', 'lightgbm', 'catboost', 'lstm', 'gru', 'cnn_lstm', 'attention', 'nn_ensemble', 'stacking_ensemble']:
        if name in all_results:
            res = all_results[name]
            val = res.get('val_acc', 0)
            train = res.get('train_acc', 0)
            gap = train - val if train else 0
            print(f"    {name:15s}: val_acc={val:.4f}"
                  + (f", train_acc={train:.4f}, gap={gap:.4f}" if train else ""))

    print("\n  Confidence Thresholds:")
    for name, conf in confidence_results.items():
        print(f"    {name:15s}: threshold={conf['optimal_threshold']:.2f}, "
              f"acc={conf['optimal_accuracy']:.4f}")

    print("\n  Files saved:")
    for f in sorted(os.listdir(MODEL_DIR)):
        size = os.path.getsize(os.path.join(MODEL_DIR, f))
        print(f"    {f} ({size/1024:.1f}KB)")

    print("\n" + "=" * 70)
    print("  Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
