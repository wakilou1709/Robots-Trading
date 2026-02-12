"""
ProTrendEA - Entrainement des modeles ML pour Trading Binaire
Modeles specialises pour les options binaires (CALL/PUT) avec expirations courtes
Version 2: Features expert + Triple Barrier + XGBoost/LightGBM + Walk-Forward
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuration GPU/CPU
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, LSTM, GRU, Dropout, BatchNormalization,
    Input, Conv1D, MaxPooling1D, Flatten, Bidirectional,
    Attention, MultiHeadAttention, LayerNormalization,
    GlobalAveragePooling1D, Concatenate
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import joblib
import json

# Ajouter le chemin parent
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class BinaryDataCollector:
    """Collecteur de donnees pour entrainement binaire"""

    def __init__(self, data_dir="data/binary"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def download_forex_data(self, symbol="EURUSD", days=365):
        """Telecharge les donnees forex depuis yfinance"""
        import yfinance as yf

        # Mapping des symboles
        yf_symbols = {
            "EURUSD": "EURUSD=X",
            "GBPUSD": "GBPUSD=X",
            "USDJPY": "USDJPY=X",
            "AUDUSD": "AUDUSD=X",
            "USDCAD": "USDCAD=X",
            "EURGBP": "EURGBP=X",
            "XAUUSD": "GC=F",  # Gold futures
            "BTCUSD": "BTC-USD",
            "ETHUSD": "ETH-USD"
        }

        yf_symbol = yf_symbols.get(symbol, f"{symbol}=X")

        print(f"Telechargement {symbol} ({yf_symbol})...")

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        try:
            # Telecharge donnees 1 heure pour plus de precision
            df = yf.download(yf_symbol, start=start_date, end=end_date, interval="1h", progress=False)

            if df.empty:
                # Fallback sur donnees journalieres
                df = yf.download(yf_symbol, start=start_date, end=end_date, interval="1d", progress=False)

            if not df.empty:
                # Gere le cas des colonnes MultiIndex (yfinance recent)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)

                # Supprime les colonnes dupliquees
                df = df.loc[:, ~df.columns.duplicated()]

                # Normalise les noms de colonnes
                df.columns = [str(c).lower().strip() for c in df.columns]
                df = df.reset_index()

                # Renomme la colonne d'index
                if 'datetime' not in df.columns:
                    first_col = df.columns[0]
                    df = df.rename(columns={first_col: 'datetime'})

                # Sauvegarde
                filepath = os.path.join(self.data_dir, f"{symbol}_1h.csv")
                df.to_csv(filepath, index=False)
                print(f"  -> {len(df)} barres sauvegardees")
                return df

        except Exception as e:
            print(f"  -> Erreur: {e}")
            import traceback
            traceback.print_exc()

        return None

    def collect_all_assets(self, days=365):
        """Collecte les donnees pour tous les actifs binaires"""
        assets = [
            "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURGBP",
            "XAUUSD", "BTCUSD", "ETHUSD"
        ]

        all_data = {}
        for asset in assets:
            df = self.download_forex_data(asset, days)
            if df is not None:
                all_data[asset] = df

        return all_data


class BinaryIndicators:
    """Indicateurs techniques optimises pour le trading binaire - Version Expert"""

    @staticmethod
    def calculate_all(df, config=None):
        """Calcule tous les indicateurs pour le trading binaire (~150 features)"""
        result = df.copy()

        # Assure que les colonnes de base existent et sont 1D
        required_cols = ['open', 'high', 'low', 'close']
        for col in required_cols:
            if col not in result.columns:
                raise ValueError(f"Colonne '{col}' manquante dans les donnees")
            if isinstance(result[col], pd.DataFrame):
                result[col] = result[col].iloc[:, 0]

        # Prix de base - force en array 1D
        close = np.asarray(result['close']).flatten()
        high = np.asarray(result['high']).flatten()
        low = np.asarray(result['low']).flatten()
        open_price = np.asarray(result['open']).flatten()

        # Volume si disponible
        if 'volume' in result.columns:
            volume = np.asarray(result['volume']).flatten()
        else:
            volume = np.ones(len(close))

        # ==========================================
        # 1. RSI Multi-periodes
        # ==========================================
        for period in [7, 14, 21]:
            result[f'rsi_{period}'] = BinaryIndicators.rsi(close, period)

        # ==========================================
        # 2. Stochastic Oscillator
        # ==========================================
        result['stoch_k'], result['stoch_d'] = BinaryIndicators.stochastic(high, low, close)

        # ==========================================
        # 3. MACD
        # ==========================================
        result['macd'], result['macd_signal'], result['macd_hist'] = BinaryIndicators.macd(close)

        # ==========================================
        # 4. Bollinger Bands
        # ==========================================
        result['bb_upper'], result['bb_middle'], result['bb_lower'] = BinaryIndicators.bollinger_bands(close)
        result['bb_percent'] = (close - result['bb_lower']) / (result['bb_upper'] - result['bb_lower'] + 1e-10)
        result['bb_width'] = (result['bb_upper'] - result['bb_lower']) / (result['bb_middle'] + 1e-10)

        # ==========================================
        # 5. Moving Averages
        # ==========================================
        for period in [5, 10, 20, 50]:
            result[f'sma_{period}'] = BinaryIndicators.sma(close, period)
            result[f'ema_{period}'] = BinaryIndicators.ema(close, period)

        # Price vs MA
        result['price_vs_sma20'] = (close - result['sma_20']) / (result['sma_20'] + 1e-10)
        result['price_vs_ema20'] = (close - result['ema_20']) / (result['ema_20'] + 1e-10)

        # ==========================================
        # 6. ATR (Volatilite)
        # ==========================================
        result['atr'] = BinaryIndicators.atr(high, low, close)
        result['atr_percent'] = result['atr'] / (close + 1e-10)

        # ==========================================
        # 7. Williams %R
        # ==========================================
        result['williams_r'] = BinaryIndicators.williams_r(high, low, close)

        # ==========================================
        # 8. CCI
        # ==========================================
        result['cci'] = BinaryIndicators.cci(high, low, close)

        # ==========================================
        # 9. Momentum
        # ==========================================
        close_series = pd.Series(close)
        for period in [5, 10, 20]:
            shifted = close_series.shift(period).values
            result[f'momentum_{period}'] = (close / (shifted + 1e-10) - 1) * 100

        # ==========================================
        # 10. Rate of Change (ROC)
        # ==========================================
        for period in [5, 10]:
            shifted = close_series.shift(period).values
            result[f'roc_{period}'] = ((close - shifted) / (shifted + 1e-10)) * 100

        # ==========================================
        # 11. Candlestick Patterns (base)
        # ==========================================
        result['body_size'] = np.abs(close - open_price) / (high - low + 1e-10)
        result['upper_shadow'] = (high - np.maximum(close, open_price)) / (high - low + 1e-10)
        result['lower_shadow'] = (np.minimum(close, open_price) - low) / (high - low + 1e-10)
        result['is_bullish'] = (close > open_price).astype(int)
        result['is_doji'] = (result['body_size'] < 0.1).astype(int)

        # ==========================================
        # 12. Support/Resistance proximity
        # ==========================================
        result['high_20'] = pd.Series(high).rolling(20).max().values
        result['low_20'] = pd.Series(low).rolling(20).min().values
        result['dist_to_high_20'] = (close - result['high_20']) / (close + 1e-10)
        result['dist_to_low_20'] = (close - result['low_20']) / (close + 1e-10)

        # ==========================================
        # 13. Volatility indicators
        # ==========================================
        returns = np.diff(close) / (close[:-1] + 1e-10)
        returns = np.insert(returns, 0, 0)
        result['returns'] = returns
        result['volatility_20'] = pd.Series(returns).rolling(20).std().values

        # ==========================================
        # 14. Trend strength
        # ==========================================
        result['adx'] = BinaryIndicators.adx(high, low, close)

        # ==========================================
        # 15. Price action features
        # ==========================================
        result['high_low_range'] = (high - low) / (close + 1e-10)
        result['close_position'] = (close - low) / (high - low + 1e-10)

        # ==========================================
        # 16. Temporal Features (cyclical encoding)
        # ==========================================
        if 'datetime' in result.columns:
            dt = pd.to_datetime(result['datetime'])
            hour = dt.dt.hour
            day_of_week = dt.dt.dayofweek

            result['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            result['hour_cos'] = np.cos(2 * np.pi * hour / 24)
            result['day_sin'] = np.sin(2 * np.pi * day_of_week / 7)
            result['day_cos'] = np.cos(2 * np.pi * day_of_week / 7)

            session = np.zeros(len(hour), dtype=int)
            session[(hour >= 8) & (hour < 13)] = 1
            session[(hour >= 13) & (hour < 22)] = 2
            result['session_asia'] = (session == 0).astype(int)
            result['session_london'] = (session == 1).astype(int)
            result['session_ny'] = (session == 2).astype(int)

        # ==========================================
        # EXPERT FEATURES (Phase 1)
        # ==========================================
        atr_vals = result['atr'].values

        result = BinaryIndicators._smart_money_features(result, close, high, low, open_price, atr_vals)
        result = BinaryIndicators._price_action_features(result, close, high, low, open_price, atr_vals)
        result = BinaryIndicators._volume_momentum_features(result, close, high, low, open_price, volume, atr_vals)
        result = BinaryIndicators._volatility_regime_features(result, close, high, low, atr_vals)
        result = BinaryIndicators._multi_timeframe_features(result, close)
        result = BinaryIndicators._confluence_scores(result)
        result = BinaryIndicators._atr_normalize(result, atr_vals)

        # Remplacer NaN et inf
        result = result.replace([np.inf, -np.inf], np.nan)
        result = result.ffill().fillna(0)

        return result

    # ------------------------------------------------------------------
    # Phase 1A: Smart Money Features (~12 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _smart_money_features(result, close, high, low, open_price, atr):
        n = len(close)
        lookback = 5

        # --- Market Structure: HH, HL, LH, LL ---
        swing_high = pd.Series(high).rolling(2 * lookback + 1, center=True).max().values
        swing_low = pd.Series(low).rolling(2 * lookback + 1, center=True).min().values
        is_swing_high = (high == swing_high).astype(float)
        is_swing_low = (low == swing_low).astype(float)

        # Higher-high / lower-low detection via rolling comparison
        prev_swing_h = pd.Series(swing_high).shift(lookback).values
        prev_swing_l = pd.Series(swing_low).shift(lookback).values
        result['sm_higher_high'] = ((swing_high > prev_swing_h) & (is_swing_high == 1)).astype(int)
        result['sm_lower_low'] = ((swing_low < prev_swing_l) & (is_swing_low == 1)).astype(int)
        result['sm_higher_low'] = ((swing_low > prev_swing_l) & (is_swing_low == 1)).astype(int)
        result['sm_lower_high'] = ((swing_high < prev_swing_h) & (is_swing_high == 1)).astype(int)

        # --- Order Blocks ---
        body = close - open_price
        move_after = pd.Series(close).shift(-3).values - close  # future 3-bar move
        bearish_candle = (body < 0).astype(float)
        bullish_candle = (body > 0).astype(float)
        # Bullish OB: bearish candle before strong up move
        result['sm_bull_ob'] = (bearish_candle * (move_after > 1.5 * atr)).astype(int)
        # Bearish OB: bullish candle before strong down move
        result['sm_bear_ob'] = (bullish_candle * (move_after < -1.5 * atr)).astype(int)

        # --- Fair Value Gaps ---
        high_shifted2 = pd.Series(high).shift(2).values
        low_current = low
        fvg_bull = np.maximum(low_current - high_shifted2, 0) / (atr + 1e-10)
        low_shifted2 = pd.Series(low).shift(2).values
        high_current = high
        fvg_bear = np.maximum(low_shifted2 - high_current, 0) / (atr + 1e-10)
        result['sm_fvg_bull'] = fvg_bull
        result['sm_fvg_bear'] = fvg_bear

        # --- Liquidity Zones ---
        rolling_high_20 = pd.Series(high).rolling(20).max().values
        rolling_low_20 = pd.Series(low).rolling(20).min().values
        rolling_high_50 = pd.Series(high).rolling(50).max().values
        rolling_low_50 = pd.Series(low).rolling(50).min().values
        result['sm_dist_liq_high_20'] = (close - rolling_high_20) / (atr + 1e-10)
        result['sm_dist_liq_low_20'] = (close - rolling_low_20) / (atr + 1e-10)
        result['sm_dist_liq_high_50'] = (close - rolling_high_50) / (atr + 1e-10)
        result['sm_dist_liq_low_50'] = (close - rolling_low_50) / (atr + 1e-10)

        # --- Break of Structure ---
        prev_high_5 = pd.Series(high).rolling(lookback).max().shift(1).values
        prev_low_5 = pd.Series(low).rolling(lookback).min().shift(1).values
        result['sm_bos_bull'] = (close > prev_high_5).astype(int)
        result['sm_bos_bear'] = (close < prev_low_5).astype(int)

        return result

    # ------------------------------------------------------------------
    # Phase 1B: Price Action Features (~10 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _price_action_features(result, close, high, low, open_price, atr):
        n = len(close)

        # --- Pivot Support/Resistance (rolling 20) ---
        pivot = (high + low + close) / 3
        result['pa_pivot'] = (close - pd.Series(pivot).rolling(20).mean().values) / (atr + 1e-10)
        result['pa_r1'] = (2 * pivot - low - close) / (atr + 1e-10)
        result['pa_s1'] = (close - (2 * pivot - high)) / (atr + 1e-10)

        # --- EMA slopes (normalized by ATR) ---
        ema20 = pd.Series(close).ewm(span=20).mean()
        ema50 = pd.Series(close).ewm(span=50).mean()
        result['pa_ema20_slope'] = (ema20 - ema20.shift(5)).values / (atr + 1e-10)
        result['pa_ema50_slope'] = (ema50 - ema50.shift(5)).values / (atr + 1e-10)

        # --- Pin Bar ---
        candle_range = high - low + 1e-10
        body_abs = np.abs(close - open_price)
        upper_wick = high - np.maximum(close, open_price)
        lower_wick = np.minimum(close, open_price) - low
        body_pct = body_abs / candle_range
        upper_pct = upper_wick / candle_range
        lower_pct = lower_wick / candle_range
        result['pa_pin_bar_bull'] = ((body_pct < 0.3) & (lower_pct > 0.6)).astype(int)
        result['pa_pin_bar_bear'] = ((body_pct < 0.3) & (upper_pct > 0.6)).astype(int)

        # --- Engulfing ---
        prev_body = pd.Series(close - open_price).shift(1).values
        curr_body = close - open_price
        prev_body_abs = np.abs(prev_body)
        curr_body_abs = np.abs(curr_body)
        result['pa_bull_engulf'] = ((curr_body > 0) & (prev_body < 0) & (curr_body_abs > prev_body_abs)).astype(int)
        result['pa_bear_engulf'] = ((curr_body < 0) & (prev_body > 0) & (curr_body_abs > prev_body_abs)).astype(int)

        # --- Inside / Outside Bar ---
        prev_high = pd.Series(high).shift(1).values
        prev_low = pd.Series(low).shift(1).values
        result['pa_inside_bar'] = ((high <= prev_high) & (low >= prev_low)).astype(int)
        result['pa_outside_bar'] = ((high > prev_high) & (low < prev_low)).astype(int)

        return result

    # ------------------------------------------------------------------
    # Phase 1C: Volume & Momentum Features (~10 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _volume_momentum_features(result, close, high, low, open_price, volume, atr):
        close_s = pd.Series(close)
        vol_s = pd.Series(volume)

        # --- OBV ---
        direction = np.sign(np.diff(close))
        direction = np.insert(direction, 0, 0)
        obv = np.cumsum(direction * volume)
        result['vm_obv'] = obv
        result['vm_obv_slope'] = pd.Series(obv).rolling(14).apply(
            lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) == 14 else 0, raw=False
        ).values

        # --- Volume MA Ratio ---
        vol_sma20 = vol_s.rolling(20).mean().values
        result['vm_vol_ratio'] = volume / (vol_sma20 + 1e-10)

        # --- MFI (Money Flow Index) ---
        tp = (high + low + close) / 3
        raw_mf = tp * volume
        mf_direction = np.diff(tp)
        mf_direction = np.insert(mf_direction, 0, 0)
        pos_mf = np.where(mf_direction > 0, raw_mf, 0)
        neg_mf = np.where(mf_direction < 0, raw_mf, 0)
        pos_mf_sum = pd.Series(pos_mf).rolling(14).sum().values
        neg_mf_sum = pd.Series(neg_mf).rolling(14).sum().values
        mfi = 100 - (100 / (1 + pos_mf_sum / (neg_mf_sum + 1e-10)))
        result['vm_mfi'] = mfi

        # --- VWAP deviation ---
        cum_vol = np.cumsum(volume)
        cum_tp_vol = np.cumsum(tp * volume)
        vwap = cum_tp_vol / (cum_vol + 1e-10)
        result['vm_vwap_dev'] = (close - vwap) / (atr + 1e-10)

        # --- RSI Divergence ---
        rsi_14 = result['rsi_14'].values if 'rsi_14' in result.columns else BinaryIndicators.rsi(close, 14)
        price_change_10 = close_s.diff(10).values
        rsi_change_10 = pd.Series(rsi_14).diff(10).values
        # Divergence: price and RSI move in opposite directions
        result['vm_rsi_divergence'] = np.sign(price_change_10) * np.sign(rsi_change_10) * -1

        # --- Additional momentum ---
        result['vm_momentum_accel'] = pd.Series(close_s.diff(5).values).diff(5).values / (atr + 1e-10)
        result['vm_vol_price_corr'] = pd.Series(volume).rolling(20).corr(close_s).values

        # --- Cumulative Volume Delta proxy ---
        buy_vol = volume * ((close - low) / (high - low + 1e-10))
        sell_vol = volume * ((high - close) / (high - low + 1e-10))
        result['vm_cvd'] = pd.Series(buy_vol - sell_vol).rolling(20).sum().values / (vol_sma20 * 20 + 1e-10)

        return result

    # ------------------------------------------------------------------
    # Phase 1D: Volatility Regime Features (~5 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _volatility_regime_features(result, close, high, low, atr):
        atr_s = pd.Series(atr)

        # --- ATR Percentile ---
        result['vr_atr_percentile'] = atr_s.rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == 100 else 0.5, raw=False
        ).values

        # --- BB Width Percentile ---
        bb_width = result['bb_width'].values if 'bb_width' in result.columns else np.zeros(len(close))
        bb_s = pd.Series(bb_width)
        result['vr_bb_width_pct'] = bb_s.rolling(100).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) == 100 else 0.5, raw=False
        ).values

        # --- Volatility Regime (0=low, 1=med, 2=high, 3=extreme) ---
        atr_pct = result['vr_atr_percentile'].values
        regime = np.zeros(len(close), dtype=int)
        regime[atr_pct >= 0.25] = 1
        regime[atr_pct >= 0.50] = 2
        regime[atr_pct >= 0.85] = 3
        result['vr_regime'] = regime

        # --- Historical Volatility (log returns std 20) ---
        log_returns = np.log(close / (np.roll(close, 1) + 1e-10))
        log_returns[0] = 0
        result['vr_hist_vol_20'] = pd.Series(log_returns).rolling(20).std().values

        # --- Volatility contraction/expansion ---
        result['vr_vol_change'] = atr_s.pct_change(10).values

        return result

    # ------------------------------------------------------------------
    # Phase 1E: Multi-Timeframe Features (~5 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _multi_timeframe_features(result, close):
        n = len(close)

        # Proxy MTF using larger rolling windows (no actual resampling needed for 1H)
        # 4H ~ 4x period, Daily ~ 24x period
        ema20_1h = pd.Series(close).ewm(span=20).mean()
        ema20_4h = pd.Series(close).ewm(span=80).mean()   # 20 * 4
        ema20_daily = pd.Series(close).ewm(span=480).mean()  # 20 * 24

        # Trend = sign of slope over lookback
        def trend_sign(series, lookback=5):
            return np.sign((series - series.shift(lookback)).values)

        result['mtf_trend_1h'] = trend_sign(ema20_1h, 5)
        result['mtf_trend_4h'] = trend_sign(ema20_4h, 20)
        result['mtf_trend_daily'] = trend_sign(ema20_daily, 120)

        # MTF alignment: sum of trends, normalized to [-1, +1]
        t1 = result['mtf_trend_1h'].values
        t4 = result['mtf_trend_4h'].values
        td = result['mtf_trend_daily'].values
        result['mtf_alignment'] = (t1 + t4 + td) / 3.0

        # Distance from daily EMA
        result['mtf_dist_daily_ema'] = (close - ema20_daily.values) / (result['atr'].values + 1e-10)

        return result

    # ------------------------------------------------------------------
    # Phase 1F: Confluence Scores (~5 features)
    # ------------------------------------------------------------------
    @staticmethod
    def _confluence_scores(result):
        # --- Trend Confluence ---
        ema_align = np.sign(result.get('pa_ema20_slope', pd.Series(0)).values if isinstance(result.get('pa_ema20_slope'), pd.Series) else result.get('pa_ema20_slope', np.zeros(len(result))))
        if isinstance(ema_align, (int, float)):
            ema_align = np.full(len(result), ema_align)

        adx_norm = np.clip(result['adx'].values / 50.0, 0, 1) if 'adx' in result.columns else np.zeros(len(result))
        mtf = result['mtf_alignment'].values if 'mtf_alignment' in result.columns else np.zeros(len(result))
        result['cf_trend'] = (np.sign(result['pa_ema20_slope'].values) + adx_norm * np.sign(result['pa_ema20_slope'].values) + mtf) / 3.0

        # --- Momentum Confluence ---
        rsi_zone = np.where(result['rsi_14'].values > 50, 1, -1) if 'rsi_14' in result.columns else np.zeros(len(result))
        macd_dir = np.sign(result['macd_hist'].values) if 'macd_hist' in result.columns else np.zeros(len(result))
        mom_dir = np.sign(result['momentum_10'].values) if 'momentum_10' in result.columns else np.zeros(len(result))
        result['cf_momentum'] = (rsi_zone + macd_dir + mom_dir) / 3.0

        # --- Volume Confluence ---
        obv_dir = np.sign(result['vm_obv_slope'].values) if 'vm_obv_slope' in result.columns else np.zeros(len(result))
        vol_ratio = np.clip(result['vm_vol_ratio'].values - 1, -1, 1) if 'vm_vol_ratio' in result.columns else np.zeros(len(result))
        mfi_zone = np.where(result['vm_mfi'].values > 50, 1, -1) if 'vm_mfi' in result.columns else np.zeros(len(result))
        result['cf_volume'] = (obv_dir + vol_ratio + mfi_zone) / 3.0

        # --- Setup Quality ---
        result['cf_setup_quality'] = (np.abs(result['cf_trend'].values) +
                                      np.abs(result['cf_momentum'].values) +
                                      np.abs(result['cf_volume'].values)) / 3.0

        # --- Overall direction signal ---
        result['cf_direction'] = result['cf_trend'].values + result['cf_momentum'].values + result['cf_volume'].values

        return result

    # ------------------------------------------------------------------
    # Phase 1G: ATR Normalization
    # ------------------------------------------------------------------
    @staticmethod
    def _atr_normalize(result, atr):
        """Normalize price-based features by ATR for cross-asset compatibility"""
        price_features = ['macd', 'macd_signal', 'macd_hist', 'bb_upper', 'bb_middle', 'bb_lower']
        for feat in price_features:
            if feat in result.columns:
                result[f'{feat}_norm'] = result[feat].values / (atr + 1e-10)
        return result

    # ------------------------------------------------------------------
    # Existing static indicator methods (unchanged)
    # ------------------------------------------------------------------
    @staticmethod
    def rsi(close, period=14):
        delta = np.diff(close)
        delta = np.insert(delta, 0, 0)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = pd.Series(gain).rolling(period).mean().values
        avg_loss = pd.Series(loss).rolling(period).mean().values
        rs = avg_gain / (avg_loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def stochastic(high, low, close, k_period=14, d_period=3):
        lowest_low = pd.Series(low).rolling(k_period).min().values
        highest_high = pd.Series(high).rolling(k_period).max().values
        k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)
        d = pd.Series(k).rolling(d_period).mean().values
        return k, d

    @staticmethod
    def macd(close, fast=12, slow=26, signal=9):
        ema_fast = pd.Series(close).ewm(span=fast).mean().values
        ema_slow = pd.Series(close).ewm(span=slow).mean().values
        macd_line = ema_fast - ema_slow
        signal_line = pd.Series(macd_line).ewm(span=signal).mean().values
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(close, period=20, std_dev=2):
        middle = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = middle + std_dev * std
        lower = middle - std_dev * std
        return upper, middle, lower

    @staticmethod
    def sma(close, period):
        return pd.Series(close).rolling(period).mean().values

    @staticmethod
    def ema(close, period):
        return pd.Series(close).ewm(span=period).mean().values

    @staticmethod
    def atr(high, low, close, period=14):
        prev_close = pd.Series(close).shift(1).values
        tr1 = high - low
        tr2 = np.abs(high - prev_close)
        tr3 = np.abs(low - prev_close)
        tr = np.maximum(tr1, np.maximum(tr2, tr3))
        atr = pd.Series(tr).rolling(period).mean().values
        return atr

    @staticmethod
    def williams_r(high, low, close, period=14):
        highest_high = pd.Series(high).rolling(period).max().values
        lowest_low = pd.Series(low).rolling(period).min().values
        wr = -100 * (highest_high - close) / (highest_high - lowest_low + 1e-10)
        return wr

    @staticmethod
    def cci(high, low, close, period=20):
        tp = (high + low + close) / 3
        sma = pd.Series(tp).rolling(period).mean().values
        mad = pd.Series(tp).rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x)))).values
        cci = (tp - sma) / (0.015 * mad + 1e-10)
        return cci

    @staticmethod
    def adx(high, low, close, period=14):
        prev_close = pd.Series(close).shift(1).values
        prev_high = pd.Series(high).shift(1).values
        prev_low = pd.Series(low).shift(1).values
        tr = np.maximum(high - low,
                       np.maximum(np.abs(high - prev_close),
                                  np.abs(low - prev_close)))
        plus_dm = np.where((high - prev_high) > (prev_low - low),
                          np.maximum(high - prev_high, 0), 0)
        minus_dm = np.where((prev_low - low) > (high - prev_high),
                           np.maximum(prev_low - low, 0), 0)
        atr = pd.Series(tr).rolling(period).mean().values
        plus_di = 100 * pd.Series(plus_dm).rolling(period).mean().values / (atr + 1e-10)
        minus_di = 100 * pd.Series(minus_dm).rolling(period).mean().values / (atr + 1e-10)
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = pd.Series(dx).rolling(period).mean().values
        return adx


class BinaryLabelGenerator:
    """Generateur de labels pour le trading binaire"""

    @staticmethod
    def generate_labels(df, lookahead=5, threshold_pct=0.0002):
        """Genere les labels CALL/PUT (ancien - garde pour compatibilite)"""
        close = df['close'].values
        labels = np.ones(len(close), dtype=int)
        for i in range(len(close) - lookahead):
            future_close = close[i + lookahead]
            current_close = close[i]
            pct_change = (future_close - current_close) / current_close
            if pct_change > threshold_pct:
                labels[i] = 2
            elif pct_change < -threshold_pct:
                labels[i] = 0
        return labels

    @staticmethod
    def generate_binary_labels(df, lookahead=5, threshold_pct=0.0001):
        """Genere des labels binaires (UP/DOWN) - ancien methode"""
        close = df['close'].values
        labels = np.full(len(close), np.nan)
        for i in range(len(close) - lookahead):
            pct_change = (close[i + lookahead] - close[i]) / (close[i] + 1e-10)
            if pct_change > threshold_pct:
                labels[i] = 1
            elif pct_change < -threshold_pct:
                labels[i] = 0
        return labels

    @staticmethod
    def generate_triple_barrier_labels(df, tp_mult=2.0, sl_mult=1.5, max_holding=10):
        """
        Triple Barrier Labels - logique trader reelle.

        Pour chaque barre i:
          entry = close[i]
          upper_barrier = entry + tp_mult * ATR[i]
          lower_barrier = entry - sl_mult * ATR[i]

          Scanner barres i+1 a i+max_holding:
            Si high[j] >= upper -> Label 1 (CALL)
            Si low[j] <= lower  -> Label 0 (PUT)
            Si aucune barriere  -> NaN (exclure)

        Returns: array of labels (0, 1, or NaN)
        """
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values

        # Compute ATR
        atr = BinaryIndicators.atr(high, low, close, period=14)

        n = len(close)
        labels = np.full(n, np.nan)

        for i in range(n - max_holding):
            entry = close[i]
            atr_i = atr[i]
            if np.isnan(atr_i) or atr_i < 1e-10:
                continue

            upper_barrier = entry + tp_mult * atr_i
            lower_barrier = entry - sl_mult * atr_i

            for j in range(i + 1, min(i + max_holding + 1, n)):
                hit_upper = high[j] >= upper_barrier
                hit_lower = low[j] <= lower_barrier

                if hit_upper and hit_lower:
                    # Both hit on same bar: use close direction
                    if close[j] >= entry:
                        labels[i] = 1
                    else:
                        labels[i] = 0
                    break
                elif hit_upper:
                    labels[i] = 1  # CALL
                    break
                elif hit_lower:
                    labels[i] = 0  # PUT
                    break
            # If no barrier hit -> remains NaN (excluded)

        return labels


class BinaryModelTrainer:
    """Entraineur de modeles ML pour trading binaire - Version Expert"""

    def __init__(self, model_dir="saved_models/binary"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.scaler = RobustScaler()
        self.feature_columns = None
        self.selected_feature_indices = None

    def prepare_data(self, df, lookahead=5, sequence_length=30,
                     asset_id=None, num_assets=1,
                     return_sequences=True, use_triple_barrier=True):
        """
        Prepare les donnees pour l'entrainement.

        Args:
            return_sequences: True -> (X_3d, y) pour neural nets
                             False -> (X_2d, y) pour XGBoost/LightGBM
            use_triple_barrier: True -> triple barrier labels
        """
        # Calcule les indicateurs experts
        df_indicators = BinaryIndicators.calculate_all(df)

        # Genere les labels
        if use_triple_barrier:
            labels = BinaryLabelGenerator.generate_triple_barrier_labels(
                df_indicators, tp_mult=2.0, sl_mult=1.5, max_holding=10
            )
        else:
            labels = BinaryLabelGenerator.generate_binary_labels(
                df_indicators, lookahead, threshold_pct=0.0001
            )

        df_indicators['target'] = labels

        # Feature columns
        exclude_cols = ['datetime', 'date', 'target', 'open', 'high', 'low', 'close',
                       'volume', 'adj close']
        self.feature_columns = [col for col in df_indicators.columns
                               if col.lower() not in exclude_cols]

        # Add asset one-hot encoding
        if num_assets > 1 and asset_id is not None:
            for i in range(num_assets):
                col_name = f'asset_{i}'
                df_indicators[col_name] = 1 if i == asset_id else 0
                if col_name not in self.feature_columns:
                    self.feature_columns.append(col_name)

        X = df_indicators[self.feature_columns].values
        y = df_indicators['target'].values

        if return_sequences:
            # 3D sequences for neural nets
            X_seq = []
            y_seq = []
            for i in range(len(X) - sequence_length - lookahead):
                label = y[i + sequence_length]
                if np.isnan(label):
                    continue
                X_seq.append(X[i:i+sequence_length])
                y_seq.append(int(label))

            if len(X_seq) == 0:
                return np.array([]), np.array([])

            return np.array(X_seq), np.array(y_seq)
        else:
            # 2D flat data for tabular models
            # Use a warmup period to avoid NaN-heavy rows
            warmup = max(sequence_length, 100)
            X_flat = X[warmup:]
            y_flat = y[warmup:]

            # Remove NaN labels
            valid_mask = ~np.isnan(y_flat)
            X_flat = X_flat[valid_mask]
            y_flat = y_flat[valid_mask].astype(int)

            if len(X_flat) == 0:
                return np.array([]), np.array([])

            return X_flat, y_flat

    def select_features(self, X_train, y_train, feature_names, top_k=80, corr_threshold=0.95):
        """
        Feature Selection:
        1. Train quick XGBoost (100 trees, depth=4)
        2. Extract feature_importances_
        3. Remove features with correlation > 0.95
        4. Keep top_k features
        5. Save selected_feature_indices
        """
        print("\n  Feature Selection...")

        # Step 1: Quick XGBoost for importance
        quick_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            use_label_encoder=False, eval_metric='logloss',
            verbosity=0, random_state=42
        )
        quick_model.fit(X_train, y_train)
        importances = quick_model.feature_importances_

        # Step 2: Remove high-correlation features
        df_feats = pd.DataFrame(X_train, columns=feature_names)
        corr_matrix = df_feats.corr().abs()

        # Upper triangle
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop_corr = set()
        for col in upper.columns:
            high_corr = upper.index[upper[col] > corr_threshold].tolist()
            if high_corr:
                # Drop the one with lower importance
                col_idx = feature_names.index(col) if col in feature_names else -1
                for hc in high_corr:
                    hc_idx = feature_names.index(hc) if hc in feature_names else -1
                    if col_idx >= 0 and hc_idx >= 0:
                        if importances[col_idx] >= importances[hc_idx]:
                            to_drop_corr.add(hc)
                        else:
                            to_drop_corr.add(col)

        # Step 3: Rank remaining by importance
        remaining_indices = [i for i, name in enumerate(feature_names) if name not in to_drop_corr]
        remaining_importances = [(i, importances[i]) for i in remaining_indices]
        remaining_importances.sort(key=lambda x: x[1], reverse=True)

        # Step 4: Keep top_k
        selected = remaining_importances[:top_k]
        self.selected_feature_indices = [s[0] for s in selected]

        selected_names = [feature_names[i] for i in self.selected_feature_indices]
        print(f"  -> Removed {len(to_drop_corr)} correlated features")
        print(f"  -> Selected {len(self.selected_feature_indices)} / {len(feature_names)} features")
        print(f"  -> Top 10 features: {selected_names[:10]}")

        return self.selected_feature_indices

    def apply_feature_selection(self, X, is_3d=False):
        """Apply feature selection to data"""
        if self.selected_feature_indices is None:
            return X
        if is_3d:
            return X[:, :, self.selected_feature_indices]
        else:
            return X[:, self.selected_feature_indices]

    def walk_forward_evaluate(self, X, y, n_splits=5):
        """
        Walk-Forward Validation with TimeSeriesSplit on XGBoost.
        Scaler fit uniquement sur train de chaque fold.
        """
        print(f"\n  Walk-Forward Validation ({n_splits} splits)...")
        tscv = TimeSeriesSplit(n_splits=n_splits)

        fold_accuracies = []
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]

            # Fit scaler on train only
            scaler_fold = RobustScaler()
            X_train_fold = scaler_fold.fit_transform(X_train_fold)
            X_val_fold = scaler_fold.transform(X_val_fold)

            # Quick XGBoost
            model = xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                use_label_encoder=False, eval_metric='logloss',
                verbosity=0, random_state=42
            )
            model.fit(X_train_fold, y_train_fold)
            accuracy = model.score(X_val_fold, y_val_fold)
            fold_accuracies.append(accuracy)
            print(f"    Fold {fold+1}/{n_splits}: accuracy = {accuracy*100:.2f}%")

        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)
        print(f"  -> Walk-Forward Mean: {mean_acc*100:.2f}% (+/- {std_acc*100:.2f}%)")

        return mean_acc, std_acc, fold_accuracies

    def train_xgboost(self, X_train, y_train, X_val, y_val, class_weight=None):
        """Train XGBoost classifier"""
        # Convert class weights to scale_pos_weight
        scale_pos = 1.0
        if class_weight is not None and 0 in class_weight and 1 in class_weight:
            scale_pos = class_weight[1] / class_weight[0]

        model = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            use_label_encoder=False, eval_metric='logloss',
            verbosity=0, random_state=42,
            early_stopping_rounds=30
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        return model

    def train_lightgbm(self, X_train, y_train, X_val, y_val, class_weight=None):
        """Train LightGBM classifier"""
        scale_pos = 1.0
        if class_weight is not None and 0 in class_weight and 1 in class_weight:
            scale_pos = class_weight[1] / class_weight[0]

        model = lgb.LGBMClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            verbosity=-1, random_state=42
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False)]
        )
        return model

    def build_lstm_model(self, input_shape):
        """Construit un modele LSTM pour predictions binaires"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            BatchNormalization(),
            Dropout(0.4),
            LSTM(32, return_sequences=True),
            BatchNormalization(),
            Dropout(0.4),
            LSTM(16, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=l2(1e-4)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(16, activation='relu', kernel_regularizer=l2(1e-4)),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.0005),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_gru_model(self, input_shape):
        """Construit un modele GRU pour predictions binaires"""
        model = Sequential([
            GRU(64, return_sequences=True, input_shape=input_shape),
            BatchNormalization(),
            Dropout(0.4),
            GRU(32, return_sequences=True),
            BatchNormalization(),
            Dropout(0.4),
            GRU(16, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu', kernel_regularizer=l2(1e-4)),
            Dense(16, activation='relu', kernel_regularizer=l2(1e-4)),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.0005),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_cnn_lstm_model(self, input_shape):
        """Modele hybride CNN-LSTM"""
        model = Sequential([
            Conv1D(32, 3, activation='relu', input_shape=input_shape),
            MaxPooling1D(2),
            Conv1D(64, 3, activation='relu'),
            BatchNormalization(),
            Dropout(0.4),
            LSTM(32, return_sequences=True),
            LSTM(16, return_sequences=False),
            BatchNormalization(),
            Dropout(0.4),
            Dense(32, activation='relu', kernel_regularizer=l2(1e-4)),
            Dense(16, activation='relu', kernel_regularizer=l2(1e-4)),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer=Adam(learning_rate=0.0005),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def build_attention_model(self, input_shape):
        """Modele avec mecanisme d'attention"""
        inputs = Input(shape=input_shape)
        x = Bidirectional(LSTM(32, return_sequences=True))(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        attention_output = MultiHeadAttention(num_heads=4, key_dim=16)(x, x)
        x = LayerNormalization()(attention_output + x)
        x = Bidirectional(LSTM(16, return_sequences=True))(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(32, activation='relu', kernel_regularizer=l2(1e-4))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        x = Dense(16, activation='relu', kernel_regularizer=l2(1e-4))(x)
        outputs = Dense(1, activation='sigmoid')(x)
        model = Model(inputs, outputs)
        model.compile(optimizer=Adam(learning_rate=0.0005),
                      loss='binary_crossentropy', metrics=['accuracy'])
        return model

    def train_model(self, model, X_train, y_train, X_val, y_val, model_name,
                    epochs=100, class_weight=None):
        """Entraine un modele neural net"""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6),
            ModelCheckpoint(
                os.path.join(self.model_dir, f'{model_name}_best.keras'),
                monitor='val_loss', save_best_only=True
            )
        ]
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=64,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1
        )
        return history

    def analyze_confidence(self, model_name, y_true, y_proba, thresholds=None):
        """
        Analyse predictions par seuil de confiance.
        Retourne le seuil optimal (accuracy max avec coverage >= 20%).
        """
        if thresholds is None:
            thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]

        print(f"\n  Analyse confiance - {model_name}:")
        best_threshold = 0.50
        best_accuracy = 0.0

        for thresh in thresholds:
            # Predictions with confidence >= threshold
            confident_mask = (y_proba >= thresh) | (y_proba <= (1.0 - thresh))
            coverage = np.mean(confident_mask)

            if coverage > 0:
                preds = (y_proba[confident_mask] > 0.5).astype(int)
                accuracy = np.mean(preds == y_true[confident_mask])
            else:
                accuracy = 0.0

            print(f"    Seuil >= {thresh:.2f}: accuracy = {accuracy*100:.1f}%, coverage = {coverage*100:.1f}%")

            if accuracy > best_accuracy and coverage >= 0.20:
                best_accuracy = accuracy
                best_threshold = thresh

        print(f"    -> Seuil optimal: {best_threshold:.2f} (accuracy={best_accuracy*100:.1f}%)")
        return best_threshold, best_accuracy

    def train_all_models(self, X_2d, y_2d, X_3d, y_3d, test_size=0.2):
        """
        Entraine tous les modeles:
        - XGBoost + LightGBM (2D data)
        - LSTM + GRU + CNN-LSTM + Attention (3D sequences)
        - Ensemble voting
        """

        # =============================================
        # Split 2D data (tabular models)
        # =============================================
        split_2d = int(len(X_2d) * (1 - test_size))
        X_train_2d, X_val_2d = X_2d[:split_2d], X_2d[split_2d:]
        y_train_2d, y_val_2d = y_2d[:split_2d], y_2d[split_2d:]

        # Scaler for 2D
        scaler_2d = RobustScaler()
        X_train_2d_scaled = scaler_2d.fit_transform(X_train_2d)
        X_val_2d_scaled = scaler_2d.transform(X_val_2d)

        # =============================================
        # Split 3D data (neural nets)
        # =============================================
        split_3d = int(len(X_3d) * (1 - test_size))
        X_train_3d, X_val_3d = X_3d[:split_3d], X_3d[split_3d:]
        y_train_3d, y_val_3d = y_3d[:split_3d], y_3d[split_3d:]

        # Scaler for 3D (fit on train)
        n_samples, seq_len, n_features = X_train_3d.shape
        X_train_3d_2d = X_train_3d.reshape(-1, n_features)
        self.scaler.fit(X_train_3d_2d)
        X_train_3d_scaled = self.scaler.transform(X_train_3d_2d).reshape(n_samples, seq_len, n_features)
        X_val_3d_2d = X_val_3d.reshape(-1, n_features)
        X_val_3d_scaled = self.scaler.transform(X_val_3d_2d).reshape(X_val_3d.shape[0], seq_len, n_features)

        # Info
        print(f"\n  Donnees 2D - Train: {X_train_2d.shape}, Val: {X_val_2d.shape}")
        print(f"  Donnees 3D - Train: {X_train_3d.shape}, Val: {X_val_3d.shape}")
        print(f"  Distribution 2D train: PUT={np.sum(y_train_2d==0)}, CALL={np.sum(y_train_2d==1)}")
        print(f"  Distribution 3D train: PUT={np.sum(y_train_3d==0)}, CALL={np.sum(y_train_3d==1)}")

        # Class weights
        classes = np.unique(y_train_2d.astype(int))
        weights = compute_class_weight('balanced', classes=classes, y=y_train_2d.astype(int))
        class_weight = dict(zip(classes, weights))
        print(f"  Class weights: {class_weight}")

        results = {}
        all_val_probas = {}

        # =============================================
        # TABULAR MODELS (XGBoost + LightGBM)
        # =============================================
        print(f"\n{'='*60}")
        print(f"Entrainement: XGBoost")
        print(f"{'='*60}")
        xgb_model = self.train_xgboost(X_train_2d_scaled, y_train_2d,
                                        X_val_2d_scaled, y_val_2d, class_weight)
        xgb_accuracy = xgb_model.score(X_val_2d_scaled, y_val_2d)
        xgb_proba = xgb_model.predict_proba(X_val_2d_scaled)[:, 1]
        xgb_pred = (xgb_proba > 0.5).astype(int)
        print(f"  XGBoost Accuracy: {xgb_accuracy*100:.2f}%")
        print(classification_report(y_val_2d, xgb_pred, target_names=['PUT', 'CALL']))

        # Save XGBoost
        joblib.dump(xgb_model, os.path.join(self.model_dir, 'binary_xgboost.pkl'))
        results['binary_xgboost'] = {'accuracy': float(xgb_accuracy)}
        all_val_probas['binary_xgboost'] = (xgb_proba, y_val_2d)

        # Feature importance
        if hasattr(xgb_model, 'feature_importances_') and self.feature_columns:
            feat_names = self.feature_columns
            if self.selected_feature_indices is not None:
                feat_names = [self.feature_columns[i] for i in self.selected_feature_indices]
            importances = xgb_model.feature_importances_
            top_indices = np.argsort(importances)[::-1][:20]
            print("\n  XGBoost Top 20 Features:")
            for rank, idx in enumerate(top_indices):
                name = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
                print(f"    {rank+1}. {name}: {importances[idx]:.4f}")

        print(f"\n{'='*60}")
        print(f"Entrainement: LightGBM")
        print(f"{'='*60}")
        lgb_model = self.train_lightgbm(X_train_2d_scaled, y_train_2d,
                                         X_val_2d_scaled, y_val_2d, class_weight)
        lgb_accuracy = lgb_model.score(X_val_2d_scaled, y_val_2d)
        lgb_proba = lgb_model.predict_proba(X_val_2d_scaled)[:, 1]
        lgb_pred = (lgb_proba > 0.5).astype(int)
        print(f"  LightGBM Accuracy: {lgb_accuracy*100:.2f}%")
        print(classification_report(y_val_2d, lgb_pred, target_names=['PUT', 'CALL']))

        # Save LightGBM
        joblib.dump(lgb_model, os.path.join(self.model_dir, 'binary_lightgbm.pkl'))
        results['binary_lightgbm'] = {'accuracy': float(lgb_accuracy)}
        all_val_probas['binary_lightgbm'] = (lgb_proba, y_val_2d)

        # =============================================
        # NEURAL NET MODELS (3D sequences)
        # =============================================
        input_shape = (X_train_3d_scaled.shape[1], X_train_3d_scaled.shape[2])

        nn_models_to_train = {
            'binary_lstm': self.build_lstm_model(input_shape),
            'binary_gru': self.build_gru_model(input_shape),
            'binary_cnn_lstm': self.build_cnn_lstm_model(input_shape),
            'binary_attention': self.build_attention_model(input_shape)
        }

        trained_nn_models = {}
        for name, model in nn_models_to_train.items():
            print(f"\n{'='*60}")
            print(f"Entrainement: {name}")
            print(f"{'='*60}")

            history = self.train_model(
                model, X_train_3d_scaled, y_train_3d,
                X_val_3d_scaled, y_val_3d, name,
                class_weight=class_weight
            )

            loss, accuracy = model.evaluate(X_val_3d_scaled, y_val_3d, verbose=0)
            y_pred_proba = model.predict(X_val_3d_scaled, verbose=0).flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)

            print(f"\n  {name} - Accuracy: {accuracy*100:.2f}%, Loss: {loss:.4f}")
            print(classification_report(y_val_3d, y_pred, target_names=['PUT', 'CALL']))

            model.save(os.path.join(self.model_dir, f'{name}.keras'))
            trained_nn_models[name] = model

            results[name] = {
                'accuracy': float(accuracy),
                'loss': float(loss),
                'history': {
                    'accuracy': [float(v) for v in history.history['accuracy']],
                    'val_accuracy': [float(v) for v in history.history['val_accuracy']],
                    'loss': [float(v) for v in history.history['loss']],
                    'val_loss': [float(v) for v in history.history['val_loss']]
                }
            }
            all_val_probas[name] = (y_pred_proba, y_val_3d)

        # =============================================
        # ENSEMBLE VOTING (neural nets only, same val set)
        # =============================================
        print(f"\n{'='*60}")
        print("Ensemble Voting (neural nets - majorite)")
        print(f"{'='*60}")

        nn_preds = []
        for name, model in trained_nn_models.items():
            pred_proba = model.predict(X_val_3d_scaled, verbose=0).flatten()
            nn_preds.append((pred_proba > 0.5).astype(int))

        ensemble_preds = np.round(np.mean(nn_preds, axis=0)).astype(int)
        ensemble_accuracy = np.mean(ensemble_preds == y_val_3d.astype(int))
        print(f"  Ensemble NN Accuracy: {ensemble_accuracy*100:.2f}%")
        print(classification_report(y_val_3d, ensemble_preds, target_names=['PUT', 'CALL']))

        results['ensemble_voting'] = {
            'accuracy': float(ensemble_accuracy),
            'models': list(trained_nn_models.keys())
        }

        # =============================================
        # CONFIDENCE ANALYSIS
        # =============================================
        print(f"\n{'='*60}")
        print("Analyse par seuil de confiance")
        print(f"{'='*60}")

        confidence_results = {}
        for model_name, (probas, y_true) in all_val_probas.items():
            best_thresh, best_acc = self.analyze_confidence(model_name, y_true, probas)
            confidence_results[model_name] = {
                'optimal_threshold': float(best_thresh),
                'high_conf_accuracy': float(best_acc)
            }

        # =============================================
        # SAVE EVERYTHING
        # =============================================
        # Save 2D scaler separately for tabular models
        joblib.dump(scaler_2d, os.path.join(self.model_dir, 'binary_scaler_2d.pkl'))
        # Save 3D scaler for neural nets
        joblib.dump(self.scaler, os.path.join(self.model_dir, 'binary_scaler.pkl'))
        joblib.dump(self.feature_columns, os.path.join(self.model_dir, 'binary_features.pkl'))

        if self.selected_feature_indices is not None:
            joblib.dump(self.selected_feature_indices,
                       os.path.join(self.model_dir, 'selected_feature_indices.pkl'))

        # Ensemble config
        ensemble_config = {
            'models': list(trained_nn_models.keys()) + ['binary_xgboost', 'binary_lightgbm'],
            'accuracy': float(ensemble_accuracy),
            'method': 'majority_vote',
            'confidence_thresholds': confidence_results
        }
        with open(os.path.join(self.model_dir, 'ensemble_config.json'), 'w') as f:
            json.dump(ensemble_config, f, indent=2)

        # Training results
        with open(os.path.join(self.model_dir, 'binary_training_results.json'), 'w') as f:
            json.dump(results, f, indent=2)

        return results


def main():
    """Point d'entree principal - Pipeline Expert"""

    print("="*60)
    print("  ProTrendEA - Entrainement Expert Trading Binaire")
    print("  (XGBoost + LightGBM + Neural Nets + Triple Barrier)")
    print("="*60)

    # Configuration
    DATA_DIR = "data/binary"
    MODEL_DIR = "saved_models/binary"
    SEQUENCE_LENGTH = 30
    LOOKAHEAD = 5
    DAYS_HISTORY = 365

    # =============================================
    # [1/7] Collecte des donnees
    # =============================================
    print("\n[1/7] Collecte des donnees...")
    collector = BinaryDataCollector(DATA_DIR)
    all_data = collector.collect_all_assets(days=DAYS_HISTORY)

    if not all_data:
        print("Erreur: Aucune donnee collectee!")
        return

    # =============================================
    # [2/7] Feature Engineering expert (~150 features)
    # =============================================
    print("\n[2/7] Feature Engineering expert...")
    trainer = BinaryModelTrainer(MODEL_DIR)
    asset_list = list(all_data.keys())
    num_assets = len(asset_list)

    all_X_2d = []
    all_y_2d = []
    all_X_3d = []
    all_y_3d = []

    for asset_id, symbol in enumerate(asset_list):
        print(f"  Processing {symbol} ({asset_id+1}/{num_assets})...")
        try:
            df = all_data[symbol]

            # 2D data for tabular models
            X_2d, y_2d = trainer.prepare_data(
                df, lookahead=LOOKAHEAD, sequence_length=SEQUENCE_LENGTH,
                asset_id=asset_id, num_assets=num_assets,
                return_sequences=False, use_triple_barrier=True
            )
            if len(X_2d) > 0:
                all_X_2d.append(X_2d)
                all_y_2d.append(y_2d)

            # 3D data for neural nets
            X_3d, y_3d = trainer.prepare_data(
                df, lookahead=LOOKAHEAD, sequence_length=SEQUENCE_LENGTH,
                asset_id=asset_id, num_assets=num_assets,
                return_sequences=True, use_triple_barrier=True
            )
            if len(X_3d) > 0:
                all_X_3d.append(X_3d)
                all_y_3d.append(y_3d)
                print(f"    -> 2D: {len(X_2d)} samples, 3D: {len(X_3d)} sequences")

        except Exception as e:
            print(f"    -> Erreur: {e}")
            import traceback
            traceback.print_exc()

    if not all_X_2d or not all_X_3d:
        print("Erreur: Aucune donnee preparee!")
        return

    X_2d_combined = np.concatenate(all_X_2d, axis=0)
    y_2d_combined = np.concatenate(all_y_2d, axis=0)
    X_3d_combined = np.concatenate(all_X_3d, axis=0)
    y_3d_combined = np.concatenate(all_y_3d, axis=0)

    print(f"\n  Donnees 2D totales: {X_2d_combined.shape}")
    print(f"  Donnees 3D totales: {X_3d_combined.shape}")
    print(f"  Distribution 2D: PUT={np.sum(y_2d_combined==0)}, CALL={np.sum(y_2d_combined==1)}")
    print(f"  Nombre de features: {X_2d_combined.shape[1]}")

    # =============================================
    # [3/7] Triple Barrier Labels (deja fait dans prepare_data)
    # =============================================
    print("\n[3/7] Triple Barrier Labels appliques.")

    # =============================================
    # [4/7] Feature Selection (150 -> ~80 features)
    # =============================================
    print("\n[4/7] Feature Selection...")
    feature_names = list(trainer.feature_columns)
    selected_indices = trainer.select_features(
        X_2d_combined, y_2d_combined, feature_names, top_k=80
    )

    # Apply selection
    X_2d_combined = trainer.apply_feature_selection(X_2d_combined, is_3d=False)
    X_3d_combined = trainer.apply_feature_selection(X_3d_combined, is_3d=True)
    print(f"  -> Donnees apres selection: 2D={X_2d_combined.shape}, 3D={X_3d_combined.shape}")

    # =============================================
    # [5/7] Walk-Forward Validation (5 folds)
    # =============================================
    print("\n[5/7] Walk-Forward Validation...")
    wf_mean, wf_std, wf_folds = trainer.walk_forward_evaluate(X_2d_combined, y_2d_combined, n_splits=5)

    # =============================================
    # [6/7] Entrainement final (6 modeles + ensemble)
    # =============================================
    print("\n[6/7] Entrainement final de tous les modeles...")
    results = trainer.train_all_models(X_2d_combined, y_2d_combined,
                                       X_3d_combined, y_3d_combined)

    # =============================================
    # [7/7] Resume + sauvegarde
    # =============================================
    print("\n" + "="*60)
    print("  RESUME DE L'ENTRAINEMENT EXPERT")
    print("="*60)

    print(f"\n  Walk-Forward Accuracy: {wf_mean*100:.2f}% (+/- {wf_std*100:.2f}%)")

    for name, res in results.items():
        acc = res['accuracy'] * 100
        extra = ""
        if 'loss' in res:
            extra = f", Loss: {res['loss']:.4f}"
        print(f"  {name}: {acc:.2f}%{extra}")

    # Best model
    model_results = {k: v for k, v in results.items() if k != 'ensemble_voting'}
    best_model = max(model_results.items(), key=lambda x: x[1]['accuracy'])
    print(f"\n  *** Meilleur modele: {best_model[0]} ({best_model[1]['accuracy']*100:.2f}%) ***")

    print(f"\n  Modeles sauvegardes dans: {MODEL_DIR}")
    print("\n  Entrainement expert termine!")


if __name__ == "__main__":
    main()
