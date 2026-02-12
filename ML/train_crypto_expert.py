"""
ProTrendEA - Entrainement Expert des Modeles ML pour Crypto
Utilise les techniques des meilleurs traders professionnels de crypto-monnaies

Features:
- 60+ indicateurs techniques avances
- Ichimoku, VWAP, Volume Profile, Fibonacci
- Market Structure Analysis (HH/HL, LL/LH)
- Candlestick Patterns Recognition
- Fear & Greed Proxy
- Multi-timeframe Analysis
- Ensemble Learning optimise
"""

import os
import sys
import json
import logging
import pickle
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.crypto_data_collector import CryptoDataCollector
from training.expert_crypto_indicators import ExpertCryptoIndicators

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExpertCryptoTrainer:
    """
    Entraineur expert pour modeles ML crypto.
    Integre les strategies des meilleurs traders professionnels.
    """

    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.models_dir = os.path.join(
            os.path.dirname(__file__),
            'saved_models', 'crypto'
        )
        os.makedirs(self.models_dir, exist_ok=True)

        # Parametres adaptes a la volatilite crypto
        self.crypto_params = {
            'lookback_bars': 30,           # Barres pour evaluer resultats
            'min_profit_pct': 0.8,         # 0.8% min pour profitable
            'atr_sl_multiplier': 2.0,      # Stop loss en ATR
            'atr_tp_multiplier': 4.0,      # Take profit en ATR
            'trend_confirmation_bars': 5,   # Barres pour confirmer tendance
        }

    def _load_config(self, config_path: Optional[str]) -> Dict:
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'config', 'binance_config.yaml'
            )

        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        return {}

    def collect_and_prepare_data(self, symbols: List[str] = None,
                                  interval: str = '15m',
                                  lookback_days: int = 365) -> pd.DataFrame:
        """
        Collecte les donnees et calcule tous les indicateurs experts.
        """
        if symbols is None:
            symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'XRPUSDT']

        logger.info("="*60)
        logger.info("COLLECTE DES DONNEES HISTORIQUES")
        logger.info("="*60)

        collector = CryptoDataCollector()
        all_data = []

        for symbol in symbols:
            logger.info(f"\nCollecte {symbol} ({lookback_days} jours, {interval})...")

            start_date = datetime.now() - timedelta(days=lookback_days)
            df = collector.fetch_historical_klines(symbol, interval, start_date)

            if df.empty:
                logger.warning(f"Pas de donnees pour {symbol}")
                continue

            # Calcule tous les indicateurs experts
            df = self._calculate_all_expert_indicators(df)
            df['symbol'] = symbol

            logger.info(f"  {symbol}: {len(df)} bougies, {len(df.columns)} features")
            all_data.append(df)

        if not all_data:
            logger.error("Aucune donnee collectee!")
            return pd.DataFrame()

        combined = pd.concat(all_data, ignore_index=True)
        logger.info(f"\nTotal: {len(combined)} lignes pour {len(all_data)} symboles")

        return combined

    def _calculate_all_expert_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcule tous les indicateurs techniques de niveau expert.
        60+ features utilisees par les traders professionnels.
        """
        df = df.copy()

        # Extract OHLCV
        open_ = df['open'].values
        high = df['high'].values
        low = df['low'].values
        close = df['close'].values
        volume = df['volume'].values

        # =====================================================================
        # 1. INDICATEURS DE BASE (existants)
        # =====================================================================
        # EMAs multiples
        for period in [8, 13, 21, 34, 55, 89, 144, 200]:
            df[f'ema_{period}'] = ExpertCryptoIndicators._ema(close, period)

        # RSI
        df['rsi_14'] = ExpertCryptoIndicators._rsi(close, 14)
        df['rsi_7'] = ExpertCryptoIndicators._rsi(close, 7)
        df['rsi_21'] = ExpertCryptoIndicators._rsi(close, 21)

        # MACD
        ema_12 = ExpertCryptoIndicators._ema(close, 12)
        ema_26 = ExpertCryptoIndicators._ema(close, 26)
        df['macd'] = ema_12 - ema_26
        df['macd_signal'] = ExpertCryptoIndicators._ema(df['macd'].values, 9)
        df['macd_histogram'] = df['macd'] - df['macd_signal']

        # Bollinger Bands
        bb_period = 20
        df['bb_middle'] = df['close'].rolling(window=bb_period).mean()
        rolling_std = df['close'].rolling(window=bb_period).std()
        df['bb_upper'] = df['bb_middle'] + 2 * rolling_std
        df['bb_lower'] = df['bb_middle'] - 2 * rolling_std
        df['bb_position'] = (close - df['bb_lower'].values) / (
            df['bb_upper'].values - df['bb_lower'].values + 1e-10)

        # ATR
        df['atr_14'] = ExpertCryptoIndicators._atr(high, low, close, 14)
        df['atr_7'] = ExpertCryptoIndicators._atr(high, low, close, 7)

        # =====================================================================
        # 2. INDICATEURS AVANCES (nouveaux - niveau expert)
        # =====================================================================

        # Ichimoku Cloud
        ichimoku = ExpertCryptoIndicators.ichimoku_cloud(high, low, close)
        for key, values in ichimoku.items():
            df[key] = values

        # SuperTrend
        supertrend = ExpertCryptoIndicators.supertrend(high, low, close)
        for key, values in supertrend.items():
            df[key] = values

        # VWAP
        vwap = ExpertCryptoIndicators.vwap(high, low, close, volume)
        for key, values in vwap.items():
            df[key] = values

        # OBV (On-Balance Volume)
        obv = ExpertCryptoIndicators.obv(close, volume)
        for key, values in obv.items():
            df[key] = values

        # Money Flow Index
        df['mfi'] = ExpertCryptoIndicators.mfi(high, low, close, volume)

        # Volume Profile
        vol_profile = ExpertCryptoIndicators.volume_profile(close, volume)
        for key, values in vol_profile.items():
            df[key] = values

        # Stochastic RSI
        stoch_rsi = ExpertCryptoIndicators.stochastic_rsi(close)
        for key, values in stoch_rsi.items():
            df[key] = values

        # Williams %R
        df['williams_r'] = ExpertCryptoIndicators.williams_r(high, low, close)

        # CCI
        df['cci'] = ExpertCryptoIndicators.cci(high, low, close)

        # Rate of Change
        df['roc_12'] = ExpertCryptoIndicators.roc(close, 12)
        df['roc_24'] = ExpertCryptoIndicators.roc(close, 24)

        # Keltner Channels
        keltner = ExpertCryptoIndicators.keltner_channels(high, low, close)
        for key, values in keltner.items():
            df[key] = values

        # Donchian Channels
        donchian = ExpertCryptoIndicators.donchian_channels(high, low)
        for key, values in donchian.items():
            df[key] = values

        # Historical Volatility
        df['hist_volatility'] = ExpertCryptoIndicators.historical_volatility(close)

        # Market Structure
        mkt_structure = ExpertCryptoIndicators.market_structure(high, low, close)
        for key, values in mkt_structure.items():
            df[key] = values

        # Fibonacci Levels
        fib = ExpertCryptoIndicators.fibonacci_levels(high, low, close)
        for key, values in fib.items():
            df[key] = values

        # Candlestick Patterns
        patterns = ExpertCryptoIndicators.candlestick_patterns(open_, high, low, close)
        for key, values in patterns.items():
            df[key] = values

        # Fear & Greed Proxy
        fear_greed = ExpertCryptoIndicators.fear_greed_proxy(close, volume, high, low)
        for key, values in fear_greed.items():
            df[key] = values

        # Trend Strength
        trend = ExpertCryptoIndicators.trend_strength(close)
        for key, values in trend.items():
            df[key] = values

        # =====================================================================
        # 3. FEATURES DERIVEES (combinaisons strategiques)
        # =====================================================================

        # EMA Slopes (vitesse de changement)
        df['ema_8_slope'] = df['ema_8'].diff(3) / df['ema_8'].shift(3) * 100
        df['ema_21_slope'] = df['ema_21'].diff(3) / df['ema_21'].shift(3) * 100

        # EMA Crosses
        df['ema_8_21_cross'] = np.sign(df['ema_8'] - df['ema_21'])
        df['ema_21_55_cross'] = np.sign(df['ema_21'] - df['ema_55'])
        df['ema_55_200_cross'] = np.sign(df['ema_55'] - df['ema_200'])

        # Price vs EMAs
        df['price_vs_ema_8'] = (close - df['ema_8'].values) / df['ema_8'].values * 100
        df['price_vs_ema_21'] = (close - df['ema_21'].values) / df['ema_21'].values * 100
        df['price_vs_ema_55'] = (close - df['ema_55'].values) / df['ema_55'].values * 100
        df['price_vs_ema_200'] = (close - df['ema_200'].values) / df['ema_200'].values * 100

        # RSI Divergences (simplified)
        price_change_14 = df['close'].diff(14)
        rsi_change_14 = df['rsi_14'].diff(14)
        df['rsi_divergence'] = np.sign(price_change_14) - np.sign(rsi_change_14)

        # Volume Analysis
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        df['volume_trend'] = df['volume_sma_20'].diff(5)

        # Volatility regime
        df['volatility_regime'] = pd.cut(df['hist_volatility'],
                                         bins=[0, 0.3, 0.6, 1.0, float('inf')],
                                         labels=[0, 1, 2, 3]).astype(float)

        # Multi-timeframe trend alignment (simplified with rolling windows)
        df['trend_4h'] = np.sign(df['close'].rolling(16).mean() - df['close'].rolling(64).mean())
        df['trend_1d'] = np.sign(df['close'].rolling(96).mean() - df['close'].rolling(192).mean())

        # Remove NaN values
        df = df.dropna()

        logger.info(f"  {len(df.columns)} indicateurs calcules")

        return df

    def create_labels(self, df: pd.DataFrame) -> np.ndarray:
        """
        Cree les labels pour l'entrainement avec methode de labeling professionnel.
        Triple Barrier Method inspire (simplifie).
        """
        logger.info("Creation des labels avec methode Triple Barrier...")

        close = df['close'].values
        atr = df['atr_14'].values if 'atr_14' in df.columns else np.ones(len(close))

        n = len(close)
        labels = np.zeros(n)

        lookback = self.crypto_params['lookback_bars']
        sl_mult = self.crypto_params['atr_sl_multiplier']
        tp_mult = self.crypto_params['atr_tp_multiplier']

        for i in range(n - lookback):
            entry_price = close[i]
            current_atr = atr[i] if atr[i] > 0 else entry_price * 0.02

            # Niveaux Stop Loss et Take Profit
            stop_loss_long = entry_price - sl_mult * current_atr
            take_profit_long = entry_price + tp_mult * current_atr
            stop_loss_short = entry_price + sl_mult * current_atr
            take_profit_short = entry_price - tp_mult * current_atr

            # Simule le trade sur les barres futures
            future_close = close[i+1:i+lookback+1]
            future_high = df['high'].values[i+1:i+lookback+1] if 'high' in df.columns else future_close
            future_low = df['low'].values[i+1:i+lookback+1] if 'low' in df.columns else future_close

            # Check Long trade
            long_tp_hit = np.any(future_high >= take_profit_long)
            long_sl_hit = np.any(future_low <= stop_loss_long)

            # Check Short trade
            short_tp_hit = np.any(future_low <= take_profit_short)
            short_sl_hit = np.any(future_high >= stop_loss_short)

            # Determine label
            if long_tp_hit and not long_sl_hit:
                labels[i] = 1  # BUY
            elif short_tp_hit and not short_sl_hit:
                labels[i] = -1  # SELL
            elif long_tp_hit and long_sl_hit:
                # Which hit first?
                tp_idx = np.argmax(future_high >= take_profit_long)
                sl_idx = np.argmax(future_low <= stop_loss_long)
                if tp_idx < sl_idx:
                    labels[i] = 1
            elif short_tp_hit and short_sl_hit:
                tp_idx = np.argmax(future_low <= take_profit_short)
                sl_idx = np.argmax(future_high >= stop_loss_short)
                if tp_idx < sl_idx:
                    labels[i] = -1

        # Stats
        buy_count = np.sum(labels == 1)
        sell_count = np.sum(labels == -1)
        hold_count = np.sum(labels == 0)

        logger.info(f"Labels: BUY={buy_count}, SELL={sell_count}, HOLD={hold_count}")

        return labels

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Retourne les colonnes de features a utiliser pour l'entrainement.
        """
        exclude_cols = ['timestamp', 'open_time', 'close_time', 'symbol',
                        'open', 'high', 'low', 'close', 'volume', 'quote_volume',
                        'trades', 'taker_buy_base', 'taker_buy_quote', 'ignore']

        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols

    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare les donnees pour l'entrainement.
        """
        feature_cols = self.get_feature_columns(df)
        labels = self.create_labels(df)

        X = df[feature_cols].values.astype(np.float32)
        y = labels

        # Align and clean
        min_len = min(len(X), len(y))
        X = X[:min_len]
        y = y[:min_len]

        # Remove NaN/Inf
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isinf(X).any(axis=1) | np.isnan(y))
        X = X[valid_mask]
        y = y[valid_mask]

        logger.info(f"Donnees preparees: {X.shape[0]} samples, {X.shape[1]} features")

        return X, y, feature_cols

    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray,
                      feature_names: List[str]) -> Dict:
        """Entraine XGBoost avec hyperparametres optimises pour crypto"""
        try:
            import xgboost as xgb
        except ImportError:
            logger.error("XGBoost non installe: pip install xgboost")
            return {}

        logger.info("\n" + "="*50)
        logger.info("ENTRAINEMENT XGBOOST")
        logger.info("="*50)

        # Convert labels (-1,0,1) to (0,1,2)
        y_train_xgb = y_train.copy()
        y_train_xgb[y_train_xgb == -1] = 2
        y_val_xgb = y_val.copy()
        y_val_xgb[y_val_xgb == -1] = 2

        # Hyperparametres optimises pour crypto
        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective='multi:softprob',
            num_class=3,
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            X_train, y_train_xgb,
            eval_set=[(X_val, y_val_xgb)],
            verbose=False
        )

        # Evaluation
        train_acc = model.score(X_train, y_train_xgb)
        val_acc = model.score(X_val, y_val_xgb)

        logger.info(f"XGBoost - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Feature importance
        importance = model.feature_importances_
        top_features = sorted(zip(feature_names, importance),
                            key=lambda x: x[1], reverse=True)[:10]
        logger.info("Top 10 features:")
        for feat, imp in top_features:
            logger.info(f"  {feat}: {imp:.4f}")

        # Save
        model_path = os.path.join(self.models_dir, 'xgboost')
        os.makedirs(model_path, exist_ok=True)

        model.save_model(os.path.join(model_path, 'xgboost_crypto.json'))

        meta = {
            'train_accuracy': float(train_acc),
            'val_accuracy': float(val_acc),
            'n_features': len(feature_names),
            'feature_names': feature_names,
            'top_features': [(f, float(i)) for f, i in top_features],
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto_expert'
        }
        with open(os.path.join(model_path, 'xgboost_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        return {'model': model, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray,
                            feature_names: List[str]) -> Dict:
        """Entraine Random Forest optimise"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        logger.info("\n" + "="*50)
        logger.info("ENTRAINEMENT RANDOM FOREST")
        logger.info("="*50)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train_scaled, y_train)

        train_acc = model.score(X_train_scaled, y_train)
        val_acc = model.score(X_val_scaled, y_val)

        logger.info(f"Random Forest - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Save
        model_path = os.path.join(self.models_dir, 'random_forest')
        os.makedirs(model_path, exist_ok=True)

        with open(os.path.join(model_path, 'rf_crypto.pkl'), 'wb') as f:
            pickle.dump(model, f)
        with open(os.path.join(model_path, 'rf_scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)

        meta = {
            'train_accuracy': float(train_acc),
            'val_accuracy': float(val_acc),
            'n_features': len(feature_names),
            'feature_names': feature_names,
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto_expert'
        }
        with open(os.path.join(model_path, 'rf_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        return {'model': model, 'scaler': scaler, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   feature_names: List[str]) -> Dict:
        """Entraine LSTM avance"""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
            from tensorflow.keras.layers import Bidirectional, GRU
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            from tensorflow.keras.regularizers import l2
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            logger.error("TensorFlow non installe: pip install tensorflow")
            return {}

        logger.info("\n" + "="*50)
        logger.info("ENTRAINEMENT LSTM BIDIRECTIONNEL")
        logger.info("="*50)

        sequence_length = 60

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train, sequence_length)
        X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val, sequence_length)

        if len(X_train_seq) < 100:
            logger.warning("Pas assez de donnees pour LSTM")
            return {}

        # Convert labels to categorical
        y_train_cat = tf.keras.utils.to_categorical(y_train_seq + 1, 3)
        y_val_cat = tf.keras.utils.to_categorical(y_val_seq + 1, 3)

        # Advanced LSTM model
        model = Sequential([
            Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.01)),
                         input_shape=(sequence_length, X_train.shape[1])),
            BatchNormalization(),
            Dropout(0.3),

            Bidirectional(LSTM(64, return_sequences=True)),
            BatchNormalization(),
            Dropout(0.3),

            LSTM(32, return_sequences=False),
            BatchNormalization(),
            Dropout(0.2),

            Dense(64, activation='relu', kernel_regularizer=l2(0.01)),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(3, activation='softmax')
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        callbacks = [
            EarlyStopping(patience=15, restore_best_weights=True, monitor='val_accuracy'),
            ReduceLROnPlateau(factor=0.5, patience=7, min_lr=1e-6)
        ]

        history = model.fit(
            X_train_seq, y_train_cat,
            validation_data=(X_val_seq, y_val_cat),
            epochs=100,
            batch_size=64,
            callbacks=callbacks,
            verbose=1
        )

        train_loss, train_acc = model.evaluate(X_train_seq, y_train_cat, verbose=0)
        val_loss, val_acc = model.evaluate(X_val_seq, y_val_cat, verbose=0)

        logger.info(f"LSTM - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Save
        model_path = os.path.join(self.models_dir, 'lstm')
        os.makedirs(model_path, exist_ok=True)

        model.save(os.path.join(model_path, 'lstm_crypto.h5'))

        config_data = {
            'sequence_length': sequence_length,
            'n_features': X_train.shape[1],
            'feature_names': feature_names,
            'scaler_mean': scaler.mean_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
            'train_accuracy': float(train_acc),
            'val_accuracy': float(val_acc),
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto_expert'
        }

        with open(os.path.join(model_path, 'lstm_config.json'), 'w') as f:
            json.dump(config_data, f, indent=2)

        return {'model': model, 'scaler': scaler, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_transformer(self, X_train: np.ndarray, y_train: np.ndarray,
                          X_val: np.ndarray, y_val: np.ndarray,
                          feature_names: List[str]) -> Dict:
        """Entraine Transformer avance"""
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            logger.error("PyTorch non installe: pip install torch")
            return {}

        logger.info("\n" + "="*50)
        logger.info("ENTRAINEMENT TRANSFORMER")
        logger.info("="*50)

        sequence_length = 60

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train, sequence_length)
        X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val, sequence_length)

        if len(X_train_seq) < 100:
            logger.warning("Pas assez de donnees pour Transformer")
            return {}

        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train_seq)
        y_train_t = torch.LongTensor(y_train_seq + 1)
        X_val_t = torch.FloatTensor(X_val_seq)
        y_val_t = torch.LongTensor(y_val_seq + 1)

        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64)

        # Advanced Transformer model
        class TradingTransformer(nn.Module):
            def __init__(self, input_dim, d_model=128, nhead=8, num_layers=3, num_classes=3):
                super().__init__()
                self.input_proj = nn.Linear(input_dim, d_model)
                self.pos_encoder = nn.Parameter(torch.randn(1, sequence_length, d_model) * 0.1)

                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dim_feedforward=256,
                    dropout=0.1, batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

                self.fc = nn.Sequential(
                    nn.Linear(d_model, 64),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(64, num_classes)
                )

            def forward(self, x):
                x = self.input_proj(x) + self.pos_encoder
                x = self.transformer(x)
                x = x.mean(dim=1)
                return self.fc(x)

        model = TradingTransformer(input_dim=X_train.shape[1])
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

        best_val_acc = 0
        patience = 15
        patience_counter = 0

        for epoch in range(100):
            model.train()
            train_correct = 0
            train_total = 0

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                _, predicted = outputs.max(1)
                train_total += y_batch.size(0)
                train_correct += predicted.eq(y_batch).sum().item()

            scheduler.step()

            # Validation
            model.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    outputs = model(X_batch)
                    _, predicted = outputs.max(1)
                    val_total += y_batch.size(0)
                    val_correct += predicted.eq(y_batch).sum().item()

            train_acc = train_correct / train_total
            val_acc = val_correct / val_total

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        model.load_state_dict(best_model_state)
        logger.info(f"Transformer - Best Val Acc: {best_val_acc:.4f}")

        # Save
        model_path = os.path.join(self.models_dir, 'transformer')
        os.makedirs(model_path, exist_ok=True)

        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {
                'input_dim': X_train.shape[1],
                'd_model': 128,
                'nhead': 8,
                'num_layers': 3,
                'sequence_length': sequence_length,
                'type': 'crypto_expert'
            },
            'scaler_mean': scaler.mean_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
            'feature_names': feature_names,
            'val_accuracy': best_val_acc
        }, os.path.join(model_path, 'transformer_crypto.pt'))

        return {'model': model, 'scaler': scaler, 'val_acc': best_val_acc}

    def _create_sequences(self, X: np.ndarray, y: np.ndarray,
                          seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cree des sequences pour les modeles sequentiels"""
        X_seq, y_seq = [], []
        for i in range(len(X) - seq_length):
            X_seq.append(X[i:i+seq_length])
            y_seq.append(y[i+seq_length-1])
        return np.array(X_seq), np.array(y_seq)

    def train_all_models(self) -> Dict:
        """
        Pipeline complet d'entrainement expert.
        """
        logger.info("\n" + "="*70)
        logger.info("   PROTRENDEA - ENTRAINEMENT EXPERT CRYPTO")
        logger.info("   Techniques des traders professionnels")
        logger.info("="*70)

        # Collect data
        df = self.collect_and_prepare_data(lookback_days=365)

        if df.empty:
            logger.error("Echec de la collecte de donnees!")
            return {}

        # Save data
        data_path = os.path.join(os.path.dirname(__file__), 'data', 'crypto')
        os.makedirs(data_path, exist_ok=True)
        df.to_csv(os.path.join(data_path, 'expert_training_data.csv'), index=False)
        logger.info(f"Donnees sauvegardees: {data_path}")

        # Prepare data
        X, y, feature_names = self.prepare_training_data(df)

        # Save feature names
        with open(os.path.join(self.models_dir, 'feature_names.json'), 'w') as f:
            json.dump(feature_names, f)

        # Split train/val (temporal split)
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        logger.info(f"\nSplit: {len(X_train)} train, {len(X_val)} validation")

        results = {}

        # Train all models
        results['xgboost'] = self.train_xgboost(X_train, y_train, X_val, y_val, feature_names)
        results['random_forest'] = self.train_random_forest(X_train, y_train, X_val, y_val, feature_names)
        results['lstm'] = self.train_lstm(X_train, y_train, X_val, y_val, feature_names)
        results['transformer'] = self.train_transformer(X_train, y_train, X_val, y_val, feature_names)

        # Summary
        logger.info("\n" + "="*70)
        logger.info("RESUME DE L'ENTRAINEMENT EXPERT")
        logger.info("="*70)

        for name, result in results.items():
            if result:
                val_acc = result.get('val_acc', 0)
                logger.info(f"  {name:15s}: Val Accuracy = {val_acc:.4f}")

        logger.info("="*70)
        logger.info(f"Modeles sauvegardes dans: {self.models_dir}")

        return results


def main():
    print("""
    ==================================================================
    |                                                                |
    |         PROTRENDEA - ENTRAINEMENT IA CRYPTO EXPERT             |
    |                                                                |
    |    Techniques utilisees par les meilleurs traders:             |
    |    - Ichimoku Cloud, VWAP, Volume Profile                      |
    |    - Market Structure (Higher Highs/Lows)                      |
    |    - Fibonacci Retracements dynamiques                         |
    |    - Candlestick Patterns Recognition                          |
    |    - Fear & Greed Index Proxy                                  |
    |    - Multi-timeframe Analysis                                  |
    |    - 60+ indicateurs techniques                                |
    |                                                                |
    ==================================================================
    """)

    trainer = ExpertCryptoTrainer()
    results = trainer.train_all_models()

    if results:
        print("\nEntrainement termine avec succes!")
        print("Les modeles sont prets a etre utilises pour le trading.")
    else:
        print("\nErreur lors de l'entrainement. Verifiez les logs.")


if __name__ == '__main__':
    main()
