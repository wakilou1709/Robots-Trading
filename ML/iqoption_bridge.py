"""
ProTrendEA - IQ Option Bridge pour Trading Binaire
Connexion et trading automatise sur IQ Option
"""

import os
import sys
import json
import time
import yaml
import logging
import threading
import requests
from datetime import datetime, timedelta
from collections import deque

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from iqoptionapi.stable_api import IQ_Option
    IQ_AVAILABLE = True
except ImportError:
    logger.warning("iqoptionapi non installe. Executez: pip install iqoptionapi")
    IQ_AVAILABLE = False

import numpy as np
import pandas as pd

# =============================================================================
# INDICATEURS BINAIRES SPECIALISES
# =============================================================================
class BinaryIndicators:
    """Indicateurs techniques optimises pour le trading binaire"""

    @staticmethod
    def calculate_all(df, config=None):
        """Calcule tous les indicateurs pour le trading binaire"""
        if config is None:
            config = {}

        # RSI
        df = BinaryIndicators.rsi(df, period=config.get('rsi_period', 14))

        # Stochastic
        df = BinaryIndicators.stochastic(df,
            k_period=config.get('stoch_k', 14),
            d_period=config.get('stoch_d', 3))

        # MACD
        df = BinaryIndicators.macd(df,
            fast=config.get('macd_fast', 12),
            slow=config.get('macd_slow', 26),
            signal=config.get('macd_signal', 9))

        # Bollinger Bands
        df = BinaryIndicators.bollinger_bands(df,
            period=config.get('bb_period', 20),
            std_dev=config.get('bb_std', 2.0))

        # Moving Averages
        df = BinaryIndicators.moving_averages(df,
            fast=config.get('ma_fast', 9),
            medium=config.get('ma_medium', 21),
            slow=config.get('ma_slow', 50))

        # ATR pour volatilite
        df = BinaryIndicators.atr(df, period=14)

        # Support/Resistance
        df = BinaryIndicators.support_resistance(df, window=20)

        # Candlestick Patterns
        df = BinaryIndicators.candlestick_patterns(df)

        # Momentum
        df = BinaryIndicators.momentum(df)

        # Williams %R
        df = BinaryIndicators.williams_r(df, period=14)

        # CCI
        df = BinaryIndicators.cci(df, period=20)

        return df

    @staticmethod
    def rsi(df, period=14):
        """Relative Strength Index"""
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, 0.0001)
        df['rsi'] = 100 - (100 / (1 + rs))
        return df

    @staticmethod
    def stochastic(df, k_period=14, d_period=3):
        """Stochastic Oscillator"""
        low_min = df['low'].rolling(window=k_period).min()
        high_max = df['high'].rolling(window=k_period).max()
        df['stoch_k'] = 100 * (df['close'] - low_min) / (high_max - low_min + 0.0001)
        df['stoch_d'] = df['stoch_k'].rolling(window=d_period).mean()
        return df

    @staticmethod
    def macd(df, fast=12, slow=26, signal=9):
        """MACD"""
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['macd'] = ema_fast - ema_slow
        df['macd_signal'] = df['macd'].ewm(span=signal, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        return df

    @staticmethod
    def bollinger_bands(df, period=20, std_dev=2.0):
        """Bollinger Bands"""
        df['bb_middle'] = df['close'].rolling(window=period).mean()
        std = df['close'].rolling(window=period).std()
        df['bb_upper'] = df['bb_middle'] + (std_dev * std)
        df['bb_lower'] = df['bb_middle'] - (std_dev * std)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 0.0001)
        return df

    @staticmethod
    def moving_averages(df, fast=9, medium=21, slow=50):
        """Moving Averages et croisements"""
        df['ema_fast'] = df['close'].ewm(span=fast, adjust=False).mean()
        df['ema_medium'] = df['close'].ewm(span=medium, adjust=False).mean()
        df['ema_slow'] = df['close'].ewm(span=slow, adjust=False).mean()

        # Croisements
        df['ema_cross_fast_medium'] = np.where(df['ema_fast'] > df['ema_medium'], 1, -1)
        df['ema_cross_medium_slow'] = np.where(df['ema_medium'] > df['ema_slow'], 1, -1)

        # Position du prix par rapport aux EMAs
        df['price_vs_ema'] = np.where(
            (df['close'] > df['ema_fast']) & (df['close'] > df['ema_medium']) & (df['close'] > df['ema_slow']), 1,
            np.where(
                (df['close'] < df['ema_fast']) & (df['close'] < df['ema_medium']) & (df['close'] < df['ema_slow']), -1, 0
            )
        )
        return df

    @staticmethod
    def atr(df, period=14):
        """Average True Range"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=period).mean()
        df['atr_pct'] = df['atr'] / df['close'] * 100
        return df

    @staticmethod
    def support_resistance(df, window=20):
        """Support et Resistance dynamiques"""
        df['resistance'] = df['high'].rolling(window=window).max()
        df['support'] = df['low'].rolling(window=window).min()
        df['sr_range'] = df['resistance'] - df['support']
        df['price_position'] = (df['close'] - df['support']) / (df['sr_range'] + 0.0001)
        return df

    @staticmethod
    def candlestick_patterns(df):
        """Detection des patterns de bougies"""
        # Corps et meches
        df['body'] = abs(df['close'] - df['open'])
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        df['total_range'] = df['high'] - df['low']

        # Doji
        df['is_doji'] = (df['body'] < df['total_range'] * 0.1).astype(int)

        # Marteau/Pendu
        df['is_hammer'] = ((df['lower_wick'] > df['body'] * 2) &
                          (df['upper_wick'] < df['body'] * 0.5)).astype(int)

        # Engulfing
        df['is_bullish_engulfing'] = ((df['close'] > df['open']) &
                                      (df['close'].shift() < df['open'].shift()) &
                                      (df['close'] > df['open'].shift()) &
                                      (df['open'] < df['close'].shift())).astype(int)

        df['is_bearish_engulfing'] = ((df['close'] < df['open']) &
                                      (df['close'].shift() > df['open'].shift()) &
                                      (df['close'] < df['open'].shift()) &
                                      (df['open'] > df['close'].shift())).astype(int)

        # Pin Bar
        df['is_pin_bar_bull'] = ((df['lower_wick'] > df['body'] * 2.5) &
                                  (df['upper_wick'] < df['body'])).astype(int)
        df['is_pin_bar_bear'] = ((df['upper_wick'] > df['body'] * 2.5) &
                                  (df['lower_wick'] < df['body'])).astype(int)

        return df

    @staticmethod
    def momentum(df, period=10):
        """Indicateurs de momentum"""
        df['momentum'] = df['close'] - df['close'].shift(period)
        df['roc'] = (df['close'] - df['close'].shift(period)) / df['close'].shift(period) * 100

        # Acceleration
        df['momentum_accel'] = df['momentum'] - df['momentum'].shift(1)

        return df

    @staticmethod
    def williams_r(df, period=14):
        """Williams %R"""
        highest_high = df['high'].rolling(window=period).max()
        lowest_low = df['low'].rolling(window=period).min()
        df['williams_r'] = -100 * (highest_high - df['close']) / (highest_high - lowest_low + 0.0001)
        return df

    @staticmethod
    def cci(df, period=20):
        """Commodity Channel Index"""
        tp = (df['high'] + df['low'] + df['close']) / 3
        sma = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        df['cci'] = (tp - sma) / (0.015 * mad + 0.0001)
        return df


# =============================================================================
# SIGNAUX DE TRADING BINAIRE
# =============================================================================
class BinarySignalGenerator:
    """Generateur de signaux pour trading binaire"""

    def __init__(self, config=None):
        self.config = config or {}
        self.min_confidence = self.config.get('min_confidence', 0.65)

    def generate_signals(self, df):
        """Genere les signaux CALL/PUT avec confiance"""
        signals = []

        # Derniere bougie
        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else last

        # ========== SIGNAUX CALL (UP) ==========
        call_score = 0
        call_reasons = []

        # RSI survente
        if last.get('rsi', 50) < 30:
            call_score += 2
            call_reasons.append("RSI survente")
        elif last.get('rsi', 50) < 40:
            call_score += 1
            call_reasons.append("RSI bas")

        # Stochastic survente + croisement haussier
        if last.get('stoch_k', 50) < 20 and last.get('stoch_k', 0) > last.get('stoch_d', 0):
            call_score += 2
            call_reasons.append("Stoch survente + cross")
        elif last.get('stoch_k', 50) < 30:
            call_score += 1
            call_reasons.append("Stoch bas")

        # MACD croisement haussier
        if last.get('macd_hist', 0) > 0 and prev.get('macd_hist', 0) <= 0:
            call_score += 2
            call_reasons.append("MACD cross haussier")
        elif last.get('macd_hist', 0) > prev.get('macd_hist', 0):
            call_score += 1
            call_reasons.append("MACD monte")

        # Bollinger - prix pres de la bande inferieure
        if last.get('bb_position', 0.5) < 0.1:
            call_score += 2
            call_reasons.append("BB bande inf")
        elif last.get('bb_position', 0.5) < 0.25:
            call_score += 1
            call_reasons.append("BB zone basse")

        # EMAs alignees haussier
        if last.get('price_vs_ema', 0) == 1:
            call_score += 2
            call_reasons.append("EMA bullish")
        elif last.get('ema_cross_fast_medium', 0) == 1:
            call_score += 1
            call_reasons.append("EMA fast > medium")

        # Patterns haussiers
        if last.get('is_bullish_engulfing', 0) == 1:
            call_score += 2
            call_reasons.append("Bullish engulfing")
        if last.get('is_pin_bar_bull', 0) == 1:
            call_score += 2
            call_reasons.append("Pin bar bull")
        if last.get('is_hammer', 0) == 1 and last.get('price_position', 0.5) < 0.3:
            call_score += 1
            call_reasons.append("Hammer bas")

        # Support
        if last.get('price_position', 0.5) < 0.15:
            call_score += 1
            call_reasons.append("Pres support")

        # Williams %R
        if last.get('williams_r', -50) < -80:
            call_score += 1
            call_reasons.append("Williams survente")

        # CCI
        if last.get('cci', 0) < -100:
            call_score += 1
            call_reasons.append("CCI survente")

        # ========== SIGNAUX PUT (DOWN) ==========
        put_score = 0
        put_reasons = []

        # RSI surachat
        if last.get('rsi', 50) > 70:
            put_score += 2
            put_reasons.append("RSI surachat")
        elif last.get('rsi', 50) > 60:
            put_score += 1
            put_reasons.append("RSI haut")

        # Stochastic surachat + croisement baissier
        if last.get('stoch_k', 50) > 80 and last.get('stoch_k', 100) < last.get('stoch_d', 100):
            put_score += 2
            put_reasons.append("Stoch surachat + cross")
        elif last.get('stoch_k', 50) > 70:
            put_score += 1
            put_reasons.append("Stoch haut")

        # MACD croisement baissier
        if last.get('macd_hist', 0) < 0 and prev.get('macd_hist', 0) >= 0:
            put_score += 2
            put_reasons.append("MACD cross baissier")
        elif last.get('macd_hist', 0) < prev.get('macd_hist', 0):
            put_score += 1
            put_reasons.append("MACD descend")

        # Bollinger - prix pres de la bande superieure
        if last.get('bb_position', 0.5) > 0.9:
            put_score += 2
            put_reasons.append("BB bande sup")
        elif last.get('bb_position', 0.5) > 0.75:
            put_score += 1
            put_reasons.append("BB zone haute")

        # EMAs alignees baissier
        if last.get('price_vs_ema', 0) == -1:
            put_score += 2
            put_reasons.append("EMA bearish")
        elif last.get('ema_cross_fast_medium', 0) == -1:
            put_score += 1
            put_reasons.append("EMA fast < medium")

        # Patterns baissiers
        if last.get('is_bearish_engulfing', 0) == 1:
            put_score += 2
            put_reasons.append("Bearish engulfing")
        if last.get('is_pin_bar_bear', 0) == 1:
            put_score += 2
            put_reasons.append("Pin bar bear")

        # Resistance
        if last.get('price_position', 0.5) > 0.85:
            put_score += 1
            put_reasons.append("Pres resistance")

        # Williams %R
        if last.get('williams_r', -50) > -20:
            put_score += 1
            put_reasons.append("Williams surachat")

        # CCI
        if last.get('cci', 0) > 100:
            put_score += 1
            put_reasons.append("CCI surachat")

        # ========== CALCUL FINAL ==========
        max_score = 15  # Score maximum possible

        if call_score > put_score and call_score >= 4:
            confidence = min(call_score / max_score + 0.3, 0.95)
            return {
                'signal': 'CALL',
                'confidence': confidence,
                'score': call_score,
                'reasons': call_reasons
            }
        elif put_score > call_score and put_score >= 4:
            confidence = min(put_score / max_score + 0.3, 0.95)
            return {
                'signal': 'PUT',
                'confidence': confidence,
                'score': put_score,
                'reasons': put_reasons
            }
        else:
            return {
                'signal': 'WAIT',
                'confidence': 0.0,
                'score': 0,
                'reasons': ['Pas de signal clair']
            }


# =============================================================================
# IQ OPTION BRIDGE
# =============================================================================
class IQOptionBridge:
    """Bridge de connexion a IQ Option"""

    def __init__(self, config_path=None):
        self.config = self._load_config(config_path)
        self.api = None
        self.connected = False
        self.balance = 0.0
        self.balance_type = "PRACTICE"

        # Stats
        self.trades_today = 0
        self.wins_today = 0
        self.losses_today = 0
        self.daily_profit = 0.0

        # Trading state
        self.trading_enabled = False
        self.last_trade_time = None
        self.consecutive_losses = 0
        self.active_trades = {}

        # Martingale state
        self.martingale_step = 0
        self.martingale_base_amount = self.config.get('trading', {}).get('default_amount', 2.0)
        self.current_amount = self.martingale_base_amount

        # Indicateurs et signaux
        self.indicators = BinaryIndicators()
        self.signal_generator = BinarySignalGenerator(self.config.get('ml', {}))

        # Historique
        self.trade_history = deque(maxlen=100)
        self.predictions = deque(maxlen=500)

        # Thread lock for active_trades access
        self._trades_lock = threading.Lock()

        # Dashboard URL
        self.dashboard_url = self.config.get('dashboard', {}).get('url', 'http://localhost:5000')

        logger.info("IQ Option Bridge initialise")

    def _load_config(self, config_path=None):
        """Charge la configuration"""
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'config', 'iqoption_config.yaml'
            )

        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        logger.warning(f"Config non trouvee: {config_path}")
        return {}

    def connect(self, email=None, password=None):
        """Connexion a IQ Option"""
        if not IQ_AVAILABLE:
            logger.error("iqoptionapi non installe!")
            return False

        email = email or self.config.get('connection', {}).get('email')
        password = password or self.config.get('connection', {}).get('password')

        if not email or not password:
            logger.error("Email ou mot de passe manquant!")
            return False

        logger.info(f"Connexion a IQ Option avec {email}...")

        try:
            self.api = IQ_Option(email, password)
            check, reason = self.api.connect()

            if check:
                self.connected = True
                self.balance_type = self.config.get('connection', {}).get('mode', 'PRACTICE')
                self.api.change_balance(self.balance_type)
                self.balance = self.api.get_balance()
                logger.info(f"Connecte! Balance: ${self.balance:.2f} ({self.balance_type})")
                return True
            else:
                logger.error(f"Echec connexion: {reason}")
                return False

        except Exception as e:
            logger.error(f"Erreur connexion: {e}")
            return False

    def disconnect(self):
        """Deconnexion"""
        if self.api:
            self.api.disconnect()
            self.connected = False
            logger.info("Deconnecte de IQ Option")

    def get_balance(self):
        """Recupere le solde actuel"""
        if self.connected and self.api:
            self.balance = self.api.get_balance()
        return self.balance

    def get_martingale_amount(self):
        """
        Calcule le montant selon la strategie Martingale.

        WARNING: For Martingale to recover losses with binary options,
        the multiplier must satisfy: multiplier >= (1 + 1/payout).
        For 80% payout: need multiplier >= 2.25 (not 1.5!).
        With multiplier=1.5 and payout=80%, a win after 1 loss still nets a loss.
        """
        martingale_config = self.config.get('trading', {}).get('martingale', {})

        if not martingale_config.get('enabled', False):
            return self.martingale_base_amount

        multiplier = martingale_config.get('multiplier', 1.5)
        max_steps = martingale_config.get('max_steps', 4)
        payout = self.config.get('trading', {}).get('payout_rate', 0.80)

        # Validate Martingale math
        min_multiplier = 1 + 1 / payout if payout > 0 else 2.0
        if multiplier < min_multiplier:
            logger.warning(
                f"Martingale multiplier ({multiplier}) too low for {payout*100:.0f}% payout. "
                f"Need >= {min_multiplier:.2f} to recover losses. "
                f"Current setup will NOT recover after a loss."
            )

        if self.martingale_step >= max_steps:
            # Reset si max steps atteint
            logger.warning(f"Martingale max steps ({max_steps}) atteint - Reset")
            self.martingale_step = 0
            self.current_amount = self.martingale_base_amount
            return self.current_amount

        # Calcul: base * (multiplier ^ step)
        self.current_amount = self.martingale_base_amount * (multiplier ** self.martingale_step)

        # Limite max
        max_amount = self.config.get('trading', {}).get('max_amount', 50.0)
        self.current_amount = min(self.current_amount, max_amount)

        logger.info(f"Martingale Step {self.martingale_step}: Mise ${self.current_amount:.2f}")
        return self.current_amount

    def reset_martingale(self):
        """Reset la sequence Martingale apres un gain"""
        self.martingale_step = 0
        self.current_amount = self.martingale_base_amount
        logger.info("Martingale RESET - Retour a la mise de base")

    def advance_martingale(self):
        """Avance d'un step dans la sequence Martingale apres une perte"""
        self.martingale_step += 1
        logger.info(f"Martingale avance au step {self.martingale_step}")

    def get_candles(self, asset, timeframe=60, count=100):
        """Recupere les bougies historiques

        Args:
            asset: Symbole de l'actif (ex: EURUSD)
            timeframe: Duree en secondes (60, 300, 900, etc.)
            count: Nombre de bougies
        """
        if not self.connected:
            return None

        try:
            candles = self.api.get_candles(asset, timeframe, count, time.time())
            if candles:
                df = pd.DataFrame(candles)
                # Handle different API formats
                if 'from' in df.columns:
                    df = df.rename(columns={'from': 'timestamp'})
                if 'at' in df.columns:
                    df = df.rename(columns={'at': 'timestamp'})
                # Ensure required columns exist
                required = ['open', 'close', 'high', 'low']
                if all(col in df.columns for col in required):
                    if 'volume' not in df.columns:
                        df['volume'] = 0
                    if 'timestamp' in df.columns:
                        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        except Exception as e:
            logger.error(f"Erreur recuperation candles {asset}: {e}")

        return None

    def analyze_asset(self, asset, timeframe=60):
        """Analyse un actif et genere un signal"""
        df = self.get_candles(asset, timeframe, 100)
        if df is None or len(df) < 50:
            return None

        # Calcule les indicateurs
        df = self.indicators.calculate_all(df)

        # Genere le signal
        signal = self.signal_generator.generate_signals(df)
        signal['asset'] = asset
        signal['timeframe'] = timeframe
        signal['timestamp'] = datetime.now().isoformat()

        return signal

    def place_trade(self, asset, direction, amount, expiration):
        """Place un trade binaire

        Args:
            asset: Symbole de l'actif
            direction: 'call' ou 'put'
            amount: Montant du trade
            expiration: Duree en secondes
        """
        if not self.connected or not self.trading_enabled:
            return None

        # Verification des limites
        if self.trades_today >= self.config.get('risk_management', {}).get('max_trades_per_day', 50):
            logger.warning("Limite de trades journaliers atteinte")
            return None

        if self.consecutive_losses >= self.config.get('risk_management', {}).get('max_consecutive_losses', 3):
            logger.warning("Trop de pertes consecutives, pause recommandee")
            return None

        try:
            logger.info(f"Placement trade: {direction.upper()} {asset} ${amount} exp:{expiration}s")

            check, trade_id = self.api.buy(amount, asset, direction, expiration)

            if check:
                self.trades_today += 1
                self.last_trade_time = datetime.now()

                trade_info = {
                    'id': trade_id,
                    'asset': asset,
                    'direction': direction.upper(),
                    'amount': amount,
                    'expiration': expiration,
                    'timestamp': datetime.now().isoformat(),
                    'status': 'OPEN'
                }

                self.active_trades[trade_id] = trade_info
                logger.info(f"Trade place! ID: {trade_id}")

                return trade_info
            else:
                logger.error(f"Echec placement trade: {trade_id}")
                return None

        except Exception as e:
            logger.error(f"Erreur placement trade: {e}")
            return None

    def check_trade_result(self, trade_id):
        """Verifie le resultat d'un trade"""
        if not self.connected:
            return None

        try:
            result = self.api.check_win_v4(trade_id)

            if result is not None:
                trade_info = self.active_trades.get(trade_id, {})

                if result > 0:
                    # Trade gagnant
                    self.wins_today += 1
                    self.daily_profit += result
                    self.consecutive_losses = 0
                    trade_info['result'] = 'WIN'
                    trade_info['profit'] = result
                    logger.info(f"Trade {trade_id} GAGNANT! +${result:.2f}")
                    # Reset Martingale apres gain
                    self.reset_martingale()
                else:
                    # Trade perdant
                    self.losses_today += 1
                    self.daily_profit += result
                    self.consecutive_losses += 1
                    trade_info['result'] = 'LOSS'
                    trade_info['profit'] = result
                    logger.info(f"Trade {trade_id} PERDANT! {result:.2f}")
                    # Avance Martingale apres perte
                    self.advance_martingale()

                trade_info['status'] = 'CLOSED'
                self.trade_history.append(trade_info)

                # Retire des trades actifs
                if trade_id in self.active_trades:
                    del self.active_trades[trade_id]

                return trade_info

        except Exception as e:
            logger.error(f"Erreur verification trade: {e}")

        return None

    def get_open_assets(self):
        """Recupere les actifs disponibles pour le trading"""
        if not self.connected:
            return []

        try:
            all_assets = self.api.get_all_open_time()
            available = []

            for asset_type in ['turbo', 'binary']:
                if asset_type in all_assets:
                    for asset, data in all_assets[asset_type].items():
                        if data.get('open'):
                            available.append({
                                'symbol': asset,
                                'type': asset_type,
                                'open': True
                            })

            return available
        except Exception as e:
            logger.error(f"Erreur recuperation actifs: {e}")
            return []

    def send_to_dashboard(self, data):
        """Envoie les donnees au dashboard"""
        try:
            url = f"{self.dashboard_url}/api/iqoption/update"
            response = requests.post(url, json=data, timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"Erreur envoi dashboard: {e}")
            return False

    def get_state(self):
        """Retourne l'etat actuel du bridge"""
        return {
            'connected': self.connected,
            'balance': self.balance,
            'balance_type': self.balance_type,
            'trading_enabled': self.trading_enabled,
            'trades_today': self.trades_today,
            'wins_today': self.wins_today,
            'losses_today': self.losses_today,
            'win_rate': (self.wins_today / self.trades_today * 100) if self.trades_today > 0 else 0,
            'daily_profit': self.daily_profit,
            'consecutive_losses': self.consecutive_losses,
            'active_trades': list(self.active_trades.values()),
            'trade_history': list(self.trade_history)[-20:],
            'predictions': list(self.predictions)[-10:],
            'last_update': datetime.now().isoformat()
        }

    def run(self):
        """Boucle principale de trading"""
        logger.info("Demarrage du trading binaire...")

        # Liste des actifs a trader
        assets_config = self.config.get('assets', {})
        assets_to_trade = []

        for category in ['forex', 'crypto', 'indices', 'commodities']:
            for asset in assets_config.get(category, []):
                if asset.get('enabled', True):
                    assets_to_trade.append(asset['symbol'])

        logger.info(f"Actifs configures: {assets_to_trade}")

        prediction_interval = self.config.get('ml', {}).get('prediction_interval', 30)
        min_confidence = self.config.get('ml', {}).get('min_confidence', 0.70)

        # Exponential backoff state for reconnection
        reconnect_delay = 10
        max_reconnect_delay = 300
        consecutive_errors = 0
        max_consecutive_errors = 20

        while True:
            try:
                if not self.connected:
                    logger.warning("Non connecte, tentative de reconnexion...")
                    if not self.connect():
                        logger.warning(f"Reconnexion echouee, attente {reconnect_delay}s...")
                        time.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
                        continue
                    # Reset backoff on successful connection
                    reconnect_delay = 10

                # Met a jour le solde
                self.get_balance()

                # Analyse chaque actif
                self.predictions.clear()
                best_signal = None
                best_confidence = 0

                for asset in assets_to_trade:
                    signal = self.analyze_asset(asset, 60)  # 1 minute candles

                    if signal:
                        self.predictions.append(signal)

                        if signal['signal'] != 'WAIT' and signal['confidence'] > best_confidence:
                            best_signal = signal
                            best_confidence = signal['confidence']

                # Verifie si objectif journalier atteint
                daily_target = self.balance * self.config.get('risk_management', {}).get('daily_target_pct', 30.0) / 100
                if self.daily_profit >= daily_target:
                    logger.info(f"OBJECTIF JOURNALIER ATTEINT! +${self.daily_profit:.2f}")
                    if self.config.get('risk_management', {}).get('stop_on_daily_target', True):
                        continue

                # Place un trade si signal fort
                if self.trading_enabled and best_signal and best_confidence >= min_confidence:
                    direction = 'call' if best_signal['signal'] == 'CALL' else 'put'
                    # Utilise le montant Martingale
                    amount = self.get_martingale_amount()

                    # Validate amount against account balance
                    current_balance = self.get_balance()
                    max_trade_pct = self.config.get('risk_management', {}).get('max_trade_pct', 10.0)
                    max_allowed = current_balance * max_trade_pct / 100
                    if amount > max_allowed:
                        logger.warning(
                            f"Montant {amount:.2f} depasse {max_trade_pct}% du solde "
                            f"({current_balance:.2f}). Limite a {max_allowed:.2f}"
                        )
                        amount = max_allowed
                    if amount < 1.0:
                        logger.warning(f"Montant trop faible ({amount:.2f}), trade ignore")
                    else:
                        expiration = self.config.get('trading', {}).get('default_expiration', 300)
                        self.place_trade(best_signal['asset'], direction, amount, expiration)

                # Verifie les trades en cours (thread-safe)
                with self._trades_lock:
                    trade_ids = list(self.active_trades.keys())
                for trade_id in trade_ids:
                    self.check_trade_result(trade_id)

                # Envoie au dashboard
                self.send_to_dashboard(self.get_state())

                # Reset error counter on success
                consecutive_errors = 0

                time.sleep(prediction_interval)

            except KeyboardInterrupt:
                logger.info("Arret demande...")
                break
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Erreur boucle principale ({consecutive_errors}): {e}")
                if consecutive_errors >= max_consecutive_errors:
                    logger.critical(
                        f"Trop d'erreurs consecutives ({consecutive_errors}), arret."
                    )
                    break
                backoff = min(5 * (2 ** min(consecutive_errors, 6)), max_reconnect_delay)
                time.sleep(backoff)

        self.disconnect()


# =============================================================================
# MAIN
# =============================================================================
def main():
    print("="*60)
    print("  ProTrendEA - IQ Option Binary Trading Bridge")
    print("="*60)

    bridge = IQOptionBridge()

    # Test de connexion
    if not bridge.connect():
        print("\nEchec de connexion a IQ Option!")
        print("Verifiez vos identifiants dans config/iqoption_config.yaml")
        return

    print(f"\nConnecte! Balance: ${bridge.balance:.2f}")
    print(f"Mode: {bridge.balance_type}")

    # Active le trading
    bridge.trading_enabled = True

    # Demarre la boucle
    bridge.run()


if __name__ == '__main__':
    main()
