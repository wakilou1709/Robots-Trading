"""
ProTrendEA - Collecteur de Donnees Crypto depuis Binance
Collecte les donnees historiques OHLCV pour l'entrainement des modeles ML
"""

import os
import sys
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from binance.client import Client
    from binance.exceptions import BinanceAPIException
except ImportError:
    print("Erreur: python-binance non installe. Installez avec: pip install python-binance")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Warning: python-dotenv non installe. Les variables d'environnement doivent etre definies manuellement.")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CryptoDataCollector:
    """
    Collecteur de donnees historiques depuis l'API Binance.
    Calcule les indicateurs techniques et prepare les donnees pour le ML.
    """

    # Mapping des intervalles Binance
    INTERVAL_MAPPING = {
        '1m': Client.KLINE_INTERVAL_1MINUTE,
        '5m': Client.KLINE_INTERVAL_5MINUTE,
        '15m': Client.KLINE_INTERVAL_15MINUTE,
        '30m': Client.KLINE_INTERVAL_30MINUTE,
        '1h': Client.KLINE_INTERVAL_1HOUR,
        '4h': Client.KLINE_INTERVAL_4HOUR,
        '1d': Client.KLINE_INTERVAL_1DAY,
        '1w': Client.KLINE_INTERVAL_1WEEK,
    }

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialise le collecteur avec la configuration.

        Args:
            config_path: Chemin vers le fichier de configuration YAML
        """
        self.config = self._load_config(config_path)
        self.client = self._init_client()

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Charge la configuration depuis le fichier YAML"""
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'config', 'binance_config.yaml'
            )

        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        # Configuration par defaut
        return {
            'api': {'testnet': True},
            'symbols': [
                {'symbol': 'BTCUSDT', 'name': 'Bitcoin'},
                {'symbol': 'ETHUSDT', 'name': 'Ethereum'},
                {'symbol': 'SOLUSDT', 'name': 'Solana'},
                {'symbol': 'XRPUSDT', 'name': 'XRP'},
            ],
            'data_collection': {
                'timeframes': [
                    {'interval': '15m', 'lookback_days': 90},
                    {'interval': '1h', 'lookback_days': 180},
                ],
                'output_directory': 'data/crypto'
            },
            'indicators': {
                'ema_fast_period': 8,
                'ema_medium_period': 21,
                'ema_slow_period': 50,
                'rsi_period': 14,
                'macd_fast': 12,
                'macd_slow': 26,
                'macd_signal': 9,
                'bb_period': 20,
                'bb_std': 2,
                'adx_period': 14,
                'atr_period': 14,
            }
        }

    def _init_client(self) -> Client:
        """Initialise le client Binance"""
        api_key = os.getenv('BINANCE_API_KEY', '')
        api_secret = os.getenv('BINANCE_API_SECRET', '')

        use_testnet = self.config.get('api', {}).get('testnet', True)

        if use_testnet:
            api_key = os.getenv('BINANCE_TESTNET_API_KEY', api_key)
            api_secret = os.getenv('BINANCE_TESTNET_API_SECRET', api_secret)
            # Pour les donnees historiques, on utilise quand meme l'API live
            # car le testnet n'a pas toutes les donnees historiques
            logger.info("Mode testnet active (mais utilisation API live pour donnees historiques)")

        # Client sans authentification pour les donnees publiques
        client = Client(api_key, api_secret)
        logger.info("Client Binance initialise")

        return client

    def fetch_historical_klines(self, symbol: str, interval: str,
                                 start_date: datetime,
                                 end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Recupere les donnees historiques OHLCV depuis Binance.

        Args:
            symbol: Symbole de la paire (ex: 'BTCUSDT')
            interval: Intervalle de temps ('15m', '1h', '4h', '1d')
            start_date: Date de debut
            end_date: Date de fin (defaut: maintenant)

        Returns:
            DataFrame avec les donnees OHLCV
        """
        if end_date is None:
            end_date = datetime.now()

        binance_interval = self.INTERVAL_MAPPING.get(interval, Client.KLINE_INTERVAL_15MINUTE)

        logger.info(f"Recuperation {symbol} {interval} du {start_date} au {end_date}")

        try:
            klines = self.client.get_historical_klines(
                symbol=symbol,
                interval=binance_interval,
                start_str=start_date.strftime('%d %b %Y'),
                end_str=end_date.strftime('%d %b %Y')
            )

            if not klines:
                logger.warning(f"Aucune donnee recue pour {symbol}")
                return pd.DataFrame()

            # Convertit en DataFrame
            df = pd.DataFrame(klines, columns=[
                'open_time', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])

            # Conversion des types
            df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
            df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')

            for col in ['open', 'high', 'low', 'close', 'volume', 'quote_volume']:
                df[col] = df[col].astype(float)

            df['trades'] = df['trades'].astype(int)

            # Garde seulement les colonnes utiles
            df = df[['open_time', 'open', 'high', 'low', 'close', 'volume', 'quote_volume', 'trades']]
            df.rename(columns={'open_time': 'timestamp'}, inplace=True)

            logger.info(f"Recupere {len(df)} bougies pour {symbol}")

            return df

        except BinanceAPIException as e:
            logger.error(f"Erreur API Binance: {e}")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Erreur recuperation donnees: {e}")
            return pd.DataFrame()

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcule tous les indicateurs techniques necessaires.

        Args:
            df: DataFrame avec OHLCV

        Returns:
            DataFrame avec indicateurs ajoutes
        """
        if df.empty:
            return df

        ind = self.config.get('indicators', {})
        df = df.copy()

        closes = df['close'].values
        highs = df['high'].values
        lows = df['low'].values

        # ========== EMAs ==========
        ema_fast_period = ind.get('ema_fast_period', 8)
        ema_medium_period = ind.get('ema_medium_period', 21)
        ema_slow_period = ind.get('ema_slow_period', 50)

        df['ema_fast'] = self._ema(closes, ema_fast_period)
        df['ema_medium'] = self._ema(closes, ema_medium_period)
        df['ema_slow'] = self._ema(closes, ema_slow_period)

        # EMAs precedentes (pour la slope)
        df['ema_fast_prev'] = df['ema_fast'].shift(1)
        df['ema_medium_prev'] = df['ema_medium'].shift(1)

        # ========== RSI ==========
        rsi_period = ind.get('rsi_period', 14)
        df['rsi_value'] = self._rsi(closes, rsi_period)
        df['rsi_prev'] = df['rsi_value'].shift(1)

        # ========== MACD ==========
        macd_fast = ind.get('macd_fast', 12)
        macd_slow = ind.get('macd_slow', 26)
        macd_signal = ind.get('macd_signal', 9)

        ema_fast_macd = self._ema(closes, macd_fast)
        ema_slow_macd = self._ema(closes, macd_slow)
        df['macd_main'] = ema_fast_macd - ema_slow_macd
        df['macd_signal'] = self._ema(df['macd_main'].values, macd_signal)
        df['macd_histogram'] = df['macd_main'] - df['macd_signal']
        df['macd_hist_prev'] = df['macd_histogram'].shift(1)

        # ========== Bollinger Bands ==========
        bb_period = ind.get('bb_period', 20)
        bb_std = ind.get('bb_std', 2)

        df['bb_middle'] = df['close'].rolling(window=bb_period).mean()
        rolling_std = df['close'].rolling(window=bb_period).std()
        df['bb_upper'] = df['bb_middle'] + (rolling_std * bb_std)
        df['bb_lower'] = df['bb_middle'] - (rolling_std * bb_std)

        # ========== ATR ==========
        atr_period = ind.get('atr_period', 14)
        df['atr_value'] = self._atr(highs, lows, closes, atr_period)

        # ========== ADX ==========
        adx_period = ind.get('adx_period', 14)
        df['adx_value'], df['adx_plus_di'], df['adx_minus_di'] = self._adx(
            highs, lows, closes, adx_period
        )

        # ========== Prix ==========
        df['price_close'] = df['close']
        df['price_high'] = df['high']
        df['price_low'] = df['low']
        df['price_open'] = df['open']

        # ========== Volume Features ==========
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']

        # ========== Supprime les NaN au debut ==========
        df = df.dropna()

        return df

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """Calcule EMA"""
        alpha = 2 / (period + 1)
        result = np.zeros_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result

    def _rsi(self, data: np.ndarray, period: int = 14) -> np.ndarray:
        """Calcule RSI"""
        deltas = np.diff(data)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.zeros(len(data))
        avg_loss = np.zeros(len(data))

        if len(gains) >= period:
            avg_gain[period] = np.mean(gains[:period])
            avg_loss[period] = np.mean(losses[:period])

            for i in range(period + 1, len(data)):
                avg_gain[i] = (avg_gain[i-1] * (period-1) + gains[i-1]) / period
                avg_loss[i] = (avg_loss[i-1] * (period-1) + losses[i-1]) / period

        rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _atr(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14) -> np.ndarray:
        """Calcule ATR"""
        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(np.abs(high[1:] - close[:-1]),
                                 np.abs(low[1:] - close[:-1])))
        tr = np.concatenate([[high[0] - low[0]], tr])
        return self._ema(tr, period)

    def _adx(self, high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14):
        """Calcule ADX, +DI, -DI"""
        plus_dm = np.maximum(high[1:] - high[:-1], 0)
        minus_dm = np.maximum(low[:-1] - low[1:], 0)

        plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0)
        minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0)

        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(np.abs(high[1:] - close[:-1]),
                                 np.abs(low[1:] - close[:-1])))

        plus_dm = np.concatenate([[0], plus_dm])
        minus_dm = np.concatenate([[0], minus_dm])
        tr = np.concatenate([[high[0] - low[0]], tr])

        atr = self._ema(tr, period)
        atr = np.where(atr != 0, atr, 1)

        plus_di = 100 * self._ema(plus_dm, period) / atr
        minus_di = 100 * self._ema(minus_dm, period) / atr

        dx_denom = plus_di + minus_di
        dx_denom = np.where(dx_denom != 0, dx_denom, 1)
        dx = 100 * np.abs(plus_di - minus_di) / dx_denom
        adx = self._ema(dx, period)

        return adx, plus_di, minus_di

    def collect_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        Collecte toutes les donnees configurees.

        Returns:
            Dictionnaire {symbol_interval: DataFrame}
        """
        symbols = self.config.get('symbols', [])
        timeframes = self.config.get('data_collection', {}).get('timeframes', [])

        all_data = {}

        for symbol_config in symbols:
            symbol = symbol_config['symbol']

            for tf_config in timeframes:
                interval = tf_config['interval']
                lookback_days = tf_config['lookback_days']

                start_date = datetime.now() - timedelta(days=lookback_days)

                logger.info(f"\n{'='*50}")
                logger.info(f"Collecte: {symbol} {interval} ({lookback_days} jours)")
                logger.info(f"{'='*50}")

                # Recupere les donnees
                df = self.fetch_historical_klines(symbol, interval, start_date)

                if df.empty:
                    logger.warning(f"Pas de donnees pour {symbol} {interval}")
                    continue

                # Calcule les indicateurs
                df = self.calculate_indicators(df)

                # Ajoute le symbole
                df['symbol'] = symbol

                key = f"{symbol}_{interval}"
                all_data[key] = df

                logger.info(f"Termine: {len(df)} lignes avec indicateurs")

                # Pause pour eviter rate limiting
                time.sleep(0.5)

        return all_data

    def save_data(self, data: Dict[str, pd.DataFrame], output_dir: Optional[str] = None):
        """
        Sauvegarde les donnees dans des fichiers CSV.

        Args:
            data: Dictionnaire {key: DataFrame}
            output_dir: Repertoire de sortie (optionnel)
        """
        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                self.config.get('data_collection', {}).get('output_directory', 'data/crypto')
            )

        os.makedirs(output_dir, exist_ok=True)

        for key, df in data.items():
            filename = f"{key}_data.csv"
            filepath = os.path.join(output_dir, filename)

            df.to_csv(filepath, index=False)
            logger.info(f"Sauvegarde: {filepath} ({len(df)} lignes)")

    def get_combined_training_data(self, interval: str = '15m') -> pd.DataFrame:
        """
        Combine les donnees de tous les symboles pour l'entrainement.

        Args:
            interval: Intervalle a utiliser

        Returns:
            DataFrame combine avec tous les symboles
        """
        symbols = self.config.get('symbols', [])
        timeframes = self.config.get('data_collection', {}).get('timeframes', [])

        # Trouve le lookback pour cet intervalle
        lookback_days = 90
        for tf in timeframes:
            if tf['interval'] == interval:
                lookback_days = tf['lookback_days']
                break

        all_dfs = []

        for symbol_config in symbols:
            symbol = symbol_config['symbol']
            start_date = datetime.now() - timedelta(days=lookback_days)

            df = self.fetch_historical_klines(symbol, interval, start_date)
            if not df.empty:
                df = self.calculate_indicators(df)
                df['symbol'] = symbol
                all_dfs.append(df)

            time.sleep(0.5)

        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            logger.info(f"Donnees combinees: {len(combined)} lignes pour {len(all_dfs)} symboles")
            return combined

        return pd.DataFrame()


def main():
    """Point d'entree principal"""
    print("""
    ============================================================
    |     ProTrendEA - Collecteur de Donnees Crypto            |
    |                                                          |
    |  Collecte les donnees historiques depuis Binance         |
    |  pour l'entrainement des modeles ML                      |
    ============================================================
    """)

    # Verifie les variables d'environnement
    api_key = os.getenv('BINANCE_API_KEY') or os.getenv('BINANCE_TESTNET_API_KEY')
    if not api_key:
        logger.warning("Aucune cle API Binance trouvee.")
        logger.warning("Les donnees publiques seront utilisees (limites)")

    # Initialise le collecteur
    collector = CryptoDataCollector()

    # Collecte toutes les donnees
    logger.info("Debut de la collecte des donnees...")
    data = collector.collect_all_data()

    if data:
        # Sauvegarde
        collector.save_data(data)
        logger.info(f"\nCollecte terminee! {len(data)} fichiers sauvegardes.")

        # Affiche un resume
        print("\nResume de la collecte:")
        print("-" * 50)
        for key, df in data.items():
            print(f"  {key}: {len(df)} lignes")
    else:
        logger.error("Aucune donnee collectee!")


if __name__ == '__main__':
    main()
