"""
ProTrendEA - Binance Bridge
Pont entre l'API Binance et le Dashboard pour le trading crypto
Lit les donnees de Binance et les envoie au dashboard en temps reel
"""

import os
import sys
import time
import json
import socket
import requests
import threading
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import numpy as np
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BinanceBridge:
    """
    Bridge entre l'API Binance et le dashboard ProTrendEA.
    Gere la connexion, recuperation de donnees et envoi au dashboard.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialise le bridge Binance.

        Args:
            config_path: Chemin vers la configuration YAML
        """
        self.config = self._load_config(config_path)
        self.client = None
        self.running = False

        # URLs
        self.dashboard_url = os.getenv('DASHBOARD_URL', 'http://localhost:5000')
        self.ml_server_host = os.getenv('ML_SERVER_HOST', '127.0.0.1')
        self.ml_server_port = int(os.getenv('ML_SERVER_PORT', '5555'))

        # Etat du trading crypto
        self.crypto_state = {
            'trading_enabled': False,
            'paper_trading': True,
            'balances': {},
            'prices': {},
            'open_orders': [],
            'predictions': [],
            'trade_history': [],
            'daily_profit_usdt': 0.0,
            'total_value_usdt': 0.0,
        }

        # Timing
        trading_config = self.config.get('trading', {})
        self.update_interval = trading_config.get('update_interval', 2)
        self.prediction_interval = trading_config.get('prediction_interval', 30)
        self.last_prediction_time = 0

        # Symboles a surveiller
        self.symbols = [s['symbol'] for s in self.config.get('symbols', [])]
        self.symbol_info = {s['symbol']: s for s in self.config.get('symbols', [])}

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Charge la configuration"""
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'config', 'binance_config.yaml'
            )

        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        # Config par defaut
        return {
            'api': {'testnet': True},
            'symbols': [
                {'symbol': 'BTCUSDT', 'name': 'Bitcoin', 'shortname': 'BTC'},
                {'symbol': 'ETHUSDT', 'name': 'Ethereum', 'shortname': 'ETH'},
                {'symbol': 'SOLUSDT', 'name': 'Solana', 'shortname': 'SOL'},
                {'symbol': 'XRPUSDT', 'name': 'XRP', 'shortname': 'XRP'},
            ],
            'trading': {
                'enabled': False,
                'paper_trading': True,
                'update_interval': 2,
                'prediction_interval': 30,
            }
        }

    def connect(self) -> bool:
        """
        Etablit la connexion a l'API Binance.

        Returns:
            True si connexion reussie
        """
        use_testnet = self.config.get('api', {}).get('testnet', True)

        if use_testnet:
            api_key = os.getenv('BINANCE_TESTNET_API_KEY', '')
            api_secret = os.getenv('BINANCE_TESTNET_API_SECRET', '')
            self.client = Client(api_key, api_secret, testnet=True)
            logger.info("Connexion au testnet Binance")
        else:
            api_key = os.getenv('BINANCE_API_KEY', '')
            api_secret = os.getenv('BINANCE_API_SECRET', '')
            self.client = Client(api_key, api_secret)
            logger.info("Connexion au live Binance")

        try:
            # Test connexion
            self.client.ping()
            server_time = self.client.get_server_time()
            logger.info(f"Connexion Binance etablie. Server time: {server_time}")
            return True
        except Exception as e:
            logger.error(f"Erreur connexion Binance: {e}")
            return False

    def get_account_balances(self) -> Dict[str, float]:
        """
        Recupere les balances du compte.

        Returns:
            Dictionnaire {asset: balance}
        """
        try:
            account = self.client.get_account()
            balances = {}

            for balance in account['balances']:
                asset = balance['asset']
                free = float(balance['free'])
                locked = float(balance['locked'])
                total = free + locked

                if total > 0 or asset in ['USDT', 'BTC', 'ETH', 'SOL', 'XRP']:
                    balances[asset] = {
                        'free': free,
                        'locked': locked,
                        'total': total
                    }

            self.crypto_state['balances'] = balances
            return balances

        except BinanceAPIException as e:
            logger.error(f"Erreur recuperation balances: {e}")
            return {}

    def get_prices(self) -> Dict[str, float]:
        """
        Recupere les prix actuels des symboles surveilles.

        Returns:
            Dictionnaire {symbol: price}
        """
        try:
            prices = {}

            for symbol in self.symbols:
                ticker = self.client.get_symbol_ticker(symbol=symbol)
                prices[symbol] = float(ticker['price'])

            self.crypto_state['prices'] = prices
            return prices

        except BinanceAPIException as e:
            logger.error(f"Erreur recuperation prix: {e}")
            return {}

    def get_open_orders(self) -> List[Dict]:
        """
        Recupere les ordres ouverts.

        Returns:
            Liste des ordres ouverts
        """
        try:
            all_orders = []

            for symbol in self.symbols:
                orders = self.client.get_open_orders(symbol=symbol)
                for order in orders:
                    all_orders.append({
                        'order_id': order['orderId'],
                        'symbol': order['symbol'],
                        'side': order['side'],
                        'type': order['type'],
                        'price': float(order['price']),
                        'quantity': float(order['origQty']),
                        'filled': float(order['executedQty']),
                        'status': order['status'],
                        'time': datetime.fromtimestamp(order['time'] / 1000).isoformat()
                    })

            self.crypto_state['open_orders'] = all_orders
            return all_orders

        except BinanceAPIException as e:
            logger.error(f"Erreur recuperation ordres: {e}")
            return []

    def calculate_portfolio_value(self) -> float:
        """
        Calcule la valeur totale du portefeuille en USDT.

        Returns:
            Valeur totale en USDT
        """
        total_usdt = 0.0

        balances = self.crypto_state.get('balances', {})
        prices = self.crypto_state.get('prices', {})

        # USDT direct
        if 'USDT' in balances:
            total_usdt += balances['USDT']['total']

        # Autres assets
        for asset, balance_info in balances.items():
            if asset == 'USDT':
                continue

            symbol = f"{asset}USDT"
            if symbol in prices:
                total_usdt += balance_info['total'] * prices[symbol]

        self.crypto_state['total_value_usdt'] = total_usdt
        return total_usdt

    def calculate_indicators(self, klines: List) -> Dict[str, float]:
        """
        Calcule les indicateurs techniques a partir des donnees OHLCV.

        Args:
            klines: Liste de klines Binance

        Returns:
            Dictionnaire d'indicateurs
        """
        if not klines or len(klines) < 60:
            return {}

        closes = np.array([float(k[4]) for k in klines])
        highs = np.array([float(k[2]) for k in klines])
        lows = np.array([float(k[3]) for k in klines])

        def ema(data, period):
            alpha = 2 / (period + 1)
            result = np.zeros_like(data)
            result[0] = data[0]
            for i in range(1, len(data)):
                result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
            return result

        # EMAs
        ema_fast = ema(closes, 8)
        ema_medium = ema(closes, 21)
        ema_slow = ema(closes, 50)

        # RSI
        deltas = np.diff(closes)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.zeros(len(closes))
        avg_loss = np.zeros(len(closes))
        period = 14

        if len(gains) >= period:
            avg_gain[period] = np.mean(gains[:period])
            avg_loss[period] = np.mean(losses[:period])

            for i in range(period + 1, len(closes)):
                avg_gain[i] = (avg_gain[i-1] * (period-1) + gains[i-1]) / period
                avg_loss[i] = (avg_loss[i-1] * (period-1) + losses[i-1]) / period

        rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
        rsi_values = 100 - (100 / (1 + rs))

        # ATR
        tr = np.maximum(highs[1:] - lows[1:],
                       np.maximum(np.abs(highs[1:] - closes[:-1]),
                                 np.abs(lows[1:] - closes[:-1])))
        tr = np.concatenate([[highs[0] - lows[0]], tr])
        atr_values = ema(tr, 14)

        # MACD
        macd_line = ema(closes, 12) - ema(closes, 26)
        macd_signal = ema(macd_line, 9)
        macd_hist = macd_line - macd_signal

        # Bollinger Bands
        bb_period = 20
        bb_middle = np.convolve(closes, np.ones(bb_period)/bb_period, mode='same')
        bb_std = np.array([np.std(closes[max(0,i-bb_period):i+1]) for i in range(len(closes))])
        bb_upper = bb_middle + 2 * bb_std
        bb_lower = bb_middle - 2 * bb_std

        # ADX
        plus_dm = np.maximum(highs[1:] - highs[:-1], 0)
        minus_dm = np.maximum(lows[:-1] - lows[1:], 0)
        plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0)
        minus_dm = np.where(minus_dm > plus_dm, minus_dm, 0)

        plus_dm = np.concatenate([[0], plus_dm])
        minus_dm = np.concatenate([[0], minus_dm])

        atr_adx = ema(tr, 14)
        atr_adx = np.where(atr_adx != 0, atr_adx, 1)
        plus_di = 100 * ema(plus_dm, 14) / atr_adx
        minus_di = 100 * ema(minus_dm, 14) / atr_adx

        dx_denom = plus_di + minus_di
        dx_denom = np.where(dx_denom != 0, dx_denom, 1)
        dx = 100 * np.abs(plus_di - minus_di) / dx_denom
        adx_val = ema(dx, 14)

        return {
            'ema_fast': float(ema_fast[-1]),
            'ema_medium': float(ema_medium[-1]),
            'ema_slow': float(ema_slow[-1]),
            'ema_fast_prev': float(ema_fast[-2]),
            'ema_medium_prev': float(ema_medium[-2]),
            'adx_value': float(adx_val[-1]),
            'adx_plus_di': float(plus_di[-1]),
            'adx_minus_di': float(minus_di[-1]),
            'rsi_value': float(rsi_values[-1]),
            'rsi_prev': float(rsi_values[-2]),
            'macd_main': float(macd_line[-1]),
            'macd_signal': float(macd_signal[-1]),
            'macd_histogram': float(macd_hist[-1]),
            'macd_hist_prev': float(macd_hist[-2]),
            'bb_upper': float(bb_upper[-1]),
            'bb_middle': float(bb_middle[-1]),
            'bb_lower': float(bb_lower[-1]),
            'atr_value': float(atr_values[-1]),
            'price_close': float(closes[-1]),
            'price_high': float(highs[-1]),
            'price_low': float(lows[-1])
        }

    def get_ml_prediction(self, symbol: str) -> Optional[Dict]:
        """
        Obtient une prediction du serveur ML pour un symbole crypto.

        Args:
            symbol: Symbole de la paire (ex: 'BTCUSDT')

        Returns:
            Dictionnaire de prediction ou None
        """
        try:
            # Recupere les klines recentes
            klines = self.client.get_klines(
                symbol=symbol,
                interval=Client.KLINE_INTERVAL_15MINUTE,
                limit=100
            )

            if not klines or len(klines) < 60:
                return None

            # Calcule les indicateurs
            indicators = self.calculate_indicators(klines)
            if not indicators:
                return None

            # Prepare la requete pour le serveur ML
            features_list = [
                indicators['ema_fast'], indicators['ema_medium'], indicators['ema_slow'],
                indicators['ema_fast_prev'], indicators['ema_medium_prev'],
                indicators['adx_value'], indicators['adx_plus_di'], indicators['adx_minus_di'],
                indicators['rsi_value'], indicators['rsi_prev'],
                indicators['macd_main'], indicators['macd_signal'], indicators['macd_histogram'],
                indicators['macd_hist_prev'],
                indicators['bb_upper'], indicators['bb_middle'], indicators['bb_lower'],
                indicators['atr_value'],
                indicators['price_close'], indicators['price_high'], indicators['price_low']
            ]

            request_data = {
                'type': 'CRYPTO_PREDICT',
                'symbol': symbol,
                'features': features_list
            }

            # Envoie au serveur ML
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5)
            sock.connect((self.ml_server_host, self.ml_server_port))

            sock.sendall(json.dumps(request_data).encode('utf-8'))

            response_data = b''
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response_data += chunk
                if b'}' in chunk:
                    break

            sock.close()

            if response_data:
                result = json.loads(response_data.decode('utf-8'))
                if result.get('status') == 'OK':
                    confidence = result.get('confidence', 0)
                    if confidence != confidence:  # NaN check
                        confidence = 0.5

                    symbol_info = self.symbol_info.get(symbol, {})

                    return {
                        'symbol': symbol,
                        'shortname': symbol_info.get('shortname', symbol[:3]),
                        'prediction': result.get('prediction', 'HOLD'),
                        'confidence': confidence,
                        'price': self.crypto_state['prices'].get(symbol, 0),
                        'timestamp': datetime.now().isoformat()
                    }

        except Exception as e:
            logger.debug(f"ML prediction error for {symbol}: {e}")

        return None

    def check_ml_server(self) -> bool:
        """Verifie si le serveur ML est en ligne"""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex((self.ml_server_host, self.ml_server_port))
            sock.close()
            return result == 0
        except:
            return False

    def send_to_dashboard(self, data: Dict) -> bool:
        """
        Envoie les donnees au dashboard.

        Args:
            data: Donnees a envoyer

        Returns:
            True si succes
        """
        try:
            response = requests.post(
                f"{self.dashboard_url}/api/binance/update",
                json=data,
                timeout=5
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Erreur envoi dashboard: {e}")
            return False

    def get_dashboard_state(self) -> Dict:
        """
        Prepare l'etat complet pour le dashboard.

        Returns:
            Dictionnaire d'etat
        """
        # Formate les balances pour l'affichage
        formatted_balances = {}
        for asset, balance in self.crypto_state.get('balances', {}).items():
            if asset in ['USDT', 'BTC', 'ETH', 'SOL', 'XRP']:
                formatted_balances[asset] = {
                    'total': balance['total'],
                    'free': balance['free'],
                    'value_usdt': balance['total'] * self.crypto_state['prices'].get(f"{asset}USDT", 1.0) if asset != 'USDT' else balance['total']
                }

        # Formate les prix
        formatted_prices = {}
        for symbol, price in self.crypto_state.get('prices', {}).items():
            symbol_info = self.symbol_info.get(symbol, {})
            formatted_prices[symbol] = {
                'price': price,
                'name': symbol_info.get('name', symbol),
                'shortname': symbol_info.get('shortname', symbol[:3])
            }

        return {
            'crypto_enabled': self.crypto_state['trading_enabled'],
            'paper_trading': self.crypto_state['paper_trading'],
            'balances': formatted_balances,
            'prices': formatted_prices,
            'total_value_usdt': self.crypto_state['total_value_usdt'],
            'predictions': self.crypto_state['predictions'],
            'open_orders': self.crypto_state['open_orders'],
            'ml_server_status': 'Connecte' if self.check_ml_server() else 'Deconnecte',
            'timestamp': datetime.now().isoformat()
        }

    def run(self):
        """Boucle principale du bridge"""
        self.running = True

        logger.info("Demarrage de la boucle principale...")

        try:
            while self.running:
                # Recupere les donnees
                self.get_account_balances()
                self.get_prices()
                self.get_open_orders()
                self.calculate_portfolio_value()

                # Predictions ML periodiques
                current_time = time.time()
                if current_time - self.last_prediction_time >= self.prediction_interval:
                    if self.check_ml_server():
                        predictions = []
                        for symbol in self.symbols:
                            pred = self.get_ml_prediction(symbol)
                            if pred:
                                predictions.append(pred)

                        if predictions:
                            self.crypto_state['predictions'] = predictions
                            self.last_prediction_time = current_time
                            logger.info(f"Predictions ML mises a jour pour {len(predictions)} cryptos")

                # Envoie au dashboard
                state = self.get_dashboard_state()
                if self.send_to_dashboard(state):
                    prices_str = ', '.join([f"{s[:3]}=${p:.2f}" for s, p in list(self.crypto_state['prices'].items())[:4]])
                    logger.info(
                        f"Crypto - Total=${self.crypto_state['total_value_usdt']:.2f} USDT | {prices_str}"
                    )

                time.sleep(self.update_interval)

        except KeyboardInterrupt:
            logger.info("Arret demande...")
        finally:
            self.running = False

    def stop(self):
        """Arrete le bridge"""
        self.running = False


def main():
    """Point d'entree principal"""
    print("""
    ============================================================
    |          ProTrendEA - Binance Bridge                     |
    |                                                          |
    |  Ce script connecte Binance au Dashboard                 |
    |  Les donnees crypto sont mises a jour en temps reel      |
    ============================================================
    """)

    # Verifie les variables d'environnement
    testnet_key = os.getenv('BINANCE_TESTNET_API_KEY')
    live_key = os.getenv('BINANCE_API_KEY')

    if not testnet_key and not live_key:
        logger.warning("Aucune cle API Binance configuree!")
        logger.warning("Creez un fichier .env avec vos cles API")
        logger.warning("Voir .env.example pour le format")
        return

    # Initialise le bridge
    bridge = BinanceBridge()

    # Connexion
    if not bridge.connect():
        logger.error("Impossible de se connecter a Binance!")
        return

    # Affiche les infos
    print(f"\nSymboles surveilles: {', '.join(bridge.symbols)}")
    print(f"Dashboard URL: {bridge.dashboard_url}")
    print(f"Update interval: {bridge.update_interval}s")
    print(f"Prediction interval: {bridge.prediction_interval}s")
    print("\nAppuyez sur Ctrl+C pour arreter.\n")

    # Lance la boucle
    try:
        bridge.run()
    except KeyboardInterrupt:
        print("\n\nArret du bridge...")
        bridge.stop()
        print("Bridge arrete.")


if __name__ == '__main__':
    main()
