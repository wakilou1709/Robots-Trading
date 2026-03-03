"""
ProTrendEA - MT5 Bridge
Pont entre MetaTrader 5 et le Dashboard
Lit les donnees de MT5 et les envoie au dashboard en temps reel
"""

import time
import requests
import json
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
DASHBOARD_URL = "http://localhost:5000"
UPDATE_INTERVAL = 2  # secondes

def check_mt5():
    """Verifie si MetaTrader5 est disponible"""
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            logger.error("Impossible d'initialiser MT5")
            return False
        return True
    except ImportError:
        logger.error("MetaTrader5 non installe. Installez avec: pip install MetaTrader5")
        return False

def get_today_stats(mt5):
    """Calcule les statistiques du jour"""
    now = datetime.now()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    # Ajoute 1 jour pour eviter les problemes de timezone
    end = now + timedelta(days=1)

    # Recupere tous les deals d'aujourd'hui
    deals = mt5.history_deals_get(today_start, end)

    trades_today = 0
    wins_today = 0
    losses_today = 0
    daily_profit = 0.0

    if deals:
        for deal in deals:
            # DEAL_ENTRY_OUT = 1 (fermeture de position)
            if deal.entry == 1 and deal.profit != 0:
                trades_today += 1
                daily_profit += deal.profit

                if deal.profit > 0:
                    wins_today += 1
                else:
                    losses_today += 1

    return {
        'trades_today': trades_today,
        'wins_today': wins_today,
        'losses_today': losses_today,
        'daily_profit': daily_profit
    }

def get_mt5_data():
    """Recupere les donnees de MT5"""
    import MetaTrader5 as mt5

    # Info compte
    account_info = mt5.account_info()
    if account_info is None:
        return None

    # Stats du jour
    today_stats = get_today_stats(mt5)

    # Positions ouvertes
    positions = mt5.positions_get()
    positions_list = []
    floating_profit = 0.0

    if positions:
        for pos in positions:
            floating_profit += pos.profit
            positions_list.append({
                'ticket': pos.ticket,
                'symbol': pos.symbol,
                'type': 'BUY' if pos.type == 0 else 'SELL',
                'volume': pos.volume,
                'open_price': pos.price_open,
                'current_price': pos.price_current,
                'sl': pos.sl,
                'tp': pos.tp,
                'profit': pos.profit,
                'open_time': datetime.fromtimestamp(pos.time).isoformat(),
                'magic': pos.magic,
                'comment': pos.comment
            })

    # Historique des trades (depuis le debut du mois + futur pour eviter problemes de timezone)
    now = datetime.now()
    start_of_month = datetime(now.year, now.month, 1)
    end = now + timedelta(days=1)  # Inclure les trades recents

    deals = mt5.history_deals_get(start_of_month, end)
    trade_history = []
    if deals:
        for deal in deals:
            if deal.entry == 1 and deal.profit != 0:  # Fermetures seulement
                trade_history.append({
                    'ticket': deal.ticket,
                    'symbol': deal.symbol,
                    'type': 'BUY' if deal.type == 0 else 'SELL',
                    'volume': deal.volume,
                    'price': deal.price,
                    'profit': deal.profit,
                    'time': datetime.fromtimestamp(deal.time).isoformat(),
                    'magic': deal.magic,
                    'comment': deal.comment
                })
        trade_history = trade_history[-20:]  # Garder les 20 derniers

    return {
        'balance': account_info.balance,
        'equity': account_info.equity,
        'profit': account_info.profit,
        'margin': account_info.margin,
        'margin_free': account_info.margin_free,
        'floating_profit': floating_profit,
        'positions': positions_list,
        'trade_history': trade_history,
        **today_stats  # trades_today, wins_today, losses_today, daily_profit
    }

def check_ml_server():
    """Verifie si un serveur ML est en ligne (5555=Forex, 5557=Gold, 5559=Indices)"""
    import socket
    for port in [5557, 5555, 5559]:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('127.0.0.1', port))
            sock.close()
            if result == 0:
                return True
        except Exception:
            continue
    return False

def calculate_indicators(rates):
    """Calcule les indicateurs techniques a partir des donnees OHLCV"""
    import numpy as np

    closes = np.array([r['close'] for r in rates])
    highs = np.array([r['high'] for r in rates])
    lows = np.array([r['low'] for r in rates])

    # EMAs
    def ema(data, period):
        alpha = 2 / (period + 1)
        result = np.zeros_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i-1]
        return result

    ema_fast = ema(closes, 8)
    ema_medium = ema(closes, 21)
    ema_slow = ema(closes, 50)

    # RSI
    def rsi(data, period=14):
        deltas = np.diff(data)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)

        avg_gain = np.zeros(len(data))
        avg_loss = np.zeros(len(data))

        avg_gain[period] = np.mean(gains[:period])
        avg_loss[period] = np.mean(losses[:period])

        for i in range(period + 1, len(data)):
            avg_gain[i] = (avg_gain[i-1] * (period-1) + gains[i-1]) / period
            avg_loss[i] = (avg_loss[i-1] * (period-1) + losses[i-1]) / period

        rs = np.where(avg_loss != 0, avg_gain / avg_loss, 100)
        return 100 - (100 / (1 + rs))

    rsi_values = rsi(closes)

    # ATR
    def atr(high, low, close, period=14):
        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(np.abs(high[1:] - close[:-1]),
                                 np.abs(low[1:] - close[:-1])))
        tr = np.concatenate([[high[0] - low[0]], tr])
        return ema(tr, period)

    atr_values = atr(highs, lows, closes)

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

    # ADX (simplifie)
    def adx(high, low, close, period=14):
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

        atr_val = ema(tr, period)
        plus_di = 100 * ema(plus_dm, period) / np.where(atr_val != 0, atr_val, 1)
        minus_di = 100 * ema(minus_dm, period) / np.where(atr_val != 0, atr_val, 1)

        dx = 100 * np.abs(plus_di - minus_di) / np.where(plus_di + minus_di != 0, plus_di + minus_di, 1)
        adx_val = ema(dx, period)

        return adx_val, plus_di, minus_di

    adx_val, plus_di, minus_di = adx(highs, lows, closes)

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

def get_symbol_port(symbol):
    """Retourne le port ML et le format de requete selon le symbole"""
    symbol_upper = symbol.upper().replace('.r', '').replace('.a', '').replace('.b', '')
    if symbol_upper in ('XAUUSD', 'GOLD'):
        return 5557, 'gold'    # Gold ML server - format 'data' key
    elif symbol_upper in ('US500', 'US100', 'US30', 'DE40', 'UK100',
                          'SP500', 'NAS100', 'DJ30', 'DAX40', 'FTSE100'):
        return 5559, 'indices' # Indices ML server - format 'ohlcv' key
    else:
        return 5555, 'forex'   # Forex ML server - format 'data' key (OHLCV)


def get_ml_prediction(symbol, mt5):
    """Obtient une prediction du serveur ML (route vers le bon port/format)"""
    import socket

    port, request_format = get_symbol_port(symbol)

    try:
        # Tous les serveurs (Gold, Indices, Forex) utilisent le meme format OHLCV
        timeframe = mt5.TIMEFRAME_H1
        n_bars = 300
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_bars)
        if rates is None or len(rates) < 100:
            return None

        bars = {
            'open': [float(r[1]) for r in rates],
            'high': [float(r[2]) for r in rates],
            'low': [float(r[3]) for r in rates],
            'close': [float(r[4]) for r in rates],
            'volume': [float(r[5]) for r in rates]
        }

        # Nettoyer le nom du symbole (enlever suffixes broker)
        clean_symbol = symbol.upper()
        for suffix in ['.r', '.a', '.b', '.i', '.e', '.pro', '.raw']:
            clean_symbol = clean_symbol.replace(suffix.upper(), '').replace(suffix, '')

        if request_format == 'indices':
            # Indices server attend la cle 'ohlcv'
            request_data = {
                'action': 'predict',
                'symbol': clean_symbol,
                'ohlcv': bars
            }
        else:
            # Gold et Forex servers attendent la cle 'data'
            request_data = {
                'action': 'predict',
                'symbol': clean_symbol,
                'data': bars
            }

        # Envoyer au serveur ML (gold needs longer timeout due to 12 expert modules)
        timeout = 60 if request_format == 'gold' else 15
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(('127.0.0.1', port))

        request = json.dumps(request_data).encode('utf-8') + b'\n'
        sock.sendall(request)

        # Recevoir la reponse
        response_data = b''
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            response_data += chunk
            if b'\n' in chunk or b'}' in chunk:
                break

        sock.close()

        if response_data:
            result = json.loads(response_data.decode('utf-8').strip())
            if result.get('status') == 'OK':
                # Normaliser la reponse (formats differents selon serveur)
                confidence = result.get('direction_confidence',
                             result.get('confidence', 0))
                if confidence != confidence:  # NaN check
                    confidence = 0.5
                direction = result.get('direction',
                            result.get('prediction', 'HOLD'))
                return {
                    'symbol': symbol,
                    'prediction': direction,
                    'confidence': confidence,
                    'quality': result.get('trade_quality',
                               result.get('quality_score', 0)),
                    'no_trade': result.get('no_trade', False),
                    'regime': result.get('regime',
                              result.get('vix_regime', '')),
                    'timestamp': datetime.now().isoformat()
                }
    except Exception as e:
        logger.warning(f"ML prediction error for {symbol} (port {port}): {e}")

    return None

def send_to_dashboard(data):
    """Envoie les donnees au dashboard"""
    try:
        # Verifie le statut du serveur ML
        ml_online = check_ml_server()
        data['ml_server_status'] = 'Connecte' if ml_online else 'Deconnecte'

        response = requests.post(
            f"{DASHBOARD_URL}/api/mt5/update",
            json=data,
            timeout=5
        )
        return response.status_code == 200
    except Exception as e:
        logger.error(f"Erreur envoi dashboard: {e}")
        return False

def main():
    print("""
    ============================================================
    |          ProTrendEA - MT5 Bridge                         |
    |                                                          |
    |  Ce script connecte MetaTrader 5 au Dashboard            |
    |  Les donnees sont mises a jour en temps reel             |
    ============================================================
    """)

    # Verifie MT5
    if not check_mt5():
        print("\n[ERREUR] MetaTrader5 doit etre ouvert et connecte!")
        return

    import MetaTrader5 as mt5
    account = mt5.account_info()
    print(f"\n[OK] Connecte au compte: {account.login}")
    print(f"    Serveur: {account.server}")
    print(f"    Balance: ${account.balance:.2f}")
    print(f"\nEnvoi des donnees au dashboard: {DASHBOARD_URL}")
    print("Appuyez sur Ctrl+C pour arreter.\n")

    # Symboles a surveiller pour les predictions
    symbols_to_watch = [
        # Forex (port 5555)
        'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD',
        # Gold (port 5557)
        'XAUUSD',
        # Indices (port 5559)
        'US500', 'US30', 'DE40', 'UK100'
    ]
    last_prediction_time = 0
    prediction_interval = 30  # Predictions toutes les 30 secondes

    try:
        while True:
            data = get_mt5_data()

            if data:
                # Ajoute les predictions ML periodiquement
                current_time = time.time()
                if current_time - last_prediction_time >= prediction_interval:
                    if check_ml_server():
                        predictions = []
                        for symbol in symbols_to_watch:
                            pred = get_ml_prediction(symbol, mt5)
                            if pred:
                                predictions.append(pred)
                        if predictions:
                            data['ml_predictions'] = predictions
                            last_prediction_time = current_time
                            logger.info(f"Predictions ML mises a jour pour {len(predictions)} symboles")
                            logger.info(f"Predictions: {predictions}")

                if send_to_dashboard(data):
                    pos_count = len(data['positions'])
                    logger.info(
                        f"Balance=${data['balance']:.2f}, "
                        f"Positions={pos_count}, "
                        f"Trades aujourd'hui={data['trades_today']}, "
                        f"Profit jour=${data['daily_profit']:.2f}"
                    )

            time.sleep(UPDATE_INTERVAL)

    except KeyboardInterrupt:
        print("\n\nArret du bridge...")
        mt5.shutdown()
        print("Bridge arrete.")

if __name__ == '__main__':
    main()
