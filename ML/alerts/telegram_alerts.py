"""
ProTrendEA - Systeme d'Alertes Telegram
Envoie des notifications en temps reel pour les signaux de trading
"""

import os
import sys
import logging
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum
import threading
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AlertType(Enum):
    """Types d'alertes disponibles"""
    SIGNAL_BUY = "signal_buy"
    SIGNAL_SELL = "signal_sell"
    TRADE_OPENED = "trade_opened"
    TRADE_CLOSED = "trade_closed"
    STOP_LOSS_HIT = "stop_loss_hit"
    TAKE_PROFIT_HIT = "take_profit_hit"
    RISK_WARNING = "risk_warning"
    DAILY_SUMMARY = "daily_summary"
    SYSTEM_STATUS = "system_status"
    ERROR = "error"


@dataclass
class TradingSignal:
    """Structure pour un signal de trading"""
    symbol: str
    direction: str  # "BUY" or "SELL"
    confidence: float
    price: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    indicators: Optional[Dict[str, Any]] = None
    timestamp: Optional[datetime] = None


class TelegramAlerter:
    """
    Gestionnaire d'alertes Telegram pour ProTrendEA.
    Envoie des notifications formatees pour les signaux de trading.
    """

    TELEGRAM_API_URL = "https://api.telegram.org/bot{token}/{method}"

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        """
        Initialise le systeme d'alertes Telegram.

        Args:
            bot_token: Token du bot Telegram (ou via env TELEGRAM_BOT_TOKEN)
            chat_id: ID du chat/groupe (ou via env TELEGRAM_CHAT_ID)
        """
        self.bot_token = bot_token or os.getenv('TELEGRAM_BOT_TOKEN')
        self.chat_id = chat_id or os.getenv('TELEGRAM_CHAT_ID')

        # Configuration des alertes
        self.config = {
            'min_confidence': 65,  # Confiance min pour envoyer une alerte signal
            'high_confidence': 80,  # Seuil haute confiance
            'alert_cooldown': 300,  # Secondes entre alertes du meme symbole
            'daily_summary_hour': 20,  # Heure du resume quotidien (20h)
            'enable_signals': True,
            'enable_trades': True,
            'enable_risk_alerts': True,
            'enable_daily_summary': True,
        }

        # Tracking pour eviter le spam
        self.last_alerts: Dict[str, datetime] = {}
        self.daily_stats = {
            'signals_sent': 0,
            'trades_opened': 0,
            'trades_closed': 0,
            'total_pnl': 0.0,
            'winning_trades': 0,
            'losing_trades': 0,
        }

        # Thread pour le resume quotidien
        self._summary_thread = None
        self._running = False

        if self.bot_token:
            logger.info("TelegramAlerter initialise")
        else:
            logger.warning("Token Telegram non configure - alertes desactivees")

    def is_configured(self) -> bool:
        """Verifie si le bot est configure"""
        return bool(self.bot_token and self.chat_id)

    def _make_request(self, method: str, data: Dict) -> Optional[Dict]:
        """Envoie une requete a l'API Telegram"""
        if not self.bot_token:
            return None

        url = self.TELEGRAM_API_URL.format(token=self.bot_token, method=method)

        try:
            response = requests.post(url, json=data, timeout=10)
            result = response.json()

            if not result.get('ok'):
                logger.error(f"Erreur Telegram: {result.get('description')}")
                return None

            return result
        except Exception as e:
            logger.error(f"Erreur envoi Telegram: {e}")
            return None

    def send_message(self, text: str, parse_mode: str = "HTML",
                     disable_notification: bool = False) -> bool:
        """
        Envoie un message Telegram.

        Args:
            text: Texte du message (supporte HTML)
            parse_mode: "HTML" ou "Markdown"
            disable_notification: True pour envoyer silencieusement

        Returns:
            True si envoye avec succes
        """
        if not self.chat_id:
            logger.warning("Chat ID non configure")
            return False

        data = {
            'chat_id': self.chat_id,
            'text': text,
            'parse_mode': parse_mode,
            'disable_notification': disable_notification,
        }

        result = self._make_request('sendMessage', data)
        return result is not None

    def _can_send_alert(self, symbol: str, alert_type: AlertType) -> bool:
        """Verifie si on peut envoyer une alerte (cooldown)"""
        key = f"{symbol}_{alert_type.value}"

        if key in self.last_alerts:
            elapsed = (datetime.now() - self.last_alerts[key]).total_seconds()
            if elapsed < self.config['alert_cooldown']:
                return False

        self.last_alerts[key] = datetime.now()
        return True

    # =========================================================================
    # ALERTES DE SIGNAUX
    # =========================================================================

    def send_signal_alert(self, signal: TradingSignal) -> bool:
        """
        Envoie une alerte pour un signal de trading.

        Args:
            signal: Signal de trading detecte

        Returns:
            True si envoye
        """
        if not self.config['enable_signals']:
            return False

        if signal.confidence < self.config['min_confidence']:
            return False

        alert_type = AlertType.SIGNAL_BUY if signal.direction == "BUY" else AlertType.SIGNAL_SELL

        if not self._can_send_alert(signal.symbol, alert_type):
            return False

        # Emoji selon direction et confiance
        if signal.direction == "BUY":
            emoji = "🟢" if signal.confidence >= self.config['high_confidence'] else "🔵"
            direction_text = "ACHAT"
        else:
            emoji = "🔴" if signal.confidence >= self.config['high_confidence'] else "🟠"
            direction_text = "VENTE"

        # Calcul des pourcentages SL/TP
        sl_pct = ""
        tp_pct = ""
        if signal.stop_loss and signal.price:
            sl_diff = ((signal.stop_loss - signal.price) / signal.price) * 100
            sl_pct = f" ({sl_diff:+.2f}%)"
        if signal.take_profit and signal.price:
            tp_diff = ((signal.take_profit - signal.price) / signal.price) * 100
            tp_pct = f" ({tp_diff:+.2f}%)"

        # Indicateurs
        indicators_text = ""
        if signal.indicators:
            ind_lines = []
            if 'rsi' in signal.indicators:
                rsi = signal.indicators['rsi']
                rsi_status = "survente" if rsi < 30 else "surachat" if rsi > 70 else "neutre"
                ind_lines.append(f"  - RSI: {rsi:.1f} ({rsi_status})")
            if 'macd' in signal.indicators:
                ind_lines.append(f"  - MACD: {signal.indicators['macd']}")
            if 'trend' in signal.indicators:
                ind_lines.append(f"  - Tendance: {signal.indicators['trend']}")
            if 'pattern' in signal.indicators:
                ind_lines.append(f"  - Pattern: {signal.indicators['pattern']}")

            if ind_lines:
                indicators_text = "\n<b>Indicateurs:</b>\n" + "\n".join(ind_lines)

        # Construction du message
        confidence_bar = "█" * int(signal.confidence / 10) + "░" * (10 - int(signal.confidence / 10))

        message = f"""
{emoji} <b>SIGNAL {direction_text} - {signal.symbol}</b>
{'━' * 28}

<b>Prix:</b> ${signal.price:,.2f}
<b>Confiance IA:</b> {signal.confidence:.1f}% [{confidence_bar}]
"""

        if signal.stop_loss:
            message += f"<b>Stop Loss:</b> ${signal.stop_loss:,.2f}{sl_pct}\n"
        if signal.take_profit:
            message += f"<b>Take Profit:</b> ${signal.take_profit:,.2f}{tp_pct}\n"

        message += indicators_text

        if signal.confidence >= self.config['high_confidence']:
            message += f"\n\n⚡ <i>Signal haute confiance!</i>"

        message += f"\n\n<code>{datetime.now().strftime('%H:%M:%S')}</code>"

        success = self.send_message(message)

        if success:
            self.daily_stats['signals_sent'] += 1

        return success

    # =========================================================================
    # ALERTES DE TRADES
    # =========================================================================

    def send_trade_opened_alert(self, symbol: str, direction: str, price: float,
                                quantity: float, stop_loss: float = None,
                                take_profit: float = None) -> bool:
        """Alerte quand un trade est ouvert"""
        if not self.config['enable_trades']:
            return False

        emoji = "📈" if direction == "BUY" else "📉"
        direction_text = "ACHAT" if direction == "BUY" else "VENTE"

        value = price * quantity

        message = f"""
{emoji} <b>TRADE OUVERT - {symbol}</b>
{'━' * 28}

<b>Direction:</b> {direction_text}
<b>Prix:</b> ${price:,.2f}
<b>Quantite:</b> {quantity}
<b>Valeur:</b> ${value:,.2f}
"""

        if stop_loss:
            sl_pct = ((stop_loss - price) / price) * 100
            message += f"<b>Stop Loss:</b> ${stop_loss:,.2f} ({sl_pct:+.2f}%)\n"
        if take_profit:
            tp_pct = ((take_profit - price) / price) * 100
            message += f"<b>Take Profit:</b> ${take_profit:,.2f} ({tp_pct:+.2f}%)\n"

        message += f"\n<code>{datetime.now().strftime('%H:%M:%S')}</code>"

        success = self.send_message(message)

        if success:
            self.daily_stats['trades_opened'] += 1

        return success

    def send_trade_closed_alert(self, symbol: str, direction: str,
                                entry_price: float, exit_price: float,
                                quantity: float, pnl: float,
                                reason: str = "Manuel") -> bool:
        """Alerte quand un trade est ferme"""
        if not self.config['enable_trades']:
            return False

        pnl_pct = ((exit_price - entry_price) / entry_price) * 100
        if direction == "SELL":
            pnl_pct = -pnl_pct

        if pnl >= 0:
            emoji = "✅"
            result = "GAGNANT"
        else:
            emoji = "❌"
            result = "PERDANT"

        message = f"""
{emoji} <b>TRADE FERME - {symbol}</b>
{'━' * 28}

<b>Resultat:</b> {result}
<b>P&L:</b> ${pnl:+,.2f} ({pnl_pct:+.2f}%)
<b>Entree:</b> ${entry_price:,.2f}
<b>Sortie:</b> ${exit_price:,.2f}
<b>Raison:</b> {reason}

<code>{datetime.now().strftime('%H:%M:%S')}</code>
"""

        success = self.send_message(message)

        if success:
            self.daily_stats['trades_closed'] += 1
            self.daily_stats['total_pnl'] += pnl
            if pnl >= 0:
                self.daily_stats['winning_trades'] += 1
            else:
                self.daily_stats['losing_trades'] += 1

        return success

    # =========================================================================
    # ALERTES DE RISQUE
    # =========================================================================

    def send_risk_alert(self, alert_type: str, message_text: str,
                        current_value: float = None, threshold: float = None) -> bool:
        """Envoie une alerte de risque"""
        if not self.config['enable_risk_alerts']:
            return False

        message = f"""
⚠️ <b>ALERTE RISQUE</b>
{'━' * 28}

<b>Type:</b> {alert_type}
{message_text}
"""

        if current_value is not None and threshold is not None:
            message += f"\n<b>Valeur actuelle:</b> {current_value:.2f}"
            message += f"\n<b>Seuil:</b> {threshold:.2f}"

        message += f"\n\n<code>{datetime.now().strftime('%H:%M:%S')}</code>"

        return self.send_message(message, disable_notification=False)

    def send_drawdown_alert(self, current_drawdown: float, max_allowed: float) -> bool:
        """Alerte de drawdown"""
        return self.send_risk_alert(
            "Drawdown Eleve",
            f"Le drawdown actuel ({current_drawdown:.2f}%) approche du maximum autorise.",
            current_drawdown,
            max_allowed
        )

    def send_daily_loss_alert(self, current_loss: float, max_allowed: float) -> bool:
        """Alerte de perte journaliere"""
        return self.send_risk_alert(
            "Perte Journaliere",
            f"La perte du jour ({current_loss:.2f}%) approche du maximum autorise.",
            current_loss,
            max_allowed
        )

    # =========================================================================
    # RESUME QUOTIDIEN
    # =========================================================================

    def send_daily_summary(self, portfolio_value: float = None,
                           daily_pnl: float = None,
                           open_positions: List[Dict] = None,
                           top_signals: List[Dict] = None) -> bool:
        """Envoie le resume quotidien"""

        stats = self.daily_stats

        # Win rate
        total_trades = stats['winning_trades'] + stats['losing_trades']
        win_rate = (stats['winning_trades'] / total_trades * 100) if total_trades > 0 else 0

        message = f"""
📊 <b>RESUME QUOTIDIEN</b>
{'━' * 28}
<b>Date:</b> {datetime.now().strftime('%d/%m/%Y')}

<b>Performance:</b>
"""

        if portfolio_value:
            message += f"  - Portefeuille: ${portfolio_value:,.2f}\n"
        if daily_pnl is not None:
            emoji = "📈" if daily_pnl >= 0 else "📉"
            message += f"  - P&L Jour: {emoji} ${daily_pnl:+,.2f}\n"

        message += f"""
<b>Statistiques:</b>
  - Signaux envoyes: {stats['signals_sent']}
  - Trades ouverts: {stats['trades_opened']}
  - Trades fermes: {stats['trades_closed']}
  - Win Rate: {win_rate:.1f}%
  - P&L Total: ${stats['total_pnl']:+,.2f}
"""

        if open_positions:
            message += f"\n<b>Positions ouvertes ({len(open_positions)}):</b>\n"
            for pos in open_positions[:5]:  # Max 5
                pnl = pos.get('pnl', 0)
                emoji = "🟢" if pnl >= 0 else "🔴"
                message += f"  {emoji} {pos['symbol']}: ${pnl:+,.2f}\n"

        if top_signals:
            message += f"\n<b>Meilleurs signaux du jour:</b>\n"
            for sig in top_signals[:3]:  # Top 3
                emoji = "🔵" if sig['direction'] == 'BUY' else "🟠"
                message += f"  {emoji} {sig['symbol']}: {sig['confidence']:.0f}%\n"

        message += f"\n<i>Bon trading! 🚀</i>"

        success = self.send_message(message)

        # Reset daily stats
        if success:
            self._reset_daily_stats()

        return success

    def _reset_daily_stats(self):
        """Reset les stats journalieres"""
        self.daily_stats = {
            'signals_sent': 0,
            'trades_opened': 0,
            'trades_closed': 0,
            'total_pnl': 0.0,
            'winning_trades': 0,
            'losing_trades': 0,
        }

    # =========================================================================
    # ALERTES SYSTEME
    # =========================================================================

    def send_system_status(self, status: str, details: str = None) -> bool:
        """Envoie un status systeme"""
        emoji_map = {
            'online': '✅',
            'offline': '❌',
            'warning': '⚠️',
            'info': 'ℹ️',
        }

        emoji = emoji_map.get(status.lower(), 'ℹ️')

        message = f"""
{emoji} <b>STATUS SYSTEME</b>
{'━' * 28}

<b>Status:</b> {status.upper()}
"""

        if details:
            message += f"\n{details}"

        message += f"\n\n<code>{datetime.now().strftime('%H:%M:%S')}</code>"

        return self.send_message(message, disable_notification=(status.lower() == 'info'))

    def send_startup_message(self) -> bool:
        """Message de demarrage"""
        return self.send_system_status(
            "online",
            "ProTrendEA est maintenant actif et surveille les marches.\n\n"
            "Commandes disponibles:\n"
            "/status - Voir le status\n"
            "/positions - Positions ouvertes\n"
            "/stats - Statistiques du jour"
        )

    def send_error_alert(self, error_type: str, error_message: str) -> bool:
        """Alerte d'erreur"""
        message = f"""
🚨 <b>ERREUR SYSTEME</b>
{'━' * 28}

<b>Type:</b> {error_type}
<b>Message:</b> {error_message}

<code>{datetime.now().strftime('%H:%M:%S')}</code>
"""
        return self.send_message(message)

    # =========================================================================
    # CONFIGURATION
    # =========================================================================

    def set_config(self, **kwargs):
        """Met a jour la configuration"""
        for key, value in kwargs.items():
            if key in self.config:
                self.config[key] = value
                logger.info(f"Config mise a jour: {key} = {value}")

    def get_chat_id_from_updates(self) -> Optional[str]:
        """
        Recupere le chat_id depuis les messages recus.
        Utile pour la configuration initiale.
        """
        result = self._make_request('getUpdates', {'limit': 1})

        if result and result.get('result'):
            updates = result['result']
            if updates:
                chat_id = updates[0].get('message', {}).get('chat', {}).get('id')
                if chat_id:
                    logger.info(f"Chat ID trouve: {chat_id}")
                    return str(chat_id)

        logger.warning("Aucun message trouve. Envoyez /start au bot d'abord.")
        return None


# =============================================================================
# INTEGRATION AVEC LES BRIDGES
# =============================================================================

class AlertManager:
    """
    Gestionnaire global des alertes.
    S'integre avec les bridges MT5 et Binance.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.telegram = TelegramAlerter()
        self._initialized = True

        logger.info("AlertManager initialise")

    def on_signal_detected(self, symbol: str, direction: str, confidence: float,
                           price: float, indicators: Dict = None,
                           stop_loss: float = None, take_profit: float = None):
        """Appele quand un signal est detecte par l'IA"""
        signal = TradingSignal(
            symbol=symbol,
            direction=direction,
            confidence=confidence,
            price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators=indicators,
            timestamp=datetime.now()
        )

        self.telegram.send_signal_alert(signal)

    def on_trade_opened(self, symbol: str, direction: str, price: float,
                        quantity: float, stop_loss: float = None,
                        take_profit: float = None):
        """Appele quand un trade est ouvert"""
        self.telegram.send_trade_opened_alert(
            symbol, direction, price, quantity, stop_loss, take_profit
        )

    def on_trade_closed(self, symbol: str, direction: str,
                        entry_price: float, exit_price: float,
                        quantity: float, pnl: float, reason: str = "Manuel"):
        """Appele quand un trade est ferme"""
        self.telegram.send_trade_closed_alert(
            symbol, direction, entry_price, exit_price, quantity, pnl, reason
        )

    def on_risk_threshold(self, alert_type: str, current: float, threshold: float):
        """Appele quand un seuil de risque est atteint"""
        if alert_type == "drawdown":
            self.telegram.send_drawdown_alert(current, threshold)
        elif alert_type == "daily_loss":
            self.telegram.send_daily_loss_alert(current, threshold)


# =============================================================================
# UTILITAIRES
# =============================================================================

def setup_telegram():
    """Assistant de configuration Telegram"""
    print("""
    ============================================================
    |     Configuration des Alertes Telegram                   |
    ============================================================
    """)

    token = input("Entrez votre Bot Token Telegram: ").strip()

    if not token:
        print("Token invalide!")
        return

    # Test du token
    alerter = TelegramAlerter(bot_token=token)

    print("\nRecherche du Chat ID...")
    print("Assurez-vous d'avoir envoye /start a votre bot!")

    chat_id = alerter.get_chat_id_from_updates()

    if chat_id:
        print(f"\nChat ID trouve: {chat_id}")

        # Test d'envoi
        alerter.chat_id = chat_id
        if alerter.send_message("✅ <b>Test reussi!</b>\n\nLes alertes ProTrendEA sont configurees."):
            print("Message de test envoye avec succes!")

            # Sauvegarde dans .env
            env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')

            print(f"\nAjoutez ces lignes a votre fichier .env:")
            print(f"TELEGRAM_BOT_TOKEN={token}")
            print(f"TELEGRAM_CHAT_ID={chat_id}")
        else:
            print("Echec de l'envoi du message de test.")
    else:
        print("Impossible de trouver le Chat ID.")
        print("1. Ouvrez Telegram")
        print("2. Cherchez votre bot")
        print("3. Envoyez /start")
        print("4. Relancez ce script")


def main():
    """Test des alertes"""
    print("Test du systeme d'alertes Telegram...")

    alerter = TelegramAlerter()

    if not alerter.is_configured():
        print("Bot non configure. Lancement de l'assistant...")
        setup_telegram()
        return

    # Test signal
    signal = TradingSignal(
        symbol="BTCUSDT",
        direction="BUY",
        confidence=82.5,
        price=90250.00,
        stop_loss=88500.00,
        take_profit=94000.00,
        indicators={
            'rsi': 35,
            'macd': 'Croisement haussier',
            'trend': 'Haussier',
        }
    )

    print("Envoi d'un signal de test...")
    if alerter.send_signal_alert(signal):
        print("Signal envoye!")
    else:
        print("Echec de l'envoi")


if __name__ == '__main__':
    main()
