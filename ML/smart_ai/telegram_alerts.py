"""
Telegram Alerts System
Real-time notifications for trading events
"""

import os
import logging
import asyncio
import threading
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    """Alert severity levels"""
    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertType(Enum):
    """Types of alerts"""
    TRADE_OPENED = "trade_opened"
    TRADE_CLOSED = "trade_closed"
    PROFIT_TARGET = "profit_target"
    LOSS_ALERT = "loss_alert"
    SIGNAL = "signal"
    SYSTEM_STATUS = "system_status"
    RISK_ALERT = "risk_alert"
    RETRAIN_STATUS = "retrain_status"
    DAILY_REPORT = "daily_report"


@dataclass
class Alert:
    """Alert data structure"""
    type: AlertType
    level: AlertLevel
    system: str
    message: str
    data: Optional[Dict] = None
    timestamp: datetime = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class TelegramAlertsSystem:
    """
    Telegram notification system for trading alerts

    Features:
    - Real-time trade notifications
    - Daily performance reports
    - Risk alerts
    - System status updates
    - Customizable alert levels
    """

    # Emoji mapping
    EMOJIS = {
        AlertLevel.INFO: "",
        AlertLevel.SUCCESS: "",
        AlertLevel.WARNING: "",
        AlertLevel.CRITICAL: ""
    }

    SYSTEM_EMOJIS = {
        'forex': "",
        'gold': "",
        'crypto': "",
        'binary': "",
        'indices': ""
    }

    def __init__(self, bot_token: Optional[str] = None, chat_id: Optional[str] = None):
        """
        Initialize Telegram alerts

        Args:
            bot_token: Telegram bot token (or set TELEGRAM_BOT_TOKEN env var)
            chat_id: Telegram chat ID (or set TELEGRAM_CHAT_ID env var)
        """
        self.bot_token = bot_token or os.environ.get('TELEGRAM_BOT_TOKEN')
        self.chat_id = chat_id or os.environ.get('TELEGRAM_CHAT_ID')

        self.enabled = bool(self.bot_token and self.chat_id)
        self.alert_queue: List[Alert] = []
        self._running = False
        self._thread = None

        # Alert filters
        self.min_alert_level = AlertLevel.INFO
        self.muted_systems: List[str] = []
        self.muted_types: List[AlertType] = []

        # Rate limiting
        self.rate_limit = 30  # Max alerts per minute
        self.alerts_sent_this_minute = 0
        self.last_minute = datetime.now().minute

        # Persistent event loop (avoid creating a new one per send_message call)
        self._loop = None

        if not self.enabled:
            logger.warning("Telegram alerts disabled: Missing bot_token or chat_id")

    async def _send_message_async(self, text: str, parse_mode: str = 'HTML') -> bool:
        """Send message via Telegram API"""
        if not self.enabled:
            return False

        try:
            import aiohttp

            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': parse_mode,
                'disable_web_page_preview': True
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload) as response:
                    if response.status == 200:
                        return True
                    else:
                        error = await response.text()
                        logger.error(f"Telegram API error: {error}")
                        return False

        except ImportError:
            logger.error("aiohttp not installed. Run: pip install aiohttp")
            return False
        except Exception as e:
            logger.error(f"Telegram send error: {e}")
            return False

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        """Get or create a persistent event loop."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def send_message(self, text: str) -> bool:
        """Send message synchronously using persistent event loop."""
        if not self.enabled:
            logger.info(f"[TELEGRAM DISABLED] {text}")
            return False

        try:
            loop = self._get_loop()
            result = loop.run_until_complete(self._send_message_async(text))
            return result
        except Exception as e:
            logger.error(f"Send error: {e}")
            # Reset loop on error so next call creates a fresh one
            if self._loop and not self._loop.is_closed():
                self._loop.close()
            self._loop = None
            return False

    def send_alert(self, alert: Alert) -> bool:
        """Send an alert"""
        # Check filters
        if alert.level.value < self.min_alert_level.value:
            return False

        if alert.system in self.muted_systems:
            return False

        if alert.type in self.muted_types:
            return False

        # Rate limiting
        current_minute = datetime.now().minute
        if current_minute != self.last_minute:
            self.alerts_sent_this_minute = 0
            self.last_minute = current_minute

        if self.alerts_sent_this_minute >= self.rate_limit:
            logger.warning("Rate limit reached, alert queued")
            self.alert_queue.append(alert)
            return False

        # Format message
        message = self._format_alert(alert)

        # Send
        success = self.send_message(message)
        if success:
            self.alerts_sent_this_minute += 1

        return success

    def _format_alert(self, alert: Alert) -> str:
        """Format alert as Telegram message"""
        emoji = self.EMOJIS.get(alert.level, "")
        system_emoji = self.SYSTEM_EMOJIS.get(alert.system, "")

        header = f"{emoji} <b>{alert.type.value.upper()}</b> {system_emoji}"
        body = alert.message

        # Add data details
        details = ""
        if alert.data:
            if 'symbol' in alert.data:
                details += f"\nSymbol: <code>{alert.data['symbol']}</code>"
            if 'direction' in alert.data:
                direction = "" if alert.data['direction'] == 'BUY' else ""
                details += f"\nDirection: {direction} {alert.data['direction']}"
            if 'price' in alert.data:
                details += f"\nPrice: <code>{alert.data['price']}</code>"
            if 'profit' in alert.data:
                profit = alert.data['profit']
                profit_emoji = "" if profit > 0 else ""
                details += f"\nProfit: {profit_emoji} ${profit:+.2f}"
            if 'confidence' in alert.data:
                details += f"\nConfidence: {alert.data['confidence']*100:.1f}%"
            if 'balance' in alert.data:
                details += f"\nBalance: ${alert.data['balance']:,.2f}"
            if 'win_rate' in alert.data:
                details += f"\nWin Rate: {alert.data['win_rate']:.1f}%"

        timestamp = alert.timestamp.strftime('%H:%M:%S')

        return f"{header}\n\n{body}{details}\n\n<i>{timestamp}</i>"

    # Convenience methods for common alerts

    def trade_opened(self, system: str, symbol: str, direction: str, price: float,
                     confidence: float = None, lot_size: float = None):
        """Send trade opened alert"""
        data = {
            'symbol': symbol,
            'direction': direction,
            'price': price
        }
        if confidence:
            data['confidence'] = confidence
        if lot_size:
            data['lot_size'] = lot_size

        alert = Alert(
            type=AlertType.TRADE_OPENED,
            level=AlertLevel.INFO,
            system=system,
            message=f"New {direction} position opened on {symbol}",
            data=data
        )
        return self.send_alert(alert)

    def trade_closed(self, system: str, symbol: str, direction: str, profit: float,
                     pips: float = None, duration: str = None):
        """Send trade closed alert"""
        level = AlertLevel.SUCCESS if profit > 0 else AlertLevel.WARNING

        data = {
            'symbol': symbol,
            'direction': direction,
            'profit': profit
        }
        if pips:
            data['pips'] = pips
        if duration:
            data['duration'] = duration

        result = "WIN" if profit > 0 else "LOSS"
        alert = Alert(
            type=AlertType.TRADE_CLOSED,
            level=level,
            system=system,
            message=f"{result}: {direction} {symbol} closed",
            data=data
        )
        return self.send_alert(alert)

    def profit_target_reached(self, system: str, profit: float, target: float):
        """Send profit target reached alert"""
        alert = Alert(
            type=AlertType.PROFIT_TARGET,
            level=AlertLevel.SUCCESS,
            system=system,
            message=f"Daily profit target reached!",
            data={'profit': profit, 'target': target}
        )
        return self.send_alert(alert)

    def risk_alert(self, system: str, message: str, risk_level: str = 'high'):
        """Send risk alert"""
        level = AlertLevel.CRITICAL if risk_level == 'critical' else AlertLevel.WARNING

        alert = Alert(
            type=AlertType.RISK_ALERT,
            level=level,
            system=system,
            message=message,
            data={'risk_level': risk_level}
        )
        return self.send_alert(alert)

    def signal(self, system: str, symbol: str, direction: str, confidence: float,
               quality: int = None):
        """Send signal alert"""
        data = {
            'symbol': symbol,
            'direction': direction,
            'confidence': confidence
        }
        if quality:
            data['quality'] = quality

        alert = Alert(
            type=AlertType.SIGNAL,
            level=AlertLevel.INFO,
            system=system,
            message=f"New signal: {direction} {symbol}",
            data=data
        )
        return self.send_alert(alert)

    def system_status(self, system: str, status: str, message: str = None):
        """Send system status alert"""
        level = AlertLevel.SUCCESS if status == 'online' else AlertLevel.WARNING

        alert = Alert(
            type=AlertType.SYSTEM_STATUS,
            level=level,
            system=system,
            message=message or f"System {status}",
            data={'status': status}
        )
        return self.send_alert(alert)

    def retrain_status(self, system: str, status: str, accuracy: float = None):
        """Send retraining status alert"""
        level = AlertLevel.SUCCESS if status == 'completed' else AlertLevel.INFO

        data = {'status': status}
        if accuracy:
            data['accuracy'] = accuracy

        alert = Alert(
            type=AlertType.RETRAIN_STATUS,
            level=level,
            system=system,
            message=f"Model retraining {status}",
            data=data
        )
        return self.send_alert(alert)

    def daily_report(self, summary: Dict[str, Any]):
        """Send daily performance report"""
        # Format detailed report
        total_profit = summary.get('total_profit', 0)
        total_trades = summary.get('total_trades', 0)
        win_rate = summary.get('win_rate', 0)

        profit_emoji = "" if total_profit > 0 else ""

        message = f"""<b>DAILY TRADING REPORT</b>

{profit_emoji} <b>Total P&L:</b> ${total_profit:+,.2f}
 <b>Total Trades:</b> {total_trades}
 <b>Win Rate:</b> {win_rate:.1f}%

<b>By System:</b>"""

        for system, data in summary.get('systems', {}).items():
            emoji = self.SYSTEM_EMOJIS.get(system, "")
            pnl = data.get('pnl', 0)
            trades = data.get('trades', 0)
            message += f"\n{emoji} {system.upper()}: ${pnl:+.2f} ({trades} trades)"

        message += f"\n\n<i>Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M')}</i>"

        return self.send_message(message)

    def mute_system(self, system: str):
        """Mute alerts for a system"""
        if system not in self.muted_systems:
            self.muted_systems.append(system)

    def unmute_system(self, system: str):
        """Unmute alerts for a system"""
        if system in self.muted_systems:
            self.muted_systems.remove(system)

    def set_min_level(self, level: AlertLevel):
        """Set minimum alert level"""
        self.min_alert_level = level

    def test_connection(self) -> bool:
        """Test Telegram connection"""
        return self.send_message(" Test message from Trading Bot - Connection OK!")


# Global instance
telegram_alerts = TelegramAlertsSystem()


def get_telegram_alerts() -> TelegramAlertsSystem:
    """Get global telegram alerts instance"""
    return telegram_alerts


# CLI for testing
if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Telegram Alerts Test')
    parser.add_argument('--token', help='Bot token')
    parser.add_argument('--chat', help='Chat ID')
    parser.add_argument('--test', action='store_true', help='Send test message')
    args = parser.parse_args()

    if args.token and args.chat:
        alerts = TelegramAlertsSystem(bot_token=args.token, chat_id=args.chat)
        if args.test:
            alerts.test_connection()
    else:
        print("Usage: python telegram_alerts.py --token BOT_TOKEN --chat CHAT_ID --test")
