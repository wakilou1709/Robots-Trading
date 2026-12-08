"""
L'arret du superviseur doit atteindre la boucle de trading.

Jusqu'au 8 decembre 2026, darwin.monitor (lance a part) ne levait qu'un
drapeau dans SA memoire : darwin.trade, un autre processus, continuait
d'envoyer des ordres. Et faute de connaitre les symboles de darwin, il
aurait pris sa premiere position pour un « fantome ».
"""

import argparse
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

import darwin.monitor as monitor_module  # noqa: E402
from darwin.broker import (  # noqa: E402
    ExecutionGuards,
    OrderSide,
    PaperBroker,
    Position,
)
from darwin.monitor import Monitor, stop_reason  # noqa: E402


class TestStopFile(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "ARRET"

    def tearDown(self):
        self._dir.cleanup()

    def test_a_stop_is_written_where_the_trading_loop_reads_it(self):
        monitor = Monitor(PaperBroker(), ExecutionGuards(), stop_file=self.path)
        self.assertIsNone(stop_reason(self.path))
        monitor.stop("drawdown de 16 %")
        self.assertIn("drawdown de 16 %", stop_reason(self.path))

    def test_without_a_stop_file_nothing_is_written(self):
        """Les usages internes et les tests gardent l'arret en memoire."""
        monitor = Monitor(PaperBroker(), ExecutionGuards())
        monitor.stop("test")
        self.assertTrue(monitor.is_stopped)
        self.assertFalse(self.path.exists())

    def test_the_trading_loop_refuses_to_run_while_stopped(self):
        from darwin import trade
        monitor_module.STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
        monitor_module.STOP_FILE.write_text("perte journaliere", encoding="utf-8")
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = trade._trade(argparse.Namespace(), PaperBroker())
        finally:
            monitor_module.STOP_FILE.unlink()
        self.assertEqual(code, 2)                   # la boucle --every-bar s'arrete sur 2
        self.assertIn("perte journaliere", out.getvalue())


class TestKnownSymbols(unittest.TestCase):
    def _broker_with(self, symbol):
        broker = PaperBroker(prices={symbol: 1.30})
        broker.positions[symbol] = Position(symbol, OrderSide.BUY, 1000.0,
                                            entry_price=1.30, current_price=1.30)
        return broker

    def test_a_declared_symbol_is_not_a_ghost(self):
        monitor = Monitor(self._broker_with("GBPJPY"), ExecutionGuards())
        monitor.known_symbols |= {"GBPJPY"}
        monitor.check()
        self.assertFalse(monitor.is_stopped)

    def test_an_undeclared_symbol_still_stops(self):
        monitor = Monitor(self._broker_with("EURUSD"), ExecutionGuards())
        monitor.known_symbols |= {"GBPJPY"}
        monitor.check()
        self.assertTrue(monitor.is_stopped)


if __name__ == "__main__":
    unittest.main()
