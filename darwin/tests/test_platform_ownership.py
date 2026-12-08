"""
darwin ne touche qu'a ce qui lui appartient.

Le reconciliateur solde toute position « absente du plan ». C'est voulu
pour les positions de darwin -- une strategie retiree ne doit pas laisser
sa position derriere elle -- mais desastreux pour le reste du compte :
sur MT5, les positions des autres EA et celles ouvertes a la main ; sur
Binance, toutes les cryptos detenues a titre perso. Ces tests verrouillent
le filtre, avec de faux clients : aucun appel reseau.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from darwin.broker import (  # noqa: E402
    OrderIntent,
    OrderSide,
    Reconciler,
    RejectionReason,
)
from darwin.contracts import Allocation, MarketRegime, RegimeReading  # noqa: E402
from darwin.platforms import BinanceBroker, MT5Broker  # noqa: E402

DARWIN_MAGIC = 20261207

#: Un plan sans aucune ligne : tout en reserve.
EMPTY_PLAN = Allocation(
    regime=RegimeReading(MarketRegime.CALM_TREND, 0.8, 0.09, 0.4, 0.6, 0.2),
    slices=[], cash_fraction=1.0)


def mt5_position(symbol, magic, volume=0.1, kind=0):
    return SimpleNamespace(symbol=symbol, magic=magic, type=kind, volume=volume,
                           price_open=1.08, price_current=1.09)


def mt5_broker(positions) -> MT5Broker:
    return sizing_broker(positions)             # defini plus bas, sans terminal


class FakeBinanceClient:
    def __init__(self, balances, prices):
        self._balances = balances
        self._prices = prices
        self.ticker_calls = 0

    def get_account(self):
        return {"balances": [{"asset": a, "free": str(q), "locked": "0"}
                             for a, q in self._balances.items()]}

    def get_all_tickers(self):
        self.ticker_calls += 1
        return [{"symbol": s, "price": str(p)} for s, p in self._prices.items()]


def binance_broker(balances, prices, managed) -> BinanceBroker:
    broker = object.__new__(BinanceBroker)      # sans connexion
    broker._client = FakeBinanceClient(balances, prices)
    broker.quote_asset = "USDT"
    broker.testnet = True
    broker._filters = {}
    broker.managed_symbols = frozenset(managed)
    return broker


class TestMT5SeesOnlyItsOwnPositions(unittest.TestCase):

    def test_positions_of_other_eas_and_manual_trades_are_invisible(self):
        broker = mt5_broker([
            mt5_position("EURUSD", DARWIN_MAGIC),
            mt5_position("EURUSD", 0),            # ouverte a la main
            mt5_position("USDJPY", 123456),       # un autre EA
        ])
        account = broker.read_account()
        self.assertEqual([p.symbol for p in account.positions], ["EURUSD"])

    def test_an_empty_plan_never_closes_foreign_positions(self):
        """Le scenario evite : un plan vide soldait tout le compte."""
        broker = mt5_broker([mt5_position("EURUSD", 0),
                             mt5_position("USDJPY", 123456)])
        account = broker.read_account()
        intents = Reconciler().plan_orders(EMPTY_PLAN,
                                           account, broker)
        self.assertEqual(intents, [])


class TestMT5RefusesHedgingAccounts(unittest.TestCase):
    """
    Sur un compte hedging, vendre pour alleger un achat ouvre une seconde
    position au lieu d'alleger : darwin empilerait des ordres a chaque
    cycle. L'adaptateur doit refuser d'envoyer, sans planter la lecture.
    """

    def _connect(self, margin_mode):
        import darwin.platforms as platforms

        account = SimpleNamespace(login=1, server="Demo", trade_mode=0,
                                  margin_mode=margin_mode, equity=1.0, currency="USD")
        fake = SimpleNamespace(initialize=lambda **kw: True,
                               account_info=lambda: account,
                               last_error=lambda: (0, "ok"),
                               shutdown=lambda: None)
        original = sys.modules.get("MetaTrader5")
        sys.modules["MetaTrader5"] = fake
        try:
            return platforms.MT5Broker()
        finally:
            if original is None:
                sys.modules.pop("MetaTrader5", None)
            else:
                sys.modules["MetaTrader5"] = original

    def test_a_hedging_account_cannot_send_orders(self):
        broker = self._connect(margin_mode=2)
        self.assertFalse(broker.can_trade)
        self.assertIn("HEDGING", broker.trade_block_reason)

    def test_a_netting_account_can(self):
        broker = self._connect(margin_mode=0)
        self.assertTrue(broker.can_trade)
        self.assertEqual(broker.trade_block_reason, "")


class SizingMT5:
    """Faux terminal qui connait les regles des symboles et note l'ordre envoye."""

    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    TRADE_ACTION_DEAL, ORDER_TYPE_BUY, ORDER_TYPE_SELL = 1, 0, 1
    ORDER_TIME_GTC, TRADE_RETCODE_DONE = 0, 10009

    SYMBOLS = {
        "EURUSD": dict(trade_contract_size=100_000.0, currency_profit="USD",
                       volume_min=0.01, volume_step=0.01, volume_max=500.0,
                       filling_mode=1),
        "USDJPY": dict(trade_contract_size=100_000.0, currency_profit="JPY",
                       volume_min=0.01, volume_step=0.01, volume_max=500.0,
                       filling_mode=2),
    }

    def __init__(self, positions=()):
        self._positions = list(positions)
        self.sent = []

    def account_info(self):
        return SimpleNamespace(equity=100_000.0, currency="USD")

    def positions_get(self):
        return self._positions

    def symbol_info(self, symbol):
        rules = self.SYMBOLS.get(symbol)
        return SimpleNamespace(**rules) if rules else None

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.0861, ask=1.0863)

    def order_send(self, request):
        self.sent.append(request)
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=1,
                               volume=request["volume"], price=request["price"],
                               comment="done")

    def last_error(self):
        return (0, "ok")


def sizing_broker(positions=()) -> MT5Broker:
    broker = object.__new__(MT5Broker)
    broker._mt5 = SizingMT5(positions)
    broker.magic = DARWIN_MAGIC
    broker.deviation = 20
    broker.filling_mode = None
    return broker


class TestMT5Sizing(unittest.TestCase):
    """
    Le defaut le plus couteux trouve avant tout essai : darwin raisonne
    en unites (18 000 EUR), MT5 en lots (0.18). Les unites partaient
    comme des lots -- 18 000 lots, plafonnes au maximum du courtier.
    """

    def _buy(self, symbol, units):
        return OrderIntent(symbol=symbol, side=OrderSide.BUY, quantity=units,
                           reason="test", reference_price=1.0862)

    def test_units_are_sent_as_lots(self):
        broker = sizing_broker()
        result = broker.submit(self._buy("EURUSD", 18_000.0))
        self.assertTrue(result.executed)
        self.assertAlmostEqual(broker._mt5.sent[0]["volume"], 0.18)
        self.assertAlmostEqual(result.filled_quantity, 18_000.0)

    def test_positions_are_read_back_in_units(self):
        """Sinon 0.18 lot se lisait 0.18 EUR, et darwin rachetait sans fin."""
        broker = sizing_broker([mt5_position("EURUSD", DARWIN_MAGIC, volume=0.18)])
        account = broker.read_account()
        self.assertAlmostEqual(account.positions[0].quantity, 18_000.0)
        self.assertAlmostEqual(account.exposure_in("EURUSD"), 18_000 * 1.09 / 100_000)

    def test_volume_is_rounded_down_never_up(self):
        broker = sizing_broker()
        broker.submit(self._buy("EURUSD", 18_999.0))        # 0.18999 lot
        self.assertAlmostEqual(broker._mt5.sent[0]["volume"], 0.18)

    def test_below_the_minimum_lot_nothing_is_sent(self):
        """L'ancien arrondi remontait au lot minimum : il gonflait l'ordre."""
        broker = sizing_broker()
        result = broker.submit(self._buy("EURUSD", 500.0))   # 0.005 lot
        self.assertIs(result.rejected_by, RejectionReason.BELOW_MINIMUM)
        self.assertEqual(broker._mt5.sent, [])

    def test_symbols_not_quoted_in_account_currency_are_refused(self):
        """USDJPY se mesure en yens : compare a des dollars, x150."""
        broker = sizing_broker()
        result = broker.submit(self._buy("USDJPY", 10_000.0))
        self.assertFalse(result.executed)
        self.assertEqual(broker._mt5.sent, [])
        self.assertEqual(broker.price_of("USDJPY"), 0.0)

    def test_the_filling_mode_follows_the_symbol(self):
        broker = sizing_broker()
        broker.submit(self._buy("EURUSD", 18_000.0))
        self.assertEqual(broker._mt5.sent[0]["type_filling"], SizingMT5.ORDER_FILLING_FOK)


class TestBinanceSeesOnlyManagedPairs(unittest.TestCase):

    BALANCES = {"USDT": 1000.0, "BTC": 0.01, "SOL": 50.0, "DOGE": 10_000.0}
    PRICES = {"BTCUSDT": 60_000.0, "SOLUSDT": 150.0, "DOGEUSDT": 0.1}

    def test_unmanaged_holdings_are_neither_seen_nor_counted(self):
        broker = binance_broker(self.BALANCES, self.PRICES, {"BTCUSDT"})
        account = broker.read_account()
        self.assertEqual([p.symbol for p in account.positions], ["BTCUSDT"])
        # capital = USDT + BTC gere ; ni SOL ni DOGE
        self.assertAlmostEqual(account.equity, 1000.0 + 0.01 * 60_000.0)

    def test_an_empty_plan_never_sells_personal_holdings(self):
        broker = binance_broker(self.BALANCES, self.PRICES, {"BTCUSDT"})
        account = broker.read_account()
        intents = Reconciler().plan_orders(EMPTY_PLAN,
                                           account, broker)
        self.assertEqual({i.symbol for i in intents}, {"BTCUSDT"})

    def test_without_managed_pairs_nothing_is_visible(self):
        broker = binance_broker(self.BALANCES, self.PRICES, set())
        self.assertEqual(broker.read_account().positions, [])

    def test_prices_are_fetched_in_one_call(self):
        """Un appel par actif prenait des minutes sur le testnet."""
        broker = binance_broker(self.BALANCES, self.PRICES, {"BTCUSDT", "SOLUSDT"})
        broker.read_account()
        self.assertEqual(broker._client.ticker_calls, 1)

    def test_orders_on_unmanaged_pairs_are_refused_before_the_exchange(self):
        broker = binance_broker(self.BALANCES, self.PRICES, {"BTCUSDT"})
        result = broker.submit(OrderIntent(symbol="DOGEUSDT", side=OrderSide.SELL,
                                           quantity=10_000.0, reason="test"))
        self.assertFalse(result.executed)
        self.assertIs(result.rejected_by, RejectionReason.UNMANAGED_SYMBOL)


if __name__ == "__main__":
    unittest.main()
