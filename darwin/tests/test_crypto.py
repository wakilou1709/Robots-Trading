"""La crypto au comptant : frais reels, pas de levier, pas de vente a decouvert."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ML"))
from backtesting.backtest_engine import SYMBOL_COSTS, BacktestConfig, BacktestEngine  # noqa: E402

from darwin.arena import is_long_only, long_only_signals  # noqa: E402


def bars(n=60, price=50_000.0, step=100.0):
    idx = pd.date_range("2026-01-01", periods=n, freq="h")
    close = [price + i * step for i in range(n)]
    return pd.DataFrame({"open": close, "high": [c + 50 for c in close],
                         "low": [c - 50 for c in close], "close": close}, index=idx)


def one_buy(df, at=20):
    s = pd.DataFrame({"direction": 1, "quality": 0.0, "regime": 1}, index=df.index)
    s.iloc[at, 0], s.iloc[at, 1] = 2, 90.0
    return s


class TestCryptoCosts(unittest.TestCase):

    def test_spot_fees_are_charged_on_both_sides(self):
        df = bars()
        cfg = BacktestConfig(initial_capital=100_000.0, max_holding_bars=5)
        result = BacktestEngine(cfg).run(df, one_buy(df), symbol="BTCUSDT")
        trade = result.trades[0]
        expected = 0.001 * (trade.entry_price + trade.exit_price) * trade.size
        self.assertAlmostEqual(trade.commission, expected, places=6)
        self.assertGreater(trade.commission, 0)

    def test_no_leverage_on_spot(self):
        df = bars()
        cfg = BacktestConfig(initial_capital=10_000.0, risk_per_trade=0.03,
                             default_sl_atr=0.5, max_holding_bars=5)
        result = BacktestEngine(cfg).run(df, one_buy(df), symbol="BTCUSDT")
        trade = result.trades[0]
        self.assertLessEqual(trade.size * trade.entry_price, 10_000.0 + 1e-6)

    def test_eth_pip_value_matches_its_pip_size(self):
        eth = SYMBOL_COSTS["ETHUSDT"]
        self.assertAlmostEqual(eth["pip_value_usd"], eth["pip_size"] * eth["units_per_lot"])

    def test_forex_is_unchanged(self):
        self.assertNotIn("commission_pct", SYMBOL_COSTS["EURUSD"])


class TestLongOnly(unittest.TestCase):

    def test_spot_pairs_are_long_only(self):
        self.assertTrue(is_long_only("BTCUSDT"))
        self.assertFalse(is_long_only("EURUSD"))

    def test_sell_signals_become_waits(self):
        s = pd.DataFrame({"direction": [0, 1, 2]})
        self.assertEqual(list(long_only_signals(s)["direction"]), [1, 1, 2])


if __name__ == "__main__":
    unittest.main()


# -- protection Binance : OCO, sans reseau ----------------------------------

from darwin.live_signals import LiveStance, rescale_protection  # noqa: E402
from darwin.platforms import BinanceBroker  # noqa: E402


class FakeBinanceClient:
    def __init__(self, held=0.5, price=100.0):
        self.held, self.price = held, price
        self.open_orders, self.ocos, self.cancelled = [], [], []

    def get_account(self):
        return {"balances": [{"asset": "BTC", "free": str(self.held), "locked": "0"},
                             {"asset": "USDT", "free": "1000", "locked": "0"}]}

    def get_symbol_ticker(self, symbol):
        return {"price": str(self.price)}

    def get_symbol_info(self, symbol):
        return {"orderTypes": ["LIMIT", "LIMIT_MAKER", "MARKET", "STOP_LOSS_LIMIT"],
                "filters": [{"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001"},
                            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                            {"filterType": "NOTIONAL", "minNotional": "5"}]}

    def get_open_orders(self, symbol):
        return list(self.open_orders)

    def cancel_order(self, symbol, orderId):
        self.cancelled.append(orderId)
        self.open_orders = [o for o in self.open_orders if o["orderId"] != orderId]

    def create_oco_order(self, **params):
        self.ocos.append(params)
        self.open_orders = [
            {"orderId": 1, "clientOrderId": params["aboveClientOrderId"],
             "price": params["abovePrice"], "stopPrice": "0", "origQty": params["quantity"]},
            {"orderId": 2, "clientOrderId": params["belowClientOrderId"],
             "price": params.get("belowPrice", "0"), "stopPrice": params["belowStopPrice"],
             "origQty": params["quantity"]}]
        return {"orderListId": 7}


def binance(client):
    b = BinanceBroker.__new__(BinanceBroker)
    b._client, b.quote_asset, b.testnet = client, "USDT", True
    b.managed_symbols, b._filters, b.can_trade = frozenset({"BTCUSDT"}), {}, True
    return b


class TestBinanceProtection(unittest.TestCase):

    def test_places_a_sell_oco_tagged_as_darwin(self):
        c = FakeBinanceClient()
        self.assertEqual(binance(c).set_protection("BTCUSDT", 95.0, 110.0), "ok")
        oco = c.ocos[0]
        self.assertEqual(oco["side"], "SELL")
        self.assertEqual(oco["quantity"], "0.500")
        self.assertEqual(oco["belowType"], "STOP_LOSS_LIMIT")   # STOP_LOSS non offert
        self.assertTrue(oco["listClientOrderId"].startswith("darwin-"))

    def test_same_levels_twice_is_unchanged(self):
        c = FakeBinanceClient()
        b = binance(c)
        b.set_protection("BTCUSDT", 95.0, 110.0)
        self.assertEqual(b.set_protection("BTCUSDT", 95.0, 110.0), "inchange")
        self.assertEqual(len(c.ocos), 1)

    def test_new_levels_replace_the_old_oco(self):
        c = FakeBinanceClient()
        b = binance(c)
        b.set_protection("BTCUSDT", 95.0, 110.0)
        self.assertEqual(b.set_protection("BTCUSDT", 97.0, 110.0), "ok")
        self.assertTrue(c.cancelled)
        self.assertEqual(len(c.ocos), 2)

    def test_crossed_levels_are_reported(self):
        self.assertEqual(binance(FakeBinanceClient(price=94.0)).set_protection(
            "BTCUSDT", 95.0, 110.0), "franchi")

    def test_human_orders_are_never_cancelled(self):
        c = FakeBinanceClient()
        c.open_orders = [{"orderId": 99, "clientOrderId": "web_manual", "price": "120",
                          "stopPrice": "0", "origQty": "0.1"}]
        binance(c)._cancel_darwin_orders("BTCUSDT")
        self.assertEqual(c.cancelled, [])

    def test_no_position_no_oco(self):
        c = FakeBinanceClient(held=0.0)
        self.assertEqual(binance(c).set_protection("BTCUSDT", 95.0, 110.0), "aucune position")
        self.assertEqual(c.ocos, [])


class TestRescale(unittest.TestCase):

    def stance(self, close):
        return {"S": LiveStance("S", 2, last_close=close)}

    def test_testnet_prices_rescale_levels(self):
        out = rescale_protection({"BTCUSDT": (95_000.0, 110_000.0)},
                                 self.stance(100_000.0), lambda s: 50_000.0)
        self.assertAlmostEqual(out["BTCUSDT"][0], 47_500.0)
        self.assertAlmostEqual(out["BTCUSDT"][1], 55_000.0)

    def test_real_market_levels_are_untouched(self):
        prot = {"BTCUSDT": (95_000.0, 110_000.0)}
        self.assertEqual(rescale_protection(prot, self.stance(100_000.0),
                                            lambda s: 100_800.0), prot)
