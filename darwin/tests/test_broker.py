"""
Tests de la couche d'execution.

C'est le seul endroit de darwin ou de l'argent reel bouge. Les tests
portent donc d'abord sur ce qui doit NE PAS arriver :

  - rien ne part sans armement explicite ;
  - rejouer un plan inchange n'envoie aucun ordre ;
  - les garde-fous bornent le plan sans le lire ;
  - un plafond n'empeche jamais de REDUIRE le risque.
"""

import sys
import time
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from darwin.broker import (  # noqa: E402
    AccountSnapshot,
    Broker,
    ExecutionEngine,
    ExecutionGuards,
    ExecutionResult,
    OrderIntent,
    OrderSide,
    PaperBroker,
    Position,
    Reconciler,
    RejectionReason,
)
from darwin.contracts import (  # noqa: E402
    Allocation,
    AllocationSlice,
    MarketRegime,
    RegimeReading,
)
from darwin.platforms import BinaryOptionsNotSupported, PlatformUnavailable  # noqa: E402


def reading() -> RegimeReading:
    return RegimeReading(MarketRegime.CALM_TREND, 0.8, 0.09, 0.4, 0.6, 0.2)


def plan(*slices, cash: float = None) -> Allocation:
    parts = [AllocationSlice(f"{sym}:s{i}", sym, frac)
             for i, (sym, frac) in enumerate(slices)]
    invested = sum(p.fraction for p in parts)
    return Allocation(regime=reading(), slices=parts,
                      cash_fraction=cash if cash is not None else round(1 - invested, 6),
                      total_capital=100_000.0)


def armed(**overrides) -> ExecutionGuards:
    """Garde-fous armes : uniquement dans les tests."""
    defaults = dict(dry_run=False, max_order_fraction=1.0,
                    max_total_exposure=10.0, max_orders_per_cycle=50)
    defaults.update(overrides)
    return ExecutionGuards(**defaults)


class TestNothingFiresByDefault(unittest.TestCase):
    """La regle la plus importante du module."""

    def setUp(self):
        self.broker = PaperBroker(prices={"EURUSD": 1.08})

    def test_dry_run_is_the_default(self):
        self.assertTrue(ExecutionGuards().dry_run)

    def test_a_valid_plan_sends_nothing_in_dry_run(self):
        engine = ExecutionEngine(self.broker)
        # 8 % tient sous le plafond par defaut de 10 % : on teste bien
        # le dry-run, pas le garde-fou de taille.
        results = engine.apply(plan(("EURUSD", 0.08)))
        self.assertTrue(results)
        for result in results:
            self.assertFalse(result.executed)
            self.assertIs(result.rejected_by, RejectionReason.DRY_RUN)
        self.assertEqual(self.broker.positions, {})

    def test_a_dry_run_reports_the_real_reason_an_order_would_fail(self):
        """
        En simulation, un ordre qui serait de toute facon refuse doit le
        dire : « trop gros » est plus utile que « simulation ». Les
        garde-fous passent donc avant le dry-run, a dessein.
        """
        engine = ExecutionEngine(self.broker, ExecutionGuards(max_order_fraction=0.05))
        results = engine.apply(plan(("EURUSD", 0.40)))
        self.assertTrue(any(r.rejected_by is RejectionReason.ORDER_TOO_LARGE
                            for r in results))
        self.assertEqual(self.broker.positions, {})

    def test_the_kill_switch_refuses_even_when_armed(self):
        engine = ExecutionEngine(self.broker, armed(kill_switch=True))
        for result in engine.apply(plan(("EURUSD", 0.2))):
            self.assertIs(result.rejected_by, RejectionReason.KILL_SWITCH)
        self.assertEqual(self.broker.positions, {})

    def test_an_unverified_adapter_cannot_trade(self):
        class Untested(PaperBroker):
            name = "non_eprouve"
            can_trade = False

        broker = Untested(prices={"EURUSD": 1.08})
        results = ExecutionEngine(broker, armed()).apply(plan(("EURUSD", 0.2)))
        self.assertTrue(any(r.rejected_by is RejectionReason.BROKER_ERROR
                            for r in results))


class TestPlanIsATargetNotOrders(unittest.TestCase):
    """Rejouer un plan inchange ne doit rien faire la seconde fois."""

    def setUp(self):
        self.broker = PaperBroker(prices={"EURUSD": 1.08, "XAUUSD": 2400.0})
        self.engine = ExecutionEngine(self.broker, armed())

    def test_replaying_the_same_plan_sends_nothing(self):
        target = plan(("EURUSD", 0.2))
        first = self.engine.apply(target)
        self.assertTrue(any(r.executed for r in first))

        again = Allocation(regime=reading(), slices=target.slices,
                           cash_fraction=target.cash_fraction,
                           total_capital=target.total_capital)
        self.assertEqual(self.engine.apply(again), [],
                         "re-emettre les positions a chaque cycle paie le spread en boucle")

    def test_only_the_difference_is_sent(self):
        self.engine.apply(plan(("EURUSD", 0.2)))
        before = self.broker.positions["EURUSD"].quantity

        results = self.engine.apply(plan(("EURUSD", 0.3)))
        executed = [r for r in results if r.executed]
        self.assertEqual(len(executed), 1)
        # L'ordre ne porte que sur l'ecart de 10 %, pas sur les 30 %.
        self.assertLess(executed[0].intent.quantity, before)

    def test_a_symbol_dropped_from_the_plan_is_closed(self):
        self.engine.apply(plan(("EURUSD", 0.2), ("XAUUSD", 0.2)))
        self.assertIn("XAUUSD", self.broker.positions)

        self.engine.apply(plan(("EURUSD", 0.2)))
        self.assertNotIn("XAUUSD", self.broker.positions,
                         "une strategie retiree ne doit pas laisser sa position")

    def test_an_all_cash_plan_closes_everything(self):
        self.engine.apply(plan(("EURUSD", 0.2), ("XAUUSD", 0.2)))
        self.engine.apply(Allocation(regime=reading(), slices=[], cash_fraction=1.0,
                                     total_capital=100_000.0))
        self.assertEqual(self.broker.positions, {})

    def test_several_strategies_on_one_symbol_become_one_order(self):
        """Le courtier ne connait qu'une position par symbole."""
        merged = Reconciler.targets_from(
            plan(("EURUSD", 0.15), ("EURUSD", 0.10), ("XAUUSD", 0.05)))
        self.assertAlmostEqual(merged["EURUSD"], 0.25)
        self.assertEqual(len(merged), 2)


class TestGuardsBoundThePlan(unittest.TestCase):
    def setUp(self):
        self.broker = PaperBroker(prices={"EURUSD": 1.08, "XAUUSD": 2400.0})

    def test_an_oversized_order_is_refused(self):
        engine = ExecutionEngine(self.broker,
                                 armed(max_order_fraction=0.05))
        results = engine.apply(plan(("EURUSD", 0.40)))
        self.assertTrue(any(r.rejected_by is RejectionReason.ORDER_TOO_LARGE
                            for r in results))
        self.assertEqual(self.broker.positions, {})

    def test_too_many_orders_in_one_cycle_are_refused(self):
        prices = {f"SYM{i}": 100.0 for i in range(8)}
        broker = PaperBroker(prices=prices)
        engine = ExecutionEngine(broker, armed(max_orders_per_cycle=3))
        results = engine.apply(plan(*[(f"SYM{i}", 0.05) for i in range(8)]))
        self.assertEqual(sum(1 for r in results if r.executed), 3)
        self.assertTrue(any(r.rejected_by is RejectionReason.TOO_MANY_ORDERS
                            for r in results))

    def test_a_stale_plan_is_refused_entirely(self):
        engine = ExecutionEngine(self.broker, armed(max_plan_age_seconds=60))
        old = plan(("EURUSD", 0.2))
        old.decided_at = time.time() - 3600
        self.assertEqual(engine.apply(old), [])
        self.assertEqual(self.broker.positions, {})

    def test_an_incoherent_plan_is_refused_entirely(self):
        engine = ExecutionEngine(self.broker, armed())
        broken = plan(("EURUSD", 0.8), ("XAUUSD", 0.8), cash=0.0)
        self.assertEqual(engine.apply(broken), [])
        self.assertEqual(self.broker.positions, {})

    def test_crumbs_are_not_sent(self):
        engine = ExecutionEngine(self.broker, armed(min_order_fraction=0.05))
        self.assertEqual(engine.apply(plan(("EURUSD", 0.01))), [])

    def test_exposure_cap_never_blocks_reducing_risk(self):
        """
        Un compte trop expose ne doit pas devenir un piege : les
        fermetures restent permises au-dela du plafond.
        """
        engine = ExecutionEngine(self.broker, armed(max_total_exposure=10.0))
        engine.apply(plan(("EURUSD", 0.6)))
        self.assertIn("EURUSD", self.broker.positions)

        tight = ExecutionEngine(self.broker, armed(max_total_exposure=0.01))
        results = tight.apply(Allocation(regime=reading(), slices=[],
                                         cash_fraction=1.0, total_capital=100_000.0))
        self.assertTrue(any(r.executed for r in results),
                        "fermer doit rester possible au-dela du plafond")
        self.assertEqual(self.broker.positions, {})

    def test_exposure_cap_blocks_opening(self):
        engine = ExecutionEngine(self.broker, armed(max_total_exposure=0.10))
        engine.apply(plan(("EURUSD", 0.08)))
        results = engine.apply(plan(("EURUSD", 0.08), ("XAUUSD", 0.30)))
        self.assertTrue(any(r.rejected_by is RejectionReason.EXPOSURE_CAP
                            for r in results))

    def test_a_single_order_cannot_vault_over_the_cap(self):
        """
        Le plafond porte sur l'exposition que l'ordre CREERAIT. Teste sur
        l'exposition d'avant, un compte a 8 % sous un plafond de 10 %
        absorbait un ordre de 30 % : le garde-fou ne bloquait que le
        suivant, une fois le mal fait.
        """
        engine = ExecutionEngine(self.broker, armed(max_total_exposure=0.20))
        results = engine.apply(plan(("EURUSD", 0.60)))
        self.assertTrue(any(r.rejected_by is RejectionReason.EXPOSURE_CAP
                            for r in results))
        self.assertEqual(self.broker.positions, {})
        account = self.broker.read_account()
        self.assertLessEqual(account.total_exposure, 0.20)


class TestBrokerFailuresAreContained(unittest.TestCase):
    def test_an_unreadable_account_sends_nothing(self):
        class Blind(PaperBroker):
            def read_account(self):
                raise RuntimeError("courtier injoignable")

        results = ExecutionEngine(Blind(prices={"EURUSD": 1.08}),
                                  armed()).apply(plan(("EURUSD", 0.2)))
        self.assertEqual(results, [])

    def test_a_throwing_submit_becomes_a_rejection(self):
        class Flaky(PaperBroker):
            def submit(self, intent):
                raise RuntimeError("timeout reseau")

        results = ExecutionEngine(Flaky(prices={"EURUSD": 1.08}),
                                  armed()).apply(plan(("EURUSD", 0.2)))
        self.assertTrue(results)
        self.assertTrue(all(not r.executed for r in results))
        self.assertIs(results[0].rejected_by, RejectionReason.BROKER_ERROR)

    def test_a_missing_price_plans_no_order(self):
        broker = PaperBroker(prices={})
        self.assertEqual(ExecutionEngine(broker, armed()).apply(
            plan(("EURUSD", 0.2))), [])


class TestAccountArithmetic(unittest.TestCase):
    def test_exposure_is_computed_from_notional(self):
        account = AccountSnapshot(equity=100_000.0, positions=[
            Position("EURUSD", OrderSide.BUY, 10_000.0, 1.08, 1.08)])
        self.assertAlmostEqual(account.exposure_in("EURUSD"), 0.108)
        self.assertAlmostEqual(account.total_exposure, 0.108)

    def test_a_short_position_counts_as_exposure(self):
        account = AccountSnapshot(equity=100_000.0, positions=[
            Position("EURUSD", OrderSide.SELL, 10_000.0, 1.08, 1.08)])
        self.assertGreater(account.exposure_in("EURUSD"), 0,
                           "une vente expose autant qu'un achat")

    def test_an_empty_account_has_no_exposure(self):
        self.assertEqual(AccountSnapshot(equity=0.0).total_exposure, 0.0)

    def test_reducing_a_short_is_a_buy(self):
        broker = PaperBroker(prices={"EURUSD": 1.08})
        broker.positions["EURUSD"] = Position("EURUSD", OrderSide.SELL,
                                              20_000.0, 1.08, 1.08)
        intents = Reconciler().plan_orders(plan(("EURUSD", 0.05)),
                                           broker.read_account(), broker)
        self.assertEqual(len(intents), 1)
        self.assertIs(intents[0].side, OrderSide.BUY)


class TestPlatformHonesty(unittest.TestCase):
    def test_binary_options_are_explicitly_unsupported(self):
        """
        Un pari a echeance fixe ne s'allege pas : « reduire de 3 % »
        n'existe pas. Pretendre le contraire produirait des ordres
        absurdes.
        """
        self.assertTrue(issubclass(BinaryOptionsNotSupported, NotImplementedError))

    def test_adapters_declare_they_are_not_live_verified(self):
        from darwin.platforms import BinanceBroker, MT5Broker
        self.assertFalse(MT5Broker.verified_live)
        self.assertFalse(BinanceBroker.verified_live)

    def test_mt5_fails_loudly_off_windows(self):
        from darwin.platforms import MT5Broker
        try:
            import MetaTrader5  # noqa: F401
            self.skipTest("MetaTrader5 present : ce test vise les autres systemes")
        except ImportError:
            pass
        with self.assertRaises(PlatformUnavailable) as caught:
            MT5Broker()
        self.assertIn("Windows", str(caught.exception))

    def test_paper_broker_is_the_reference_implementation(self):
        """Un adaptateur reel qui se comporte autrement a un bug."""
        self.assertTrue(PaperBroker.can_trade)
        self.assertTrue(issubclass(PaperBroker, Broker))

    def test_binance_quantity_formatting_avoids_scientific_notation(self):
        """Binance refuse `1e-05` la ou `0.00001` passe."""
        from darwin.platforms import BinanceBroker
        formatted = BinanceBroker._format_quantity(0.00001, 0.00001)
        self.assertNotIn("e", formatted.lower())
        self.assertEqual(float(formatted), 0.00001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
