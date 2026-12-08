"""
Les decisions d'armement de darwin.trade.

Le principe teste partout : chaque condition ne peut que DESARMER.
"""

import unittest
from types import SimpleNamespace

from darwin.contracts import Allocation, AllocationSlice, MarketRegime, RegimeReading
from darwin.trade import account_is_real, decide_arming, remap_symbol, scale_plan


class TestArming(unittest.TestCase):

    def test_nothing_is_sent_by_default(self):
        self.assertFalse(decide_arming(False, False, False, 0.5).armed)

    def test_demo_with_fresh_data_arms(self):
        self.assertTrue(decide_arming(True, False, False, 0.5).armed)

    def test_real_account_needs_the_second_flag(self):
        self.assertFalse(decide_arming(True, True, False, 0.5).armed)
        self.assertTrue(decide_arming(True, True, True, 0.5).armed)

    def test_the_real_flag_alone_arms_nothing(self):
        self.assertFalse(decide_arming(False, True, True, 0.5).armed)

    def test_stale_data_disarms_even_with_every_flag(self):
        decision = decide_arming(True, True, True, 300.0)
        self.assertFalse(decision.armed)
        self.assertTrue(any("vieilles" in r for r in decision.reasons))

    def test_unknown_data_age_disarms(self):
        self.assertFalse(decide_arming(True, False, False, None).armed)

    def test_every_reason_is_reported(self):
        decision = decide_arming(True, True, False, 300.0)
        self.assertEqual(len(decision.reasons), 2)


class TestAccountIsReal(unittest.TestCase):

    def test_paper_is_not_real(self):
        self.assertFalse(account_is_real(SimpleNamespace(name="paper")))

    def test_mt5_demo_flag_is_read(self):
        self.assertFalse(account_is_real(SimpleNamespace(name="mt5", is_demo=True)))
        self.assertTrue(account_is_real(SimpleNamespace(name="mt5", is_demo=False)))

    def test_binance_testnet_flag_is_read(self):
        self.assertFalse(account_is_real(SimpleNamespace(name="binance", testnet=True)))
        self.assertTrue(account_is_real(SimpleNamespace(name="binance", testnet=False)))

    def test_unknown_platform_is_assumed_real(self):
        self.assertTrue(account_is_real(SimpleNamespace(name="autre")))


class TestPaperOnDemo(unittest.TestCase):

    def _records(self):
        import random
        from darwin.contracts import Genome, LifecycleStage, StrategyRecord
        rng = random.Random(1)
        return [StrategyRecord(Genome.random(rng), "NZDUSD", stage=s)
                for s in (LifecycleStage.PAPER, LifecycleStage.CANDIDATE,
                          LifecycleStage.LIVE)]

    def test_paper_trades_on_demo(self):
        from darwin.contracts import LifecycleStage
        from darwin.trade import paper_as_live_on_demo
        out = paper_as_live_on_demo(self._records(), account_real=False)
        self.assertEqual([r.stage for r in out],
                         [LifecycleStage.LIVE, LifecycleStage.CANDIDATE, LifecycleStage.LIVE])

    def test_never_on_a_real_account(self):
        from darwin.contracts import LifecycleStage
        from darwin.trade import paper_as_live_on_demo
        out = paper_as_live_on_demo(self._records(), account_real=True)
        self.assertIs(out[0].stage, LifecycleStage.PAPER)

    def test_the_stored_population_is_not_promoted(self):
        from darwin.contracts import LifecycleStage
        from darwin.trade import paper_as_live_on_demo
        records = self._records()
        paper_as_live_on_demo(records, account_real=False)
        self.assertIs(records[0].stage, LifecycleStage.PAPER)


class TestRemapSymbol(unittest.TestCase):

    def _plan(self):
        reading = RegimeReading(MarketRegime.CALM_TREND, 0.8, 0.09, 0.4, 0.6, 0.2)
        return Allocation(regime=reading, cash_fraction=0.98, slices=[
            AllocationSlice("s1", "EURUSD", 0.02)])

    def test_broker_suffix_is_applied(self):
        plan = remap_symbol(self._plan(), "EURUSD", "EURUSD.m")
        self.assertEqual(plan.slices[0].symbol, "EURUSD.m")
        self.assertEqual(plan.slices[0].fraction, 0.02)

    def test_scale_reduces_and_keeps_the_plan_coherent(self):
        plan = scale_plan(self._plan(), 0.5)
        self.assertAlmostEqual(plan.slices[0].fraction, 0.01)
        self.assertAlmostEqual(plan.cash_fraction, 0.99)
        self.assertEqual(plan.check(), [])

    def test_scale_can_never_enlarge(self):
        plan = scale_plan(self._plan(), 40.0)
        self.assertAlmostEqual(plan.slices[0].fraction, 0.02)

    def test_original_plan_is_untouched(self):
        original = self._plan()
        remap_symbol(original, "EURUSD", "EURUSD.m")
        self.assertEqual(original.slices[0].symbol, "EURUSD")


if __name__ == "__main__":
    unittest.main()
