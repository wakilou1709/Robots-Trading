"""
L'execution en direct suit la strategie : sens, sorties, stops.

Et le reconciliateur raisonne en exposition signee -- l'ancien calcul en
valeur absolue renforcait une position vendeuse au lieu de la reduire.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from darwin.broker import (AccountSnapshot, ExecutionEngine, ExecutionGuards,
                           OrderSide, PaperBroker, Position, Reconciler)
from darwin.contracts import (Allocation, AllocationSlice, EventType, Genome,
                              MarketRegime, RegimeReading)
from darwin.journal import Journal
from darwin.live_signals import (LiveStance, protection_for, signed_targets,
                                 stance_of, without_late_entries)
from darwin.trade import monitored_plan

READING = RegimeReading(MarketRegime.CALM_RANGE, 0.8, 0.09, 0.4, 0.6, 0.2)


def plan(*parts):
    slices = [AllocationSlice(sid, sym, frac) for sid, sym, frac in parts]
    return Allocation(regime=READING, slices=slices,
                      cash_fraction=1.0 - sum(s.fraction for s in slices))


def bars(n=400, start=0.60):
    rng = np.random.default_rng(3)
    close = start + np.cumsum(rng.normal(0, 0.0004, n))
    index = pd.date_range("2026-09-01", periods=n, freq="h")
    return pd.DataFrame({"open": close, "high": close + 0.0006,
                         "low": close - 0.0006, "close": close,
                         "spread": 10, "tick_volume": 100}, index=index)


def signals_with(df, at, direction):
    s = pd.DataFrame({"direction": 1, "quality": 0.0, "regime": 1}, index=df.index)
    s.iloc[at, s.columns.get_loc("direction")] = direction
    s.iloc[at, s.columns.get_loc("quality")] = 95.0
    return s


class TestReplayStance(unittest.TestCase):
    """Le moteur de l'arene, rejoue, dit ce que la strategie tient maintenant."""

    def test_a_signal_on_the_last_bar_opens_with_stop_and_target(self):
        df = bars()
        stance = stance_of(Genome.from_config_defaults(), "S", "NZDUSD",
                           df, signals_with(df, len(df) - 1, 0))      # 0 = vente
        self.assertEqual(stance.direction, -1)
        self.assertGreater(stance.stop_loss, stance.entry_price)       # stop au-dessus
        self.assertLess(stance.take_profit, stance.entry_price)
        self.assertEqual(stance.entry_time, df.index[-1])

    def test_a_position_past_its_holding_limit_is_closed(self):
        df = bars()
        stance = stance_of(Genome.from_config_defaults(), "S", "NZDUSD",
                           df, signals_with(df, 50, 2))               # vieux de 350 barres
        self.assertEqual(stance.direction, 0)
        self.assertTrue(stance.last_exit)

    def test_no_signal_means_flat(self):
        df = bars()
        empty = pd.DataFrame({"direction": 1, "quality": 0.0, "regime": 1}, index=df.index)
        self.assertEqual(stance_of(Genome.from_config_defaults(), "S", "NZDUSD",
                                   df, empty).direction, 0)


class TestSignedTargets(unittest.TestCase):

    def test_the_strategy_sets_the_side_the_brain_the_size(self):
        p = plan(("A", "NZDUSD", 0.02))
        stances = {"A": LiveStance("A", -1, size_ratio=0.5)}
        self.assertAlmostEqual(signed_targets(p, stances)["NZDUSD"], -0.01)

    def test_flat_strategy_means_zero(self):
        p = plan(("A", "NZDUSD", 0.02))
        self.assertEqual(signed_targets(p, {"A": LiveStance("A", 0)})["NZDUSD"], 0.0)

    def test_unknown_stance_means_zero(self):
        self.assertEqual(signed_targets(plan(("A", "NZDUSD", 0.02)), {})["NZDUSD"], 0.0)

    def test_no_short_on_a_cash_account(self):
        p = plan(("A", "BTCUSDT", 0.02))
        out = signed_targets(p, {"A": LiveStance("A", -1)}, can_short=False)
        self.assertEqual(out["BTCUSDT"], 0.0)

    def test_protection_comes_from_the_strategy_in_the_net_direction(self):
        p = plan(("A", "NZDUSD", 0.02))
        stances = {"A": LiveStance("A", 1, stop_loss=0.53, take_profit=0.55)}
        self.assertEqual(protection_for(p, stances, signed_targets(p, stances)),
                         {"NZDUSD": (0.53, 0.55)})


class TestLateEntries(unittest.TestCase):

    def _stance(self, hours_ago):
        now = pd.Timestamp("2026-12-08 10:00")
        return {"A": LiveStance("A", 1, entry_time=now - pd.Timedelta(hours=hours_ago),
                                as_of=now)}

    def test_a_fresh_entry_is_followed(self):
        out = without_late_entries(self._stance(1), AccountSnapshot(100_000.0), "NZDUSD", "H1")
        self.assertEqual(out["A"].direction, 1)

    def test_an_old_entry_is_not_joined_midway(self):
        out = without_late_entries(self._stance(30), AccountSnapshot(100_000.0), "NZDUSD", "H1")
        self.assertEqual(out["A"].direction, 0)

    def test_an_old_entry_already_held_is_kept(self):
        held = AccountSnapshot(100_000.0, positions=[
            Position("NZDUSD", OrderSide.BUY, 1000.0, 0.54, 0.54)])
        out = without_late_entries(self._stance(30), held, "NZDUSD", "H1")
        self.assertEqual(out["A"].direction, 1)


class TestSignedReconciliation(unittest.TestCase):

    def setUp(self):
        self.broker = PaperBroker(100_000.0, prices={"NZDUSD": 0.5})
        self.reconciler = Reconciler(ExecutionGuards())

    def _orders(self, target):
        account = self.broker.read_account()
        return self.reconciler.plan_orders(plan(("A", "NZDUSD", abs(target) or 0.01)),
                                           account, self.broker, {"NZDUSD": target})

    def _hold(self, side, quantity):
        self.broker.positions["NZDUSD"] = Position("NZDUSD", side, quantity, 0.5, 0.5)

    def test_opening_a_short(self):
        [order] = self._orders(-0.02)
        self.assertIs(order.side, OrderSide.SELL)
        self.assertAlmostEqual(order.quantity, 4000.0)

    def test_reducing_a_short_is_a_buy(self):
        self._hold(OrderSide.SELL, 4000.0)                 # -2 %
        [order] = self._orders(-0.01)
        self.assertIs(order.side, OrderSide.BUY)
        self.assertAlmostEqual(order.quantity, 2000.0)

    def test_flipping_long_to_short_is_one_sale(self):
        self._hold(OrderSide.BUY, 2000.0)                  # +1 %
        [order] = self._orders(-0.01)
        self.assertIs(order.side, OrderSide.SELL)
        self.assertAlmostEqual(order.quantity, 4000.0)
        self.assertEqual(order.reason, "retournement")

    def test_flat_closes_exactly_even_below_the_minimum(self):
        self._hold(OrderSide.BUY, 300.0)                   # 0,15 % < seuil de 0,5 %
        [order] = self._orders(0.0)
        self.assertIs(order.side, OrderSide.SELL)
        self.assertAlmostEqual(order.quantity, 300.0)

    def test_a_flip_counts_against_the_exposure_cap(self):
        self._hold(OrderSide.BUY, 2000.0)
        engine = ExecutionEngine(self.broker, ExecutionGuards(dry_run=False,
                                                              max_total_exposure=0.02))
        [result] = engine.apply(plan(("A", "NZDUSD", 0.01)), targets={"NZDUSD": -0.01})
        self.assertFalse(result.executed)                  # 1 % + 2 % > 2 %

    def test_closing_a_short_is_always_allowed(self):
        self._hold(OrderSide.SELL, 4000.0)
        engine = ExecutionEngine(self.broker, ExecutionGuards(dry_run=False,
                                                              max_total_exposure=0.0))
        [result] = engine.apply(plan(("A", "NZDUSD", 0.01)), targets={"NZDUSD": 0.0})
        self.assertTrue(result.executed)
        self.assertNotIn("NZDUSD", self.broker.positions)


class CrossedBroker(PaperBroker):
    def set_protection(self, symbol, stop_loss, take_profit):
        return "franchi"


class TestProtection(unittest.TestCase):

    def test_nothing_is_touched_unarmed(self):
        engine = ExecutionEngine(PaperBroker(), ExecutionGuards())
        self.assertEqual(engine.protect({"NZDUSD": (0.5, 0.6)}), {"NZDUSD": "a blanc"})

    def test_a_crossed_stop_closes_the_position(self):
        broker = CrossedBroker(100_000.0, prices={"NZDUSD": 0.5})
        broker.positions["NZDUSD"] = Position("NZDUSD", OrderSide.BUY, 1000.0, 0.5, 0.5)
        engine = ExecutionEngine(broker, ExecutionGuards(dry_run=False))
        self.assertEqual(engine.protect({"NZDUSD": (0.51, 0.6)})["NZDUSD"], "franchi, solde")
        self.assertNotIn("NZDUSD", broker.positions)


class TestMonitoredPlan(unittest.TestCase):

    def test_a_flat_strategy_is_watched_as_zero(self):
        watched = monitored_plan(plan(("A", "NZDUSD", 0.01)), {"NZDUSD": 0.0})
        self.assertEqual(watched.slices[0].fraction, 0.0)
        self.assertEqual(watched.slices[0].symbol, "NZDUSD")     # symbole toujours connu

    def test_a_short_is_watched_by_its_size(self):
        watched = monitored_plan(plan(("A", "NZDUSD", 0.01)), {"NZDUSD": -0.01})
        self.assertAlmostEqual(watched.slices[0].fraction, 0.01)


class TestDriftReadsOnlyFinishedEvolutionCycles(unittest.TestCase):

    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "j.jsonl"

    def _cycle(self, kind, finish=True):
        j = Journal(self.path)
        j.cycle_started("x", kind=kind)
        if finish:
            j.cycle_finished()
        return j

    def test_the_cycle_in_progress_is_not_read_as_truncated(self):
        from darwin.drift_detector import DriftDetector
        self._cycle("evolution")
        current = self._cycle("evolution", finish=False)
        report = DriftDetector().scan(current)
        self.assertEqual(report.cycles_scanned, 1)          # l'ancien, pas le courant
        self.assertFalse(report.changes_anything)

    def test_execution_cycles_are_ignored(self):
        from darwin.drift_detector import DriftDetector
        for _ in range(5):
            self._cycle("execution")
        current = self._cycle("execution", finish=False)
        report = DriftDetector().scan(current)
        self.assertEqual(report.cycles_scanned, 0)
        self.assertFalse(report.changes_anything)
        self.assertEqual(Journal(self.path).cycle_kind(current.cycle_id), "execution")


if __name__ == "__main__":
    unittest.main()
