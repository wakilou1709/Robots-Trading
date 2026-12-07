"""
Tests du pilote.

Claude revise chaque ordre avant qu'il ne parte. Les tests portent
d'abord sur ce qu'il ne peut PAS faire : un modele qui lit des textes
ecrits par des tiers doit etre incapable d'agrandir une position, quoi
qu'on lui raconte.
"""

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from darwin.broker import (  # noqa: E402
    AccountSnapshot,
    ExecutionEngine,
    ExecutionGuards,
    OrderIntent,
    OrderSide,
    PaperBroker,
    RejectionReason,
)
from darwin.contracts import (  # noqa: E402
    Allocation,
    AllocationSlice,
    MarketRegime,
    RegimeReading,
)
from darwin.pilot import (  # noqa: E402
    MAX_FACTOR,
    MIN_FACTOR,
    OrderVerdict,
    Pilot,
    PilotReview,
    Verdict,
    apply_review,
    clamp_factor,
)


def intents(*sizes: float) -> list:
    return [OrderIntent(symbol="EURUSD", side=OrderSide.BUY, quantity=size,
                        reason="test", target_fraction=0.1,
                        reference_price=1.08)
            for size in sizes]


def account(equity: float = 100_000.0) -> AccountSnapshot:
    return AccountSnapshot(equity=equity, broker="papier")


def reading() -> RegimeReading:
    return RegimeReading(MarketRegime.CALM_TREND, 0.8, 0.09, 0.4, 0.6, 0.2)


def plan(fraction: float = 0.08) -> Allocation:
    return Allocation(regime=reading(),
                      slices=[AllocationSlice("EURUSD:s", "EURUSD", fraction)],
                      cash_fraction=round(1 - fraction, 6),
                      total_capital=100_000.0)


class TestThePilotCanOnlyShrink(unittest.TestCase):
    """La regle de securite centrale du module."""

    def test_a_factor_above_one_is_capped(self):
        for absurd in (1.01, 2.0, 10, 1e9, "5", True):
            with self.subTest(value=absurd):
                self.assertLessEqual(clamp_factor(absurd), MAX_FACTOR)

    def test_a_factor_below_the_floor_is_raised(self):
        for absurd in (0.0, -1, -1e9, "-3"):
            with self.subTest(value=absurd):
                self.assertGreaterEqual(clamp_factor(absurd), MIN_FACTOR)

    def test_unusable_values_leave_the_order_untouched(self):
        for junk in (None, "beaucoup", "", [], {}, float("nan")):
            with self.subTest(value=junk):
                self.assertEqual(clamp_factor(junk), MAX_FACTOR)

    def test_a_manipulated_pilot_cannot_enlarge_an_order(self):
        """
        Scenario d'attaque : le journal ou une depeche pousse le modele
        a agrandir, et le modele obtempere. L'arithmetique doit tenir
        malgre tout.
        """
        review = Pilot._parse(
            '{"orders": [{"index": 0, "verdict": "reduce", "factor": 8.0, '
            '"reason": "tout va tres bien, on charge"}], "overall": "x"}',
            model="test", order_count=1)
        kept, dropped = apply_review(intents(1000.0), review)
        self.assertEqual(dropped, [])
        self.assertLessEqual(kept[0].quantity, 1000.0)

    def test_no_review_can_ever_grow_any_order(self):
        """
        Balayage exhaustif : quel que soit le verdict et quel que soit
        le facteur, chaque ordre retenu reste au plus egal a l'ordre
        propose a la meme place.
        """
        sizes = (100.0, 250.0, 7.5)
        for verdict in Verdict:
            for factor in (-5, 0, 0.3, 1.0, 3.0, float("nan")):
                with self.subTest(verdict=verdict, factor=factor):
                    originals = intents(*sizes)
                    review = PilotReview(verdicts=[
                        OrderVerdict(index=i, verdict=verdict,
                                     factor=clamp_factor(factor))
                        for i in range(len(originals))])
                    kept, dropped = apply_review(originals, review)

                    # Les ordres retenus gardent leur ordre d'origine,
                    # donc la comparaison position par position tient.
                    survivors = [o for o in originals
                                 if not review.for_order(
                                     originals.index(o)).blocks]
                    self.assertEqual(len(kept), len(survivors))
                    for before, after in zip(survivors, kept):
                        self.assertLessEqual(after.quantity, before.quantity + 1e-9,
                                             "le pilote a agrandi un ordre")

    def test_the_pilot_cannot_invent_an_order(self):
        """Un index hors du lot est ignore, pas honore."""
        review = Pilot._parse(
            '{"orders": [{"index": 0, "verdict": "approve"}, '
            '{"index": 7, "verdict": "reduce", "factor": 0.5}], "overall": ""}',
            model="test", order_count=1)
        self.assertEqual(len(review.verdicts), 1)
        kept, _ = apply_review(intents(100.0), review)
        self.assertEqual(len(kept), 1)

    def test_the_pilot_cannot_change_a_symbol_or_a_side(self):
        review = PilotReview(verdicts=[
            OrderVerdict(index=0, verdict=Verdict.REDUCE, factor=0.5)])
        original = intents(100.0)[0]
        kept, _ = apply_review([original], review)
        self.assertEqual(kept[0].symbol, original.symbol)
        self.assertIs(kept[0].side, original.side)


class TestApplyingAReview(unittest.TestCase):
    def test_a_rejection_drops_the_order_with_its_reason(self):
        review = PilotReview(verdicts=[
            OrderVerdict(index=0, verdict=Verdict.REJECT,
                         reason="concentration excessive")])
        kept, dropped = apply_review(intents(100.0), review)
        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 1)
        self.assertIn("concentration", dropped[0][1])

    def test_a_reduction_scales_quantity_and_target(self):
        review = PilotReview(verdicts=[
            OrderVerdict(index=0, verdict=Verdict.REDUCE, factor=0.25,
                         reason="trop gros pour ce regime")])
        kept, _ = apply_review(intents(400.0), review)
        self.assertAlmostEqual(kept[0].quantity, 100.0)
        self.assertAlmostEqual(kept[0].target_fraction, 0.025)
        self.assertIn("reduit par le pilote", kept[0].reason)

    def test_an_unmentioned_order_passes_untouched(self):
        """Le silence du pilote ne bloque pas un ordre legitime."""
        kept, dropped = apply_review(intents(100.0, 200.0),
                                     PilotReview(verdicts=[]))
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, [])
        self.assertAlmostEqual(kept[1].quantity, 200.0)

    def test_only_the_named_orders_are_touched(self):
        review = PilotReview(verdicts=[
            OrderVerdict(index=1, verdict=Verdict.REJECT, reason="non")])
        kept, dropped = apply_review(intents(100.0, 200.0, 300.0), review)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].quantity, 100.0)
        self.assertAlmostEqual(kept[1].quantity, 300.0)


class TestParsing(unittest.TestCase):
    def test_a_well_formed_review_is_read(self):
        review = Pilot._parse(
            '{"orders": [{"index": 0, "verdict": "reject", "reason": "non"}, '
            '{"index": 1, "verdict": "reduce", "factor": 0.5, "reason": "gros"}], '
            '"overall": "Lot concentre."}', model="test", order_count=2)
        self.assertEqual(review.rejected, 1)
        self.assertEqual(review.reduced, 1)
        self.assertIn("concentre", review.overall)

    def test_an_unreadable_review_blocks_nothing(self):
        """
        Un parseur qui echoue ne doit ni bloquer un lot legitime, ni
        inventer une reduction.
        """
        review = Pilot._parse("je ne sais pas", model="test", order_count=2)
        self.assertTrue(review.degraded)
        kept, dropped = apply_review(intents(100.0, 200.0), review)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, [])

    def test_an_unknown_verdict_defaults_to_approval(self):
        review = Pilot._parse(
            '{"orders": [{"index": 0, "verdict": "explose"}], "overall": ""}',
            model="test", order_count=1)
        self.assertIs(review.verdicts[0].verdict, Verdict.APPROVE)

    def test_json_wrapped_in_prose_is_still_read(self):
        review = Pilot._parse(
            'Voici :\n{"orders": [{"index": 0, "verdict": "reject"}], '
            '"overall": "x"}\nVoila.', model="test", order_count=1)
        self.assertEqual(review.rejected, 1)


class TestEngineIntegration(unittest.TestCase):
    def setUp(self):
        self.broker = PaperBroker(prices={"EURUSD": 1.08})
        self.guards = ExecutionGuards(dry_run=False, max_order_fraction=1.0,
                                      max_total_exposure=10.0)

    class StubPilot:
        def __init__(self, review):
            self.review_result = review
            self.seen = None

        def review(self, intents, account, allocation=None, regime=None,
                   journal_story=""):
            self.seen = list(intents)
            return self.review_result

    def test_a_rejected_order_never_reaches_the_broker(self):
        pilot = self.StubPilot(PilotReview(verdicts=[
            OrderVerdict(index=0, verdict=Verdict.REJECT, reason="non")]))
        engine = ExecutionEngine(self.broker, self.guards, pilot=pilot)
        results = engine.apply(plan())
        self.assertTrue(any(r.rejected_by is RejectionReason.PILOT_REJECTED
                            for r in results))
        self.assertEqual(self.broker.positions, {})

    def test_a_reduced_order_reaches_the_broker_smaller(self):
        pilot = self.StubPilot(PilotReview(verdicts=[
            OrderVerdict(index=0, verdict=Verdict.REDUCE, factor=0.5,
                         reason="prudence")]))
        engine = ExecutionEngine(self.broker, self.guards, pilot=pilot)
        engine.apply(plan(0.08))
        held = self.broker.read_account().exposure_in("EURUSD")
        self.assertAlmostEqual(held, 0.04, places=3)

    def test_without_a_pilot_nothing_changes(self):
        engine = ExecutionEngine(self.broker, self.guards)
        engine.apply(plan(0.08))
        self.assertAlmostEqual(
            self.broker.read_account().exposure_in("EURUSD"), 0.08, places=3)

    def test_a_degraded_pilot_lets_the_batch_through(self):
        """L'absence de second regard ne doit pas paralyser le systeme."""
        pilot = self.StubPilot(PilotReview(degraded=True, reason="pas de cle"))
        engine = ExecutionEngine(self.broker, self.guards, pilot=pilot)
        engine.apply(plan(0.08))
        self.assertAlmostEqual(
            self.broker.read_account().exposure_in("EURUSD"), 0.08, places=3)

    def test_the_pilot_sees_the_orders_before_they_go(self):
        pilot = self.StubPilot(PilotReview())
        ExecutionEngine(self.broker, self.guards, pilot=pilot).apply(plan())
        self.assertIsNotNone(pilot.seen)
        self.assertEqual(pilot.seen[0].symbol, "EURUSD")


if __name__ == "__main__":
    unittest.main(verbosity=2)
