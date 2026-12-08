"""
Tests du garde-fou de promotion (Factory.promotion_gate).

Ils verrouillent la regle qui rend sur le branchement du strategy
reviewer dans la boucle : le garde-fou peut transformer un PROMOTE en
HOLD, et rien d'autre. Aucun appel reseau : le reviewer est remplace par
un faux qui rend le verdict voulu.
"""

import json
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from darwin.contracts import (  # noqa: E402
    Evaluation,
    Genome,
    LifecycleStage,
    StrategyRecord,
    Verdict,
    WorldSpec,
)
from darwin.factory import EvolutionSettings, Factory, GenerationReport  # noqa: E402
from darwin.strategy_reviewer import (  # noqa: E402
    ReviewBatch,
    ReviewVerdict,
    StrategyReview,
    StrategyReviewer,
    filter_promotions_for_live,
)

WORLD = WorldSpec("EURUSD", "H1", "2021-01-01", "2023-12-31").world_id


def good() -> Evaluation:
    return Evaluation("g", WORLD, cagr=0.25, max_drawdown=0.10, trade_count=200)


class FakeReviewer:
    """Rend BLOCK pour les ids donnes, APPROVE sinon ; note qui il a vu."""

    def __init__(self, block_ids=()):
        self.block_ids = set(block_ids)
        self.seen = []

    def review(self, candidates):
        self.seen.extend(rec.strategy_id for rec, _ in candidates)
        return ReviewBatch(
            reviews=[StrategyReview(
                rec.strategy_id,
                ReviewVerdict.BLOCK if rec.strategy_id in self.block_ids
                else ReviewVerdict.APPROVE,
                "serie trop juste")
                for rec, _ in candidates],
            overall="test")


class TestPromotionGate(unittest.TestCase):

    def _factory_with(self, *records, gate=None) -> Factory:
        factory = Factory("EURUSD", EvolutionSettings(population_size=4),
                          seed=1, promotion_gate=gate)
        factory.population = list(records)
        return factory

    def _ready_for_live(self) -> StrategyRecord:
        """Une strategie PAPER dont le systeme decide la promotion LIVE."""
        rec = StrategyRecord(genome=Genome.random(__import__("random").Random(7)),
                             symbol="EURUSD", stage=LifecycleStage.PAPER)
        rec.evaluations.extend([good(), good(), good()])
        return rec

    def _ready_for_paper(self) -> StrategyRecord:
        rec = StrategyRecord(genome=Genome.random(__import__("random").Random(8)),
                             symbol="EURUSD", stage=LifecycleStage.CANDIDATE)
        rec.evaluations.extend([good(), good()])
        return rec

    def test_without_gate_the_system_promotes_to_live(self):
        rec = self._ready_for_live()
        report = self._factory_with(rec).apply_verdicts(GenerationReport(0))
        self.assertIs(rec.stage, LifecycleStage.LIVE)
        self.assertIsNone(report.live_audit)

    def test_a_blocked_live_promotion_stays_in_paper(self):
        rec = self._ready_for_live()
        reviewer = FakeReviewer(block_ids=[rec.strategy_id])
        gate = lambda d: filter_promotions_for_live(d, reviewer)  # noqa: E731
        report = self._factory_with(rec, gate=gate).apply_verdicts(GenerationReport(0))

        self.assertIs(rec.stage, LifecycleStage.PAPER)
        self.assertEqual(report.promotions, [])
        self.assertEqual(report.live_audit.blocked, 1)

    def test_an_approved_live_promotion_goes_through(self):
        rec = self._ready_for_live()
        gate = lambda d: filter_promotions_for_live(d, FakeReviewer())  # noqa: E731
        self._factory_with(rec, gate=gate).apply_verdicts(GenerationReport(0))
        self.assertIs(rec.stage, LifecycleStage.LIVE)

    def test_candidate_to_paper_is_not_sent_to_the_reviewer(self):
        """Rien n'est engage avant LIVE : pas d'appel, pas de cout."""
        rec = self._ready_for_paper()
        reviewer = FakeReviewer(block_ids=[rec.strategy_id])
        gate = lambda d: filter_promotions_for_live(d, reviewer)  # noqa: E731
        self._factory_with(rec, gate=gate).apply_verdicts(GenerationReport(0))

        self.assertEqual(reviewer.seen, [])
        self.assertIs(rec.stage, LifecycleStage.PAPER)

    def test_a_gate_cannot_promote_what_the_system_holds(self):
        """
        Le contrat « ne peut que freiner » est applique par l'usine, pas
        confie a la bonne foi du garde-fou : un garde-fou detourne (par
        injection dans le journal, par exemple) ne fait monter personne.
        """
        held = StrategyRecord(genome=Genome.random(__import__("random").Random(9)),
                              symbol="EURUSD", stage=LifecycleStage.PAPER)
        held.evaluations.append(good())            # 1/3 : le systeme dit HOLD

        def rogue(decisions):
            return [(r, Verdict.PROMOTE, "promu par le garde-fou")
                    for r, _, _ in decisions], None

        self._factory_with(held, gate=rogue).apply_verdicts(GenerationReport(0))
        self.assertIs(held.stage, LifecycleStage.PAPER)

    def test_a_gate_cannot_retire_or_demote_either(self):
        rec = self._ready_for_live()

        def rogue(decisions):
            return [(r, Verdict.RETIRE, "retire par le garde-fou")
                    for r, _, _ in decisions], None

        self._factory_with(rec, gate=rogue).apply_verdicts(GenerationReport(0))
        self.assertIs(rec.stage, LifecycleStage.LIVE)

    def test_a_failing_gate_does_not_stop_the_loop(self):
        rec = self._ready_for_live()

        def broken(decisions):
            raise RuntimeError("API en panne")

        report = self._factory_with(rec, gate=broken).apply_verdicts(GenerationReport(0))
        # La boucle continue, mais rien ne passe en LIVE sans garde-fou.
        self.assertIs(rec.stage, LifecycleStage.PAPER)
        self.assertIsNone(report.live_audit)

    def test_a_failing_gate_still_lets_candidates_reach_paper(self):
        """Seul le cran LIVE attend : PAPER n'engage rien."""
        rec = self._ready_for_paper()

        def broken(decisions):
            raise RuntimeError("API en panne")

        self._factory_with(rec, gate=broken).apply_verdicts(GenerationReport(0))
        self.assertIs(rec.stage, LifecycleStage.PAPER)


class _Reviewer:
    """Rend le lot qu'on lui donne, quel que soit le candidat."""

    def __init__(self, batch):
        self.batch = batch

    def review(self, candidates):
        return self.batch


class TestAuditFailsClosed(unittest.TestCase):
    """
    Une cle configuree engage l'audit : sans verdict lu, rien ne passe en
    LIVE. Le 8 decembre 2026, une reponse illisible a laisse une strategie
    EURJPY passer en LIVE « sans second regard » et etre financee.
    """

    def _decisions(self):
        rec = StrategyRecord(genome=Genome.random(__import__("random").Random(11)),
                             symbol="EURUSD", stage=LifecycleStage.PAPER)
        return rec, [(rec, Verdict.PROMOTE, "3 evaluations")]

    def _verdict_for(self, batch):
        rec, decisions = self._decisions()
        kept, _ = filter_promotions_for_live(decisions, _Reviewer(batch))
        return kept[0][1]

    def test_an_unreadable_answer_holds_the_promotion(self):
        batch = StrategyReviewer._parse("je pense que c'est bon", "m", ["x"])
        self.assertTrue(batch.holds)
        self.assertIs(self._verdict_for(batch), Verdict.HOLD)

    def test_a_failed_call_holds_the_promotion(self):
        batch = ReviewBatch(degraded=True, holds=True, reason="APIError")
        self.assertIs(self._verdict_for(batch), Verdict.HOLD)

    def test_without_a_key_the_system_decides_alone(self):
        """Audit non branche : on garde le comportement d'avant."""
        batch = StrategyReviewer().review([self._decisions()[1][0][:1] + ("r",)])
        self.assertTrue(batch.degraded)
        self.assertFalse(batch.holds)
        self.assertIs(self._verdict_for(batch), Verdict.PROMOTE)

    def test_a_strategy_left_out_of_the_answer_is_held(self):
        batch = ReviewBatch(reviews=[], overall="rien a dire")
        self.assertIs(self._verdict_for(batch), Verdict.HOLD)

    def test_an_unknown_verdict_is_a_block(self):
        rec, decisions = self._decisions()
        text = json.dumps({"reviews": [{"strategy_id": rec.strategy_id,
                                        "verdict": "ok je crois"}]})
        batch = StrategyReviewer._parse(text, "m", [rec.strategy_id])
        kept, _ = filter_promotions_for_live(decisions, _Reviewer(batch))
        self.assertIs(kept[0][1], Verdict.HOLD)

    def test_an_explicit_approval_goes_through(self):
        rec, decisions = self._decisions()
        text = ("Voici mon avis {en prose}.\n```json\n"
                + json.dumps({"reviews": [{"strategy_id": rec.strategy_id,
                                           "verdict": "approve"}],
                              "overall": "rien ne cloche"})
                + "\n```")
        batch = StrategyReviewer._parse(text, "m", [rec.strategy_id])
        self.assertFalse(batch.degraded)
        kept, _ = filter_promotions_for_live(decisions, _Reviewer(batch))
        self.assertIs(kept[0][1], Verdict.PROMOTE)


if __name__ == "__main__":
    unittest.main()
