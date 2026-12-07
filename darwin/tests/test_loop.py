"""
Tests de l'usine, du cerveau et du journal.

Ils verrouillent les regles qui font tenir la boucle, et en particulier
les quatre defauts trouves en faisant tourner le premier cycle reel :

  - le temoin disparaissait de la population des qu'il etait mauvais ;
  - toutes les generations rejugeaient dans le meme monde, ce qui
    rendait l'echelle de promotion decorative ;
  - « preuves insuffisantes » s'affichait devant une strategie ruinee a
    3 635 trades ;
  - le stade de depart etait ecrit en dur dans le journal.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from darwin.arena import rolling_worlds  # noqa: E402
from darwin.brain import EXPOSURE_BUDGET, Brain, RiskPolicy  # noqa: E402
from darwin.contracts import (  # noqa: E402
    Evaluation,
    EventType,
    Genome,
    LifecycleStage,
    MarketRegime,
    RegimeReading,
    StrategyRecord,
    Verdict,
    WorldSpec,
)
from darwin.factory import EvolutionSettings, Factory  # noqa: E402
from darwin.journal import Journal  # noqa: E402

WORLD = WorldSpec("EURUSD", "H1", "2021-01-01", "2023-12-31").world_id


def good(trades: int = 200, cagr: float = 0.25, dd: float = 0.10, **kw) -> Evaluation:
    return Evaluation("g", WORLD, cagr=cagr, max_drawdown=dd, trade_count=trades, **kw)


def ruinous() -> Evaluation:
    return Evaluation("g", WORLD, cagr=-0.9, max_drawdown=0.99, trade_count=3635)


# ---------------------------------------------------------------------------
# Mondes successifs
# ---------------------------------------------------------------------------

class TestRollingWorlds(unittest.TestCase):
    BASE = WorldSpec("EURUSD", "H1", "2021-01-01", "2026-01-01")

    def test_each_generation_gets_its_own_period(self):
        """
        Le defaut central du premier cycle : l'arene est deterministe,
        donc rejuger un genome dans le meme monde rend le meme resultat.
        Exiger des evaluations credibles consecutives n'avait alors aucun
        sens. Des periodes distinctes rendent la serie significative.
        """
        worlds = rolling_worlds(self.BASE, 3)
        self.assertEqual(len(worlds), 3)
        self.assertEqual(len({w.world_id for w in worlds}), 3)

    def test_windows_are_chronological_and_contiguous(self):
        worlds = rolling_worlds(self.BASE, 4)
        for earlier, later in zip(worlds, worlds[1:]):
            self.assertLessEqual(earlier.start, later.start)
            self.assertEqual(earlier.end, later.start)

    def test_windows_stay_inside_the_requested_period(self):
        worlds = rolling_worlds(self.BASE, 5)
        self.assertEqual(worlds[0].start, self.BASE.start)
        self.assertLessEqual(worlds[-1].end, self.BASE.end)

    def test_a_single_world_is_the_whole_period(self):
        only = rolling_worlds(self.BASE, 1)[0]
        self.assertEqual((only.start, only.end), (self.BASE.start, self.BASE.end))

    def test_overlap_makes_windows_longer(self):
        plain = rolling_worlds(self.BASE, 4)
        overlapped = rolling_worlds(self.BASE, 4, overlap=0.5)
        span = lambda w: pd.Timestamp(w.end) - pd.Timestamp(w.start)  # noqa: E731
        self.assertGreater(span(overlapped[0]), span(plain[0]))

    def test_an_empty_period_is_refused(self):
        with self.assertRaises(ValueError):
            rolling_worlds(WorldSpec("EURUSD", "H1", "2024-01-01", "2023-01-01"), 2)


# ---------------------------------------------------------------------------
# L'usine
# ---------------------------------------------------------------------------

class TestFactory(unittest.TestCase):
    def setUp(self):
        self.factory = Factory("EURUSD", EvolutionSettings(population_size=8), seed=1)
        self.factory.seed_population()

    def _evals(self, maker) -> dict:
        return {r.genome.genome_id: maker(r) for r in self.factory.population}

    def test_seeded_population_contains_the_control(self):
        self.assertIsNotNone(self.factory.control)
        self.assertEqual(self.factory.control.label, Factory.CONTROL_LABEL)
        self.assertEqual(len(self.factory.population), 8)

    def test_control_survives_being_bad(self):
        """
        Le defaut qui effacait la reference : un simple DEMOTE depuis
        CANDIDATE menait a RETIRED, le temoin sortait de living() et
        disparaissait au repeuplement. « L'evolution bat-elle les
        reglages actuels » devenait alors sans reponse.
        """
        for _ in range(6):
            self.factory.advance(self._evals(
                lambda r: Evaluation(r.genome.genome_id, WORLD,
                                     cagr=-0.5, max_drawdown=0.2, trade_count=200)))
            self.assertIsNotNone(self.factory.control,
                                 "le temoin doit rester dans la population")
            self.assertIs(self.factory.control.stage, LifecycleStage.CANDIDATE)

    def test_control_never_reproduces(self):
        """Le temoin doit rester identique pour que la comparaison tienne."""
        before = dict(self.factory.control.genome.genes)
        for _ in range(4):
            self.factory.advance(self._evals(lambda r: good()))
        self.assertEqual(self.factory.control.genome.genes, before)

    def test_promotion_requires_a_streak_not_a_single_result(self):
        rec = StrategyRecord(genome=Genome.random(self.factory.rng), symbol="EURUSD")
        rec.evaluations.append(good())
        self.assertIs(self.factory.judge(rec)[0], Verdict.HOLD)
        rec.evaluations.append(good())
        self.assertIs(self.factory.judge(rec)[0], Verdict.PROMOTE)

    def test_a_single_ruinous_result_demotes_immediately(self):
        """On monte lentement, on descend vite."""
        rec = StrategyRecord(genome=Genome.random(self.factory.rng), symbol="EURUSD",
                             stage=LifecycleStage.PAPER)
        rec.evaluations.extend([good(), good(), ruinous()])
        verdict, reason = self.factory.judge(rec)
        self.assertIs(verdict, Verdict.RETIRE)
        self.assertIn("drawdown", reason)

    def test_a_streak_is_broken_by_one_bad_result(self):
        rec = StrategyRecord(genome=Genome.random(self.factory.rng), symbol="EURUSD")
        rec.evaluations.extend([good(), good(), good(trades=5)])
        self.assertIs(self.factory.judge(rec)[0], Verdict.HOLD)

    def test_ruin_is_not_reported_as_missing_evidence(self):
        """3 635 trades ne sont pas « pas assez de preuves »."""
        rec = StrategyRecord(genome=Genome.random(self.factory.rng), symbol="EURUSD")
        rec.evaluations.append(ruinous())
        _, reason = self.factory.judge(rec)
        self.assertIn("drawdown", reason)
        self.assertNotIn("trades seulement", reason)

    def test_a_weak_candidate_is_not_killed_on_its_first_bad_generation(self):
        """
        Sous CANDIDATE il n'y a pas de cran plus bas, seulement la mort.
        Retrograder une candidate la tuait donc avant qu'elle ait pu
        constituer la serie de deux evaluations que la promotion exige :
        plus personne ne montait jamais. En H4 sur 5 generations, 18 a 21
        genomes sur 24 etaient retires par generation, pour zero promotion.
        """
        self.assertIs(Factory._next_stage(LifecycleStage.CANDIDATE, Verdict.DEMOTE),
                      LifecycleStage.CANDIDATE)

    def test_paper_and_live_still_fall_immediately(self):
        """L'asymetrie « on descend vite » tient au-dessus de CANDIDATE."""
        self.assertIs(Factory._next_stage(LifecycleStage.LIVE, Verdict.DEMOTE),
                      LifecycleStage.PAPER)
        self.assertIs(Factory._next_stage(LifecycleStage.PAPER, Verdict.DEMOTE),
                      LifecycleStage.CANDIDATE)

    def test_a_candidate_is_retired_once_failures_accumulate(self):
        """
        Survivre a un mauvais tour, oui ; a une serie, non.

        Le retrait s'observe sur le rapport de generation, pas sur la
        population : une strategie retiree en sort au repeuplement.
        """
        factory = Factory("EURUSD", EvolutionSettings(population_size=4), seed=3)
        factory.seed_population()

        def losing(record):
            return Evaluation(record.genome.genome_id, WORLD,
                              cagr=-0.4, max_drawdown=0.2, trade_count=200)

        reports = []
        for _ in range(factory.settings.failures_before_retirement + 1):
            reports.append(factory.advance(
                {r.genome.genome_id: losing(r) for r in factory.population}))

        self.assertEqual(reports[0].retirements, [],
                         "un seul mauvais tour ne doit pas tuer une candidate")
        self.assertTrue(any(r.retirements for r in reports[1:]),
                        "des echecs repetes doivent finir par retirer")

    def test_promotion_climbs_one_rung_at_a_time(self):
        for stage, expected in ((LifecycleStage.CANDIDATE, LifecycleStage.PAPER),
                                (LifecycleStage.PAPER, LifecycleStage.LIVE),
                                (LifecycleStage.LIVE, LifecycleStage.LIVE)):
            self.assertIs(Factory._next_stage(stage, Verdict.PROMOTE), expected)

    def test_population_is_refilled_after_retirements(self):
        self.factory.advance(self._evals(lambda r: ruinous()))
        self.assertEqual(len(self.factory.living()),
                         self.factory.settings.population_size)

    def test_diversity_is_kept_above_the_floor(self):
        for _ in range(3):
            self.factory.advance(self._evals(lambda r: good()))
        self.assertGreater(self.factory.diversity(), 0.0)

    def test_report_states_plainly_when_evolution_added_nothing(self):
        report = self.factory.advance(self._evals(
            lambda r: good() if r.label == Factory.CONTROL_LABEL
            else Evaluation(r.genome.genome_id, WORLD, cagr=0.01,
                            max_drawdown=0.2, trade_count=200)))
        self.assertFalse(report.evolution_earned_its_keep)
        self.assertIn("n'a rien apporte", report.summary_fr())


# ---------------------------------------------------------------------------
# Le cerveau
# ---------------------------------------------------------------------------

class TestBrain(unittest.TestCase):
    def setUp(self):
        self.brain = Brain(RiskPolicy(), total_capital=100_000.0)

    def _reading(self, regime=MarketRegime.CALM_TREND, confidence=1.0) -> RegimeReading:
        return RegimeReading(regime, confidence, 0.08, 0.3, 0.7, 0.2)

    def _live(self, symbol="EURUSD", regime_return=0.2, trades=120,
              regime=MarketRegime.CALM_TREND) -> StrategyRecord:
        rec = StrategyRecord(genome=Genome.from_config_defaults(), symbol=symbol,
                             stage=LifecycleStage.LIVE)
        rec.evaluations.append(Evaluation(
            rec.genome.genome_id, WORLD, cagr=0.25, max_drawdown=0.1, trade_count=200,
            return_by_regime={regime.value: regime_return},
            trades_by_regime={regime.value: trades}))
        return rec

    def test_only_live_strategies_receive_real_capital(self):
        paper = self._live()
        paper.stage = LifecycleStage.PAPER
        plan = self.brain.allocate([paper], self._reading())
        self.assertEqual(plan.slices, [])
        self.assertEqual(plan.cash_fraction, 1.0)
        self.assertIn("Aucune strategie en production", plan.rationale)

    def test_doing_nothing_is_a_valid_plan(self):
        plan = self.brain.allocate([], self._reading())
        self.assertEqual(plan.check(), [])
        self.assertEqual(plan.cash_fraction, 1.0)

    def test_a_strategy_losing_in_this_regime_gets_nothing(self):
        plan = self.brain.allocate([self._live(regime_return=-0.1)], self._reading())
        self.assertEqual(plan.slices, [])
        self.assertIn("merite", plan.rationale)

    def test_regime_record_beats_overall_average(self):
        """
        Le coeur du cerveau : une strategie eprouvee dans le regime
        courant doit peser plus qu'une strategie au beau score global
        mais jamais testee ici.
        """
        proven = self._live(symbol="EURUSD", regime_return=0.2, trades=120)
        untested = self._live(symbol="XAUUSD", regime_return=0.2, trades=120,
                              regime=MarketRegime.CRISIS)
        plan = self.brain.allocate([proven, untested], self._reading())
        shares = {s.symbol: s.fraction for s in plan.slices}
        self.assertGreater(shares.get("EURUSD", 0), shares.get("XAUUSD", 0))

    def test_regime_and_fallback_scores_are_commensurable(self):
        """
        Les deux branches de notation doivent parler la meme langue.

        Elles rendaient autrefois des grandeurs incomparables : un
        rendement par regime (0,20) face a une fitness bornee par tanh
        (0,68). La strategie jamais eprouvee ici obtenait 0,68 x 0,35 =
        0,24, donc PLUS que l'eprouvee a 0,20 : la decote faisait
        l'inverse de ce qu'elle promettait.
        """
        proven = self._live(regime_return=0.2, trades=120)
        untested = self._live(regime=MarketRegime.CRISIS)
        reading = self._reading()
        proven_score, _ = self.brain._score(proven, reading.regime)
        untested_score, _ = self.brain._score(untested, reading.regime)
        self.assertGreater(proven_score, untested_score)
        ratio = untested_score / proven_score
        self.assertAlmostEqual(ratio, self.brain.policy.unknown_regime_discount, places=6)

    def test_untested_strategy_is_funded_but_discounted(self):
        untested = self._live(regime=MarketRegime.CRISIS)
        plan = self.brain.allocate([untested], self._reading())
        if plan.slices:
            self.assertIn("jamais eprouvee", plan.slices[0].reason)

    def test_crisis_collapses_exposure(self):
        calm = self.brain.exposure_budget(self._reading(MarketRegime.CALM_TREND))
        crisis = self.brain.exposure_budget(self._reading(MarketRegime.CRISIS))
        self.assertLess(crisis, calm / 5)

    def test_an_unclear_regime_reduces_exposure(self):
        sure = self.brain.exposure_budget(self._reading(confidence=1.0))
        unsure = self.brain.exposure_budget(self._reading(confidence=0.0))
        self.assertLess(unsure, sure)

    def test_exposure_budget_is_defined_for_every_regime(self):
        for regime in MarketRegime:
            self.assertIn(regime, EXPOSURE_BUDGET)
            self.assertTrue(0.0 < EXPOSURE_BUDGET[regime] <= 1.0)

    def test_per_strategy_cap_is_enforced(self):
        plan = self.brain.allocate([self._live()], self._reading())
        for s in plan.slices:
            self.assertLessEqual(s.fraction, self.brain.policy.max_per_strategy + 1e-9)

    def test_several_strategies_on_one_symbol_stay_one_bet(self):
        """Trois strategies sur EURUSD restent un pari sur EURUSD."""
        crowd = [self._live(symbol="EURUSD") for _ in range(4)]
        plan = self.brain.allocate(crowd, self._reading())
        on_eurusd = sum(s.fraction for s in plan.slices if s.symbol == "EURUSD")
        self.assertLessEqual(on_eurusd, self.brain.policy.max_per_symbol + 1e-9)

    def test_plans_always_balance(self):
        for regime in MarketRegime:
            for confidence in (0.0, 0.5, 1.0):
                plan = self.brain.allocate(
                    [self._live(), self._live(symbol="XAUUSD")],
                    self._reading(regime, confidence))
                self.assertEqual(plan.check(), [],
                                 f"plan desequilibre en {regime.value}")

    def test_every_slice_explains_itself(self):
        plan = self.brain.allocate([self._live()], self._reading())
        for s in plan.slices:
            self.assertTrue(s.reason, "une ligne de capital doit se justifier")


# ---------------------------------------------------------------------------
# Le journal
# ---------------------------------------------------------------------------

class TestJournal(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.journal = Journal(Path(self._dir.name) / "journal.jsonl", cycle_id="c1")

    def tearDown(self):
        self._dir.cleanup()

    def test_entries_are_appended_and_read_back(self):
        self.journal.cycle_started()
        self.journal.cycle_finished()
        self.assertEqual(len(self.journal.entries()), 2)

    def test_each_line_is_valid_json(self):
        self.journal.cycle_started("essai")
        for line in self.journal.path.read_text(encoding="utf-8").splitlines():
            json.loads(line)

    def test_a_corrupt_line_does_not_break_reading(self):
        """Un journal tronque par une coupure doit rester exploitable."""
        self.journal.cycle_started()
        with self.journal.path.open("a", encoding="utf-8") as fh:
            fh.write("{ ceci n'est pas du json\n")
        self.journal.cycle_finished()
        self.assertEqual(len(self.journal.entries()), 2)

    def test_an_incoherent_allocation_is_logged_as_an_anomaly(self):
        from darwin.contracts import Allocation, AllocationSlice
        broken = Allocation(
            regime=RegimeReading(MarketRegime.CRISIS, 0.5, 0.4, 0.99, 0.2, 0.9),
            slices=[AllocationSlice("a", "EURUSD", 0.9),
                    AllocationSlice("b", "XAUUSD", 0.9)],
            cash_fraction=0.0)
        entry = self.journal.allocated(broken)
        self.assertIs(entry.event, EventType.ANOMALY)
        self.assertIn("non applique", entry.summary)

    def test_entries_are_filtered_by_event_and_cycle(self):
        self.journal.cycle_started()
        self.journal.anomaly("quelque chose cloche")
        self.assertEqual(len(self.journal.entries(event=EventType.ANOMALY)), 1)
        self.assertEqual(len(self.journal.entries(cycle_id="autre")), 0)

    def test_the_story_reads_without_a_model(self):
        """
        Niveau zero de la narration : si cette sortie est incomprehensible,
        aucun LLM ne la rendra comprehensible.
        """
        self.journal.regime_detected(
            RegimeReading(MarketRegime.CRISIS, 0.9, 0.42, 0.99, 0.3, 0.8), "EURUSD")
        story = self.journal.story()
        self.assertIn("crise", story)
        self.assertIn("EURUSD", story)

    def test_a_dishonest_world_is_flagged_in_the_journal(self):
        entry = self.journal.world_built(
            WorldSpec("EURUSD", "H1", "2021-01-01", "2023-12-31"),
            honest=False, signal_source="oracle")
        self.assertIn("ATTENTION", entry.summary)

    def test_cycles_are_listed_in_order(self):
        self.journal.cycle_started()
        second = Journal(self.journal.path, cycle_id="c2")
        second.cycle_started()
        self.assertEqual(self.journal.cycles(), ["c1", "c2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
