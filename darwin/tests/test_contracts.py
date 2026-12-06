"""
Tests de la colonne vertebrale.

Deux regles cardinales y sont verrouillees :
  1. deux evaluations ne sont comparables que dans le meme monde ;
  2. un resultat peu documente ne peut pas battre un resultat bien documente
     par la seule chance.

Lancer :  python3 -m unittest discover darwin/tests -v
"""

import math
import random
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from backtesting.backtest_engine import BacktestConfig  # noqa: E402

from darwin.contracts import (  # noqa: E402
    GENE_BY_NAME,
    GENE_SPECS,
    Allocation,
    AllocationSlice,
    Evaluation,
    EventType,
    Genome,
    JournalEntry,
    LifecycleStage,
    MarketRegime,
    RegimeReading,
    StrategyRecord,
    WorldSpec,
)


class TestGenome(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)

    def test_defaults_match_repo_settings(self):
        """Le genome temoin reproduit les reglages actuels de BacktestConfig."""
        g = Genome.from_config_defaults()
        self.assertEqual(g.genes["risk_per_trade"], 0.02)
        self.assertEqual(g.genes["default_sl_atr"], 2.0)
        self.assertEqual(g.genes["default_tp_atr"], 3.0)
        self.assertEqual(g.origin, "seed")
        self.assertEqual(g.label_hint, "temoin")

    def test_control_genome_matches_live_backtest_defaults(self):
        """
        Le temoin doit coller aux defauts reels de BacktestConfig. Si
        quelqu'un change un defaut dans le moteur, ce test le signale --
        sinon l'evolution se comparerait a un temoin fantome.
        """
        control = Genome.from_config_defaults().to_backtest_kwargs()
        actual = BacktestConfig()
        for field_name, value in control.items():
            with self.subTest(field=field_name):
                self.assertEqual(
                    getattr(actual, field_name), value,
                    f"BacktestConfig.{field_name} a change : le temoin doit suivre",
                )

    def test_mutation_records_lineage(self):
        parent = Genome.from_config_defaults()
        child = parent.mutate(self.rng)
        self.assertEqual(child.generation, parent.generation + 1)
        self.assertEqual(child.parents, [parent.genome_id])
        self.assertEqual(child.origin, "mutation")
        self.assertNotEqual(child.genome_id, parent.genome_id)

    def test_crossover_takes_from_both_parents(self):
        a, b = Genome.from_config_defaults(), Genome.random(self.rng)
        child = a.crossover(b, self.rng)
        self.assertEqual(len(child.parents), 2)
        for name, value in child.genes.items():
            self.assertIn(value, (a.genes[name], b.genes[name]))

    def test_bounds_hold_under_relentless_mutation(self):
        """Une derive de 500 generations ne doit jamais sortir du domaine."""
        g = Genome.random(self.rng)
        for _ in range(500):
            g = g.mutate(self.rng, rate=1.0)
        for name, value in g.genes.items():
            spec = GENE_BY_NAME[name]
            self.assertGreaterEqual(value, spec.low, f"{name} sous la borne basse")
            self.assertLessEqual(value, spec.high, f"{name} au-dessus de la borne haute")

    def test_integer_genes_stay_integers(self):
        g = Genome.random(self.rng)
        for _ in range(50):
            g = g.mutate(self.rng, rate=1.0)
        self.assertIsInstance(g.genes["max_holding_bars"], int)
        self.assertIsInstance(g.genes["min_quality_score"], int)

    def test_clamp_never_produces_a_non_finite_gene(self):
        """
        Premiere ligne de defense contre un gene NaN. Un stop-loss a NaN
        ne se declenche jamais -- la strategie traderait sans protection
        en rapportant une fitness d'apparence normale. L'arene refuse
        aussi ces genomes, mais ils ne doivent jamais naitre.
        """
        for spec in GENE_SPECS:
            with self.subTest(gene=spec.name):
                for bad in (float("nan"), float("inf"), float("-inf")):
                    self.assertTrue(math.isfinite(spec.clamp(bad)),
                                    f"{spec.name}.clamp({bad}) laisse passer un non-fini")

    def test_flag_genes_stay_binary(self):
        g = Genome.random(self.rng)
        flags = [s.name for s in GENE_SPECS if s.is_flag]
        self.assertTrue(flags, "l'espace de recherche doit contenir des interrupteurs")
        for _ in range(50):
            g = g.mutate(self.rng, rate=1.0)
            for name in flags:
                self.assertIn(g.genes[name], (0, 1), f"{name} n'est plus binaire")

    def test_no_dead_genes(self):
        """
        Chaque gene doit piloter un champ que BacktestConfig possede
        vraiment. Un gene qui ne pilote rien mute sans effet et fausse la
        mesure de diversite -- c'est ainsi que max_positions avait ete
        ecarte de l'espace de recherche.
        """
        real_fields = set(BacktestConfig.__dataclass_fields__)
        for spec in GENE_SPECS:
            with self.subTest(gene=spec.name):
                self.assertTrue(spec.maps_to, f"{spec.name} ne pilote rien")
                self.assertIn(spec.maps_to, real_fields,
                              f"BacktestConfig n'a pas de champ {spec.maps_to}")

    def test_every_gene_actually_changes_the_engine(self):
        """
        Plus strict que le test precedent : le champ doit etre LU par le
        moteur, pas seulement declare. Un champ declare mais jamais lu est
        exactement le piege de max_positions.
        """
        engine_source = (Path(__file__).resolve().parents[2]
                         / "ML" / "backtesting" / "backtest_engine.py").read_text()
        for spec in GENE_SPECS:
            with self.subTest(gene=spec.name):
                self.assertIn(
                    f"config.{spec.maps_to}", engine_source,
                    f"backtest_engine.py ne lit jamais config.{spec.maps_to} : gene mort",
                )

    def test_distance_is_zero_to_self_and_positive_to_others(self):
        a, b = Genome.from_config_defaults(), Genome.random(self.rng)
        self.assertEqual(a.distance(a), 0.0)
        self.assertGreater(a.distance(b), 0.0)
        self.assertLessEqual(a.distance(b), 1.0)

    def test_expression_produces_usable_backtest_kwargs(self):
        kwargs = Genome.from_config_defaults().to_backtest_kwargs()
        self.assertEqual(kwargs["default_sl_atr"], 2.0)
        self.assertIsInstance(kwargs["max_holding_bars"], int)
        self.assertIsInstance(kwargs["trailing_stop_enabled"], bool)
        # Le moteur doit accepter ces kwargs tels quels.
        config = BacktestConfig(**kwargs)
        self.assertEqual(config.default_sl_atr, 2.0)


class TestWorldComparability(unittest.TestCase):
    """Regle cardinale 1 : interdire le backtest cherry-picke."""

    BASE = dict(symbol="EURUSD", timeframe="H1",
                start="2020-01-01", end="2023-12-31")

    def test_identical_specs_share_a_world(self):
        self.assertEqual(WorldSpec(**self.BASE).world_id,
                         WorldSpec(**self.BASE).world_id)

    def test_different_period_is_a_different_world(self):
        other = dict(self.BASE, start="2021-01-01")
        self.assertNotEqual(WorldSpec(**self.BASE).world_id,
                            WorldSpec(**other).world_id)

    def test_different_costs_is_a_different_world(self):
        for field_name, value in (("spread_pips", 3.0),
                                  ("slippage_pips", 2.0),
                                  ("commission_per_lot", 12.0),
                                  ("dynamic_slippage", False),
                                  ("seed", 7)):
            with self.subTest(changed=field_name):
                other = dict(self.BASE, **{field_name: value})
                self.assertNotEqual(
                    WorldSpec(**self.BASE).world_id,
                    WorldSpec(**other).world_id,
                    f"changer {field_name} doit creer un monde distinct",
                )

    def test_different_data_is_a_different_world(self):
        """Memes dates mais barres differentes = monde different."""
        a = WorldSpec(**self.BASE, data_fingerprint="aaa")
        b = WorldSpec(**self.BASE, data_fingerprint="bbb")
        self.assertNotEqual(a.world_id, b.world_id)


class TestFitness(unittest.TestCase):
    """Regle cardinale 2 : la chance ne bat pas les preuves."""

    WORLD = WorldSpec("EURUSD", "H1", "2020-01-01", "2023-12-31").world_id

    def test_evidence_beats_luck(self):
        lucky = Evaluation("g1", self.WORLD, cagr=0.60,
                           max_drawdown=0.10, trade_count=12)
        solid = Evaluation("g2", self.WORLD, cagr=0.25,
                           max_drawdown=0.10, trade_count=300)
        self.assertGreater(solid.fitness, lucky.fitness)
        self.assertFalse(lucky.is_credible)
        self.assertTrue(solid.is_credible)

    def test_idle_strategy_scores_zero_not_neutral(self):
        idle = Evaluation("g3", self.WORLD, cagr=0.0, trade_count=0)
        self.assertEqual(idle.fitness, 0.0)
        self.assertEqual(idle.evidence_factor, 0.0)

    def test_failed_evaluation_scores_zero(self):
        broken = Evaluation("g4", self.WORLD, cagr=5.0,
                            trade_count=500, error="donnees manquantes")
        self.assertEqual(broken.fitness, 0.0)
        self.assertFalse(broken.is_credible)

    def test_drawdown_is_punished(self):
        shallow = Evaluation("g5", self.WORLD, cagr=0.30,
                             max_drawdown=0.05, trade_count=200)
        deep = Evaluation("g6", self.WORLD, cagr=0.30,
                          max_drawdown=0.30, trade_count=200)
        self.assertGreater(shallow.fitness, deep.fitness)

    def test_catastrophic_drawdown_is_not_credible(self):
        blown = Evaluation("g7", self.WORLD, cagr=1.0,
                           max_drawdown=0.50, trade_count=400)
        self.assertFalse(blown.is_credible)

    def test_evidence_factor_grows_with_square_root(self):
        quarter = Evaluation("g8", self.WORLD, trade_count=25).evidence_factor
        full = Evaluation("g9", self.WORLD, trade_count=100).evidence_factor
        self.assertAlmostEqual(quarter, 0.5, places=6)
        self.assertAlmostEqual(full, 1.0, places=6)

    def test_evidence_factor_is_capped(self):
        huge = Evaluation("g10", self.WORLD, trade_count=100_000)
        self.assertEqual(huge.evidence_factor, 1.0)

    def test_fitness_stays_bounded(self):
        absurd = Evaluation("g11", self.WORLD, cagr=50.0,
                            max_drawdown=0.01, trade_count=1000)
        self.assertLessEqual(absurd.fitness, 1.0)
        self.assertGreater(absurd.fitness, 0.0)


class TestStrategyRecord(unittest.TestCase):
    WORLD = WorldSpec("XAUUSD", "H4", "2020-01-01", "2023-12-31").world_id

    def _record(self, **eval_kwargs) -> StrategyRecord:
        rec = StrategyRecord(genome=Genome.from_config_defaults(), symbol="XAUUSD")
        if eval_kwargs:
            rec.evaluations.append(
                Evaluation(rec.genome.genome_id, self.WORLD, **eval_kwargs))
        return rec

    def test_new_record_starts_as_candidate_with_no_capital(self):
        rec = self._record()
        self.assertEqual(rec.stage, LifecycleStage.CANDIDATE)
        self.assertEqual(rec.allocated_fraction, 0.0)
        self.assertIsNone(rec.latest)
        self.assertEqual(rec.fitness, 0.0)

    def test_regime_fitness_needs_enough_trades_in_that_regime(self):
        rec = self._record(
            cagr=0.2, max_drawdown=0.1, trade_count=200,
            return_by_regime={"calm_trend": 0.18, "crisis": -0.05},
            trades_by_regime={"calm_trend": 150, "crisis": 4},
        )
        self.assertAlmostEqual(rec.fitness_in(MarketRegime.CALM_TREND), 0.18)
        # 4 trades en crise : anecdote, pas une mesure
        self.assertIsNone(rec.fitness_in(MarketRegime.CRISIS))
        # regime jamais rencontre
        self.assertIsNone(rec.fitness_in(MarketRegime.VOLATILE_RANGE))

    def test_lifecycle_ranks_are_ordered(self):
        self.assertLess(LifecycleStage.RETIRED.rank, LifecycleStage.CANDIDATE.rank)
        self.assertLess(LifecycleStage.CANDIDATE.rank, LifecycleStage.PAPER.rank)
        self.assertLess(LifecycleStage.PAPER.rank, LifecycleStage.LIVE.rank)


class TestAllocation(unittest.TestCase):
    def _reading(self) -> RegimeReading:
        return RegimeReading(
            regime=MarketRegime.CALM_TREND, confidence=0.8, realized_vol=0.09,
            vol_percentile=0.3, trend_strength=0.7, mean_correlation=0.2,
        )

    def test_balanced_plan_has_no_problems(self):
        plan = Allocation(
            regime=self._reading(),
            slices=[AllocationSlice("a", "EURUSD", 0.4),
                    AllocationSlice("b", "XAUUSD", 0.3)],
            cash_fraction=0.3,
        )
        self.assertEqual(plan.check(), [])
        self.assertAlmostEqual(plan.invested_fraction, 0.7)

    def test_overcommitted_plan_is_caught(self):
        plan = Allocation(
            regime=self._reading(),
            slices=[AllocationSlice("a", "EURUSD", 0.8),
                    AllocationSlice("b", "XAUUSD", 0.8)],
            cash_fraction=0.0,
        )
        self.assertTrue(any("totalisent" in p for p in plan.check()))

    def test_negative_slice_is_caught(self):
        plan = Allocation(
            regime=self._reading(),
            slices=[AllocationSlice("a", "EURUSD", -0.2),
                    AllocationSlice("b", "XAUUSD", 0.7)],
            cash_fraction=0.5,
        )
        self.assertTrue(any("negative" in p for p in plan.check()))

    def test_all_cash_is_a_valid_plan(self):
        """Ne rien investir est une decision legitime, pas une erreur."""
        plan = Allocation(regime=self._reading(), slices=[], cash_fraction=1.0)
        self.assertEqual(plan.check(), [])
        self.assertEqual(plan.invested_fraction, 0.0)

    def test_slice_delta_tracks_the_change(self):
        s = AllocationSlice("a", "EURUSD", fraction=0.5, previous_fraction=0.2)
        self.assertAlmostEqual(s.delta, 0.3)


class TestJournalEntry(unittest.TestCase):
    def test_entry_survives_a_round_trip(self):
        original = JournalEntry(
            event=EventType.REGIME_DETECTED,
            payload={"regime": "crisis", "vol": 0.42},
            summary="Passage en regime de crise.",
            cycle_id="cycle-1",
        )
        restored = JournalEntry.from_dict(original.to_dict())
        self.assertEqual(restored.event, EventType.REGIME_DETECTED)
        self.assertEqual(restored.payload["regime"], "crisis")
        self.assertEqual(restored.summary, original.summary)
        self.assertEqual(restored.entry_id, original.entry_id)

    def test_entries_carry_a_readable_french_summary(self):
        entry = JournalEntry(event=EventType.ALLOCATED,
                             summary="Capital reparti sur 3 strategies.")
        self.assertTrue(entry.summary)
        self.assertIsInstance(entry.summary, str)


if __name__ == "__main__":
    unittest.main(verbosity=2)
