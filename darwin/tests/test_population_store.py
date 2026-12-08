"""La population enregistree se relit a l'identique, et seulement elle."""

import random
import tempfile
import unittest
from pathlib import Path

from darwin import population_store
from darwin.contracts import Evaluation, Genome, LifecycleStage, StrategyRecord


def record(stage=LifecycleStage.LIVE):
    genome = Genome.random(random.Random(7))
    ev = Evaluation(genome_id=genome.genome_id, world_id="w1", total_return=0.12,
                    cagr=0.10, max_drawdown=0.08, trade_count=80,
                    return_by_regime={"calm_range": 0.05},
                    trades_by_regime={"calm_range": 30})
    return StrategyRecord(genome=genome, symbol="NZDUSD", stage=stage,
                          evaluations=[ev], allocated_fraction=0.25)


class TestPopulationStore(unittest.TestCase):

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_round_trip_keeps_stage_genes_and_evaluations(self):
        original = record()
        population_store.save([original], "NZDUSD", "H1", 6, 1.7e9, root=self.root)
        stored = population_store.load("NZDUSD", "H1", root=self.root)
        back = stored.records[0]
        self.assertEqual(back.strategy_id, original.strategy_id)
        self.assertIs(back.stage, LifecycleStage.LIVE)
        self.assertEqual(back.genome.genes, original.genome.genes)
        self.assertAlmostEqual(back.fitness, original.fitness)
        self.assertEqual(back.fitness_in(__import__("darwin.contracts", fromlist=["MarketRegime"])
                                         .MarketRegime.CALM_RANGE), 0.05)
        self.assertEqual(stored.generation, 6)
        self.assertLess(stored.age_days, 0.01)

    def test_retired_strategies_are_not_kept(self):
        population_store.save([record(), record(LifecycleStage.RETIRED)],
                              "NZDUSD", "H1", 1, None, root=self.root)
        self.assertEqual(len(population_store.load("NZDUSD", "H1", root=self.root).records), 1)

    def test_missing_or_corrupt_file_reads_as_nothing(self):
        self.assertIsNone(population_store.load("EURUSD", "H1", root=self.root))
        population_store.path_for("EURUSD", "H1", self.root).write_text("{pas du json")
        self.assertIsNone(population_store.load("EURUSD", "H1", root=self.root))

    def test_symbols_and_timeframes_do_not_mix(self):
        population_store.save([record()], "NZDUSD", "H1", 1, None, root=self.root)
        self.assertIsNone(population_store.load("NZDUSD", "H4", root=self.root))


if __name__ == "__main__":
    unittest.main()
