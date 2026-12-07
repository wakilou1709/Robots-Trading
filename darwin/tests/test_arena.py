"""
Tests de l'arene et de la lecture de regime.

Ils utilisent un monde synthetique minuscule plutot que les parquets du
depot : la suite doit rester rapide et tourner meme sans les donnees Git
LFS. Les tests qui exigent les vraies donnees se sautent proprement.

Lancer :  python3 -m unittest discover darwin/tests -v
"""

import logging
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Le moteur journalise chaque backtest et pandas 3 signale des `inplace`
# deprecies dans son code : du bruit qui noie le resultat des tests.
logging.getLogger("backtesting.backtest_engine").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*inplace.*")

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from backtesting.backtest_engine import BacktestResult  # noqa: E402

from darwin.arena import (  # noqa: E402
    ABSOLUTE_MIN_TRAIN_BARS,
    FORBIDDEN_FEATURES,
    STATIONARY_FEATURES,
    Arena,
    OracleSignals,
    SignalSource,
    WalkForwardSignals,
    _finite,
    _fraction,
)
from darwin.contracts import Genome, MarketRegime, WorldSpec  # noqa: E402
from darwin.regime import classify_bars, read_regime  # noqa: E402

DATA_DIR = _ROOT / "ML" / "data" / "training"
EURUSD = DATA_DIR / "labeled_EURUSD_H1.parquet"


def synthetic_bars(n: int = 900, seed: int = 7) -> pd.DataFrame:
    """Un marche jouet : derive legere, volatilite qui double a mi-parcours."""
    rng = np.random.default_rng(seed)
    vol = np.concatenate([np.full(n // 2, 0.0008), np.full(n - n // 2, 0.0030)])
    steps = rng.normal(0.00002, vol)
    close = 1.10 * np.exp(np.cumsum(steps))
    idx = pd.date_range("2022-01-03", periods=n, freq="h")
    high = close * (1 + np.abs(rng.normal(0, 0.0006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.0006, n)))
    return pd.DataFrame({
        "open": np.r_[close[0], close[:-1]],
        "high": np.maximum(high, close),
        "low": np.minimum(low, close),
        "close": close,
        "atr": pd.Series(high - low).rolling(14, min_periods=1).mean().values,
        "adx": rng.uniform(5, 60, n),
        "returns": np.r_[0.0, np.diff(close) / close[:-1]],
        "direction_label": rng.integers(0, 3, n),
        "quality_label": rng.uniform(0, 90, n),
        "regime_label": rng.integers(0, 3, n),
    }, index=idx)


class StubSignals(SignalSource):
    """Signaux fixes : isole le comportement de l'arene du modele."""

    name = "stub"
    uses_future_information = False

    def __init__(self, direction: int = 2, quality: float = 90.0):
        self.direction, self.quality = direction, quality

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "direction": np.full(len(df), self.direction, dtype=int),
            "quality": np.full(len(df), self.quality, dtype=float),
            "regime": np.ones(len(df), dtype=int),
        }, index=df.index)


class TestUnitConversion(unittest.TestCase):
    """
    Verrouille la convention d'unites de BacktestResult.

    Le moteur exprime annualized_return, max_drawdown et win_rate en
    POURCENTAGE. Les lire comme des fractions faisait remonter un
    drawdown de 7,75 % a 775 % et detruisait la fitness en silence.
    """

    def test_percent_becomes_fraction(self):
        self.assertAlmostEqual(_fraction(7.75), 0.0775)
        self.assertAlmostEqual(_fraction(36.67), 0.3667)
        self.assertAlmostEqual(_fraction(-1.34), -0.0134)

    def test_infinite_profit_factor_is_capped(self):
        """profit_factor vaut inf quand la strategie n'a aucune perte."""
        self.assertEqual(_finite(float("inf"), cap=1000.0), 1000.0)
        self.assertEqual(_finite(float("-inf"), cap=1000.0), -1000.0)

    def test_nan_becomes_zero(self):
        """Un sharpe NaN apparait des que l'echantillon est trop court."""
        self.assertEqual(_finite(float("nan")), 0.0)
        self.assertEqual(_fraction(float("nan")), 0.0)

    def test_engine_still_reports_percentages(self):
        """
        Si quelqu'un change le moteur pour renvoyer des fractions, ce
        test le signale avant que la fitness ne devienne silencieusement
        fausse.
        """
        source = (_ROOT / "ML" / "backtesting" / "backtest_engine.py").read_text()
        for marker in ("total_return_pct = total_return / self.config.initial_capital * 100",
                       "max_drawdown = abs(drawdown.min()) * 100",
                       "win_rate = winning_trades / total_trades * 100"):
            self.assertIn(marker, source,
                          "la convention d'unites du moteur a change : "
                          "revoir _fraction() dans arena.py")


class TestRegime(unittest.TestCase):
    def setUp(self):
        self.df = synthetic_bars()

    def test_every_bar_gets_a_valid_regime(self):
        out = classify_bars(self.df, "H1")
        self.assertEqual(len(out), len(self.df))
        valid = {r.value for r in MarketRegime}
        self.assertTrue(set(out["regime"]).issubset(valid))

    def test_rising_volatility_shifts_the_regime(self):
        """La seconde moitie est 4x plus volatile : cela doit se voir."""
        out = classify_bars(self.df, "H1")
        half = len(out) // 2
        early = out["vol_percentile"].iloc[:half].mean()
        late = out["vol_percentile"].iloc[half:].mean()
        self.assertGreater(late, early)

    def test_reading_is_self_describing(self):
        reading = read_regime(self.df, "H1")
        self.assertIsInstance(reading.regime, MarketRegime)
        self.assertGreaterEqual(reading.confidence, 0.0)
        self.assertLessEqual(reading.confidence, 1.0)
        self.assertTrue(reading.notes)
        self.assertIn(reading.regime.label_fr, reading.notes)

    def test_classification_never_reads_the_future(self):
        """
        Tronquer la serie ne doit pas changer le passe : si une barre
        voyait le futur, son etiquette bougerait selon ce qui la suit.
        """
        full = classify_bars(self.df, "H1")
        cut = classify_bars(self.df.iloc[:600], "H1")
        pd.testing.assert_series_equal(full["regime"].iloc[:600], cut["regime"],
                                       check_names=False)


class TestSignalHonesty(unittest.TestCase):
    def test_oracle_declares_that_it_cheats(self):
        self.assertTrue(OracleSignals.uses_future_information)

    def test_walkforward_declares_that_it_does_not(self):
        self.assertFalse(WalkForwardSignals.uses_future_information)

    def test_no_target_column_can_be_a_feature(self):
        """Le cordon sanitaire entre features et cibles."""
        self.assertEqual(set(STATIONARY_FEATURES) & set(FORBIDDEN_FEATURES), set())

    def test_walkforward_leaves_the_first_fold_unpredicted(self):
        """
        La premiere tranche n'a rien pour s'entrainer : ses barres doivent
        rester en attente plutot que de recevoir un signal invente.
        """
        df = synthetic_bars(3000)
        signals = WalkForwardSignals(n_folds=5, min_train_bars=100).build(df)
        first_fold = signals["direction"].iloc[:len(df) // 5]
        self.assertTrue((first_fold == 1).all(), "la tranche 0 ne doit produire aucun signal")

    def test_walkforward_predictions_are_reproducible(self):
        df = synthetic_bars(3000)
        a = WalkForwardSignals(n_folds=3, seed=42, min_train_bars=100).build(df)
        b = WalkForwardSignals(n_folds=3, seed=42, min_train_bars=100).build(df)
        pd.testing.assert_frame_equal(a, b)


class TestSilentEmptyWorlds(unittest.TestCase):
    """
    Le bug le plus dangereux rencontre : une fenetre trop courte pour
    entrainer le walk-forward ne produisait AUCUN signal, les 40 genomes
    obtenaient une fitness de 0.0000, et le rapport concluait
    « l'evolution n'a rien apporte ». Un echec silencieux deguise en
    resultat, sur huit generations et trois marches.
    """

    def test_training_requirement_adapts_to_the_window(self):
        source = WalkForwardSignals(n_folds=5, min_train_bars=1500)
        # Fenetre H4 typique : 1500 barres d'exigence n'y tiennent pas.
        self.assertLess(source._effective_min_train(2430), 1500)
        # Fenetre H1 large : l'exigence demandee est tenable, on la garde.
        self.assertEqual(source._effective_min_train(31000), 1500)

    def test_the_training_floor_is_never_breached(self):
        source = WalkForwardSignals(n_folds=5, min_train_bars=1500)
        self.assertGreaterEqual(source._effective_min_train(50),
                                ABSOLUTE_MIN_TRAIN_BARS)

    def test_a_world_with_no_tradeable_signal_is_refused(self):
        """Juger des genomes dans un monde muet ne mesure rien."""

        class Silent(StubSignals):
            def build(self, df):
                frame = super().build(df)
                frame["direction"] = 1          # attente partout
                return frame

        arena = Arena(WorldSpec("EURUSD", "H1", "2022-01-01", "2022-12-31"), Silent())
        arena._load_bars = lambda: synthetic_bars()
        with self.assertRaises(ValueError) as caught:
            arena.build()
        self.assertIn("aucun signal exploitable", str(caught.exception))

    def test_a_short_window_still_produces_signals(self):
        """Avec l'exigence adaptee, une fenetre courte reste jouable."""
        df = synthetic_bars(1740)
        signals = WalkForwardSignals(n_folds=5, min_train_bars=1500).build(df)
        self.assertGreater(int((signals["direction"] != 1).sum()), 0,
                           "une fenetre de 1740 barres doit produire des signaux")


class TestArenaSealsTheWorld(unittest.TestCase):
    def setUp(self):
        self.df = synthetic_bars()
        self.world = WorldSpec("EURUSD", "H1", "2022-01-01", "2022-12-31")

    def _arena(self, source=None) -> Arena:
        arena = Arena(self.world, source or StubSignals())
        arena._load_bars = lambda: self.df      # monde jouet, pas de disque
        return arena

    def test_evaluating_before_build_is_refused(self):
        with self.assertRaises(RuntimeError):
            self._arena().evaluate(Genome.from_config_defaults())

    def test_build_records_what_was_really_played(self):
        arena = self._arena()
        sealed = arena.build()
        self.assertEqual(sealed.bar_count, len(self.df))
        self.assertTrue(sealed.data_fingerprint)
        # Les couts de EURUSD viennent de SYMBOL_COSTS, pas des defauts.
        self.assertEqual(sealed.spread_pips, 1.2)

    def test_resolved_costs_make_the_world_id_truthful(self):
        """
        Le moteur ecrase les couts demandes par ceux de SYMBOL_COSTS.
        Deux mondes qui demandent des couts differents mais finissent par
        jouer les memes doivent porter le meme world_id.
        """
        a = Arena(WorldSpec("EURUSD", "H1", "2022-01-01", "2022-12-31", spread_pips=9.0),
                  StubSignals())
        b = Arena(WorldSpec("EURUSD", "H1", "2022-01-01", "2022-12-31", spread_pips=0.1),
                  StubSignals())
        a._load_bars = lambda: self.df
        b._load_bars = lambda: self.df
        self.assertEqual(a.build().world_id, b.build().world_id)

    def test_all_genomes_face_the_identical_world(self):
        arena = self._arena()
        world_id = arena.build().world_id
        genomes = [Genome.from_config_defaults(), Genome.from_config_defaults()]
        for ev in arena.evaluate_population(genomes):
            self.assertEqual(ev.world_id, world_id)

    def test_the_world_is_not_mutated_by_evaluation(self):
        """Le monde du dernier genome doit etre celui du premier."""
        arena = self._arena()
        arena.build()
        before = pd.util.hash_pandas_object(arena._df["close"]).sum()
        signals_before = arena._signals.copy()
        for _ in range(3):
            arena.evaluate(Genome.from_config_defaults())
        self.assertEqual(before, pd.util.hash_pandas_object(arena._df["close"]).sum())
        pd.testing.assert_frame_equal(signals_before, arena._signals)

    def test_a_broken_genome_does_not_stop_the_cycle(self):
        arena = self._arena()
        arena.build()
        broken = Genome.from_config_defaults()
        broken.genes["default_sl_atr"] = float("nan")
        ev = arena.evaluate(broken)
        self.assertEqual(ev.fitness, 0.0)
        self.assertEqual(ev.world_id, arena.world.world_id)

    def test_honesty_flag_follows_the_signal_source(self):
        self.assertTrue(self._arena(StubSignals()).is_honest)
        self.assertIsNone(self._arena(StubSignals()).warn_if_dishonest())
        cheat = self._arena(OracleSignals())
        self.assertFalse(cheat.is_honest)
        self.assertIn("plafond", cheat.warn_if_dishonest())

    def test_misaligned_signals_are_rejected(self):
        class Misaligned(StubSignals):
            def build(self, df):
                return super().build(df).iloc[:-5]

        arena = self._arena(Misaligned())
        with self.assertRaises(ValueError):
            arena.build()

    def test_empty_period_is_rejected_with_a_clear_message(self):
        arena = Arena(WorldSpec("EURUSD", "H1", "2030-01-01", "2030-12-31"), StubSignals())
        arena._load_bars = lambda: self.df.loc["2030-01-01":"2030-12-31"]
        with self.assertRaises(ValueError):
            arena.build()


@unittest.skipUnless(EURUSD.exists() and EURUSD.stat().st_size > 10_000,
                     "donnees Git LFS absentes (git lfs pull --include='ML/data/**')")
class TestArenaOnRealData(unittest.TestCase):
    """Verifications de bout en bout sur les vraies barres du depot."""

    @classmethod
    def setUpClass(cls):
        cls.arena = Arena(
            WorldSpec("EURUSD", "H1", "2021-02-15", "2026-02-12", initial_capital=100_000.0),
            WalkForwardSignals(n_folds=5, seed=42),
        )
        cls.sealed = cls.arena.build()

    def test_world_covers_the_expected_history(self):
        self.assertGreater(self.sealed.bar_count, 25_000)
        self.assertEqual(self.sealed.spread_pips, 1.2)

    def test_metrics_land_in_plausible_ranges(self):
        ev = self.arena.evaluate(Genome.from_config_defaults())
        self.assertFalse(ev.error, ev.error)
        self.assertGreaterEqual(ev.win_rate, 0.0)
        self.assertLessEqual(ev.win_rate, 1.0, "win_rate doit etre une fraction, pas un %")
        self.assertGreaterEqual(ev.max_drawdown, 0.0)
        self.assertLessEqual(ev.max_drawdown, 1.0, "drawdown doit etre une fraction")
        self.assertLess(abs(ev.cagr), 10.0, "un CAGR de +1000% trahit une unite erronee")

    def test_trades_are_attributed_to_regimes(self):
        ev = self.arena.evaluate(Genome.from_config_defaults())
        if ev.trade_count:
            self.assertEqual(sum(ev.trades_by_regime.values()), ev.trade_count)
            valid = {r.value for r in MarketRegime}
            self.assertTrue(set(ev.trades_by_regime).issubset(valid))


if __name__ == "__main__":
    unittest.main(verbosity=2)
