"""Mesure des options binaires : seuil, intervalle, artefact du passage de nuit."""

import unittest

import numpy as np
import pandas as pd

from darwin.binary import (BinaryReport, binary_labels, breakeven, clean_bars, score,
                           wilson_lower)


class TestBinaryMeasure(unittest.TestCase):

    def test_breakeven_at_80_percent_payout(self):
        self.assertAlmostEqual(breakeven(0.80), 0.5556, places=4)

    def test_wilson_is_prudent_on_few_bets(self):
        self.assertLess(wilson_lower(6, 10), 0.6)
        self.assertGreater(wilson_lower(600, 1000), 0.56)

    def test_labels_look_exactly_expiry_bars_ahead(self):
        close = pd.Series([1.0, 2.0, 2.0, 1.0])
        y = binary_labels(close, 1)
        self.assertEqual(y.iloc[0], 1.0)
        self.assertTrue(np.isnan(y.iloc[1]))        # egal : mise rendue
        self.assertEqual(y.iloc[2], 0.0)
        self.assertTrue(np.isnan(y.iloc[3]))        # expiration hors donnees

    def test_wide_spread_bars_and_their_neighbours_are_excluded(self):
        idx = pd.date_range("2026-01-01", periods=200, freq="h")
        spread = pd.Series(2.0, index=idx)
        spread.iloc[100] = 25.0
        ok = clean_bars(pd.DataFrame({"spread": spread}), expiry=1)
        self.assertFalse(ok.iloc[100])
        self.assertFalse(ok.iloc[99])               # son expiration tombe dessus
        self.assertTrue(ok.iloc[50])

    def test_one_bet_at_a_time(self):
        idx = pd.date_range("2026-01-01", periods=10, freq="h")
        frame = pd.DataFrame({"close": np.arange(10, dtype=float) + 1, "spread": 2.0}, index=idx)
        r = score(frame, pd.Series(0.9, index=idx), expiry=3, threshold=0.6)
        self.assertEqual(r.bets, 3)                 # entrees 0, 3, 6
        self.assertEqual(r.wins, 3)

    def test_small_samples_are_never_proven(self):
        r = BinaryReport("X", "H1", 1, 0.6, bets=100, wins=80, refunds=0, by_year={2026: 0.8})
        self.assertFalse(r.proven)


if __name__ == "__main__":
    unittest.main()
