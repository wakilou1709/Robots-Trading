"""La fusion des barres : sans trou, sans doublon, et jamais entre deux sources."""

import unittest

import pandas as pd

from darwin.update_data import SourceMismatch, merge_bars


def bars(start, n, close=1.10, step=0.0001):
    index = pd.date_range(start, periods=n, freq="h")
    closes = [close + i * step for i in range(n)]
    return pd.DataFrame({"open": closes, "high": [c + 0.001 for c in closes],
                         "low": [c - 0.001 for c in closes], "close": closes,
                         "tick_volume": 100, "spread": 0, "real_volume": 0},
                        index=index)


class TestMergeBars(unittest.TestCase):

    def test_old_history_is_kept_and_new_bars_appended(self):
        old = bars("2021-01-01", 100)
        fresh = bars("2021-01-03", 100, close=1.10 + 48 * 0.0001)   # recouvre 52 barres
        merged = merge_bars(old, fresh)
        self.assertEqual(merged.index[0], old.index[0])
        self.assertEqual(merged.index[-1], fresh.index[-1])
        self.assertEqual(len(merged), 148)
        self.assertTrue(merged.index.is_unique)

    def test_derived_columns_are_recomputed_across_the_seam(self):
        merged = merge_bars(bars("2021-01-01", 50), bars("2021-01-02", 50, close=1.10 + 24 * 0.0001))
        self.assertEqual(int(merged["returns"].isna().sum()), 1)   # seulement la 1re barre

    def test_a_different_source_is_refused(self):
        old = bars("2021-01-01", 100)
        other_broker = bars("2021-01-03", 100, close=1.20)
        with self.assertRaises(SourceMismatch):
            merge_bars(old, other_broker)

    def test_an_unfinished_last_bar_is_replaced_not_refused(self):
        old = bars("2021-01-01", 100)
        old.iloc[-1, old.columns.get_loc("close")] += 0.005        # relevee encore ouverte
        fresh = bars("2021-01-03", 100, close=1.10 + 48 * 0.0001)
        merged = merge_bars(old, fresh)
        self.assertAlmostEqual(merged.loc[old.index[-1], "close"],
                               fresh.loc[old.index[-1], "close"])

    def test_no_existing_file(self):
        self.assertEqual(len(merge_bars(None, bars("2021-01-01", 10))), 10)


if __name__ == "__main__":
    unittest.main()
