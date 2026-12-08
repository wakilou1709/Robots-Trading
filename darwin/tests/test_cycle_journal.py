"""
Le journal d'un cycle raconte chaque changement de stage, descentes
comprises.

Jusqu'au 8 decembre 2026, run_cycle ne consignait que les promotions :
le journal montrait « paper -> live » deux fois de suite sans le retour
« live -> paper » entre les deux, et le detecteur de derive y lisait un
etat incoherent -- au point de couper l'exposition a 15 %.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from darwin.run_cycle import run  # noqa: E402

DATA = _ROOT / "ML" / "data" / "historical" / "USDJPY_H4.parquet"


@unittest.skipUnless(DATA.exists(), "donnees USDJPY H4 absentes")
class TestCycleJournal(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        path = Path(cls._dir.name) / "journal.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            run(symbol="USDJPY", timeframe="H4", start="2021-01-01",
                end="2026-02-12", generations=6, population=16, overlap=0.5,
                journal_path=path, review_live=False, drift=False)
        entries = [json.loads(line)
                   for line in path.read_text(encoding="utf-8").splitlines()]
        cls.changes = [e["payload"] for e in entries
                       if e["event"] == "stage_changed"]

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def test_every_change_starts_where_the_last_one_ended(self):
        last = defaultdict(lambda: "candidate")
        for change in self.changes:
            sid = change["strategy_id"]
            self.assertEqual(change["before"], last[sid],
                             f"{sid} : {change['before']} -> {change['after']} "
                             f"alors que son dernier stage connu est {last[sid]}")
            last[sid] = change["after"]

    def test_descents_are_recorded_too(self):
        """Sans descente consignee, le test ci-dessus ne prouverait rien."""
        ranks = {"candidate": 0, "paper": 1, "live": 2}
        descents = [c for c in self.changes
                    if c["after"] == "retired"
                    or ranks.get(c["after"], 0) < ranks.get(c["before"], 0)]
        self.assertTrue(descents, "aucune retrogradation ni retrait consigne")


if __name__ == "__main__":
    unittest.main()
