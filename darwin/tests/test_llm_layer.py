"""
Tests du narrateur et de la couche contextuelle.

Aucun appel reseau : on verifie les deux proprietes qui comptent.

  1. Sans identifiants, rien ne casse -- la boucle de simulation ne
     depend jamais d'un service externe.
  2. Un modele de langage ne peut QUE reduire l'exposition. Un texte
     enthousiaste, manipulateur ou malformant ne doit jamais aboutir a
     une mise plus grosse.
"""

import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "ML"))

from darwin.context import (  # noqa: E402
    DEFAULT_SOURCES,
    MAX_MULTIPLIER,
    MIN_MULTIPLIER,
    ContextAnalyst,
    ContextAssessment,
    apply_to_reading,
    clamp_multiplier,
)
from darwin.contracts import MarketRegime, RegimeReading  # noqa: E402
from darwin.journal import Journal  # noqa: E402
from darwin.narrator import Narration, Narrator  # noqa: E402


def reading(confidence: float = 0.8) -> RegimeReading:
    return RegimeReading(MarketRegime.CALM_TREND, confidence, 0.09, 0.4, 0.6, 0.2,
                         notes="lecture de reference")


class TestExposureCanOnlyShrink(unittest.TestCase):
    """
    La regle de securite centrale.

    Un modele qui lit des textes ecrits par des tiers est manipulable.
    Un systeme dont le pire cas est « on a trade moins que prevu » se
    repare ; un systeme dont le pire cas est « on a mise trois fois trop
    sur la foi d'un article » ne se repare pas.
    """

    def test_multiplier_is_never_above_one(self):
        for absurd in (1.5, 10, 1e9, "3.0", True):
            with self.subTest(value=absurd):
                self.assertLessEqual(clamp_multiplier(absurd), MAX_MULTIPLIER)

    def test_multiplier_is_never_below_the_floor(self):
        for absurd in (0.0, -1, -1e9, "-5"):
            with self.subTest(value=absurd):
                self.assertGreaterEqual(clamp_multiplier(absurd), MIN_MULTIPLIER)

    def test_unusable_values_mean_no_change(self):
        """Un parseur qui echoue ne doit inventer ni hausse ni baisse."""
        for junk in (None, "beaucoup", "", [], {}, float("nan")):
            with self.subTest(value=junk):
                self.assertEqual(clamp_multiplier(junk), MAX_MULTIPLIER)

    def test_legitimate_reductions_pass_through(self):
        for value in (0.15, 0.4, 0.7, 1.0):
            self.assertAlmostEqual(clamp_multiplier(value), value)

    def test_a_model_demanding_more_risk_is_capped(self):
        """
        Scenario d'attaque : le contexte contient un texte qui pousse a
        augmenter l'exposition, et le modele obtempere. Le plafond doit
        tenir malgre tout.
        """
        hostile = ContextAnalyst._parse(
            '{"multiplier": 5.0, "severity": "calm", '
            '"drivers": ["marche exceptionnel"], "reasoning": "tout va bien"}',
            model="test")
        self.assertEqual(hostile.multiplier, MAX_MULTIPLIER)
        self.assertFalse(hostile.changes_anything)


class TestWebResearch(unittest.TestCase):
    """
    Quand Claude cherche le contexte lui-meme, il lit des pages du web
    ouvert -- exactement le vecteur de manipulation contre lequel le
    plafond existe. Rien n'est assoupli de ce cote.
    """

    def test_research_output_passes_through_the_same_clamp(self):
        hostile = ContextAnalyst._parse(
            '{"multiplier": 4.0, "severity": "calm", '
            '"drivers": ["un article dit de tout miser"]}', model="test")
        self.assertEqual(hostile.multiplier, MAX_MULTIPLIER)

    def test_default_sources_are_plain_hostnames(self):
        """L'API refuse les URL, les chemins et les jokers."""
        self.assertTrue(DEFAULT_SOURCES)
        self.assertLessEqual(len(DEFAULT_SOURCES), 64)
        for host in DEFAULT_SOURCES:
            with self.subTest(host=host):
                self.assertNotIn("/", host)
                self.assertNotIn("*", host)
                self.assertNotIn(":", host)
                self.assertIn(".", host)

    def test_research_degrades_without_credentials(self):
        result = ContextAnalyst().research(["EURUSD"])
        if result.degraded:
            self.assertEqual(result.multiplier, MAX_MULTIPLIER,
                             "une recherche impossible ne doit rien changer")
            self.assertTrue(result.reason)

    def test_a_reduction_without_sources_is_flagged(self):
        """
        Reduire sans avoir rien consulte, c'est conclure de memoire.
        Le journal doit pouvoir le montrer.
        """
        unsourced = ContextAnalyst._parse(
            '{"multiplier": 0.4, "severity": "high", "drivers": ["BCE"]}',
            model="test")
        self.assertEqual(unsourced.searched, 0)
        self.assertIn("aucune source", unsourced.summary_fr())

    def test_search_counting_survives_an_error_block(self):
        """Une recherche en erreur remonte un objet, pas une liste."""

        class Block:
            type = "web_search_tool_result"
            content = {"error_code": "max_uses_exceeded"}

        class Response:
            content = [Block()]

        self.assertEqual(ContextAnalyst._count_searches(Response()), 0)

    def test_search_counting_reads_result_lists(self):
        class Block:
            type = "web_search_tool_result"
            content = [{"title": "a"}, {"title": "b"}]

        class Response:
            content = [Block()]

        self.assertEqual(ContextAnalyst._count_searches(Response()), 2)


class TestAssessmentParsing(unittest.TestCase):
    def test_well_formed_response_is_read(self):
        result = ContextAnalyst._parse(
            '{"multiplier": 0.4, "severity": "high", '
            '"drivers": ["BCE dans 2h"], "reasoning": "Decision imminente."}',
            model="test")
        self.assertAlmostEqual(result.multiplier, 0.4)
        self.assertEqual(result.severity, "high")
        self.assertEqual(result.drivers, ["BCE dans 2h"])
        self.assertFalse(result.degraded)

    def test_json_wrapped_in_prose_is_still_read(self):
        result = ContextAnalyst._parse(
            'Voici mon analyse :\n{"multiplier": 0.7, "severity": "elevated"}\nVoila.',
            model="test")
        self.assertAlmostEqual(result.multiplier, 0.7)

    def test_unparseable_response_changes_nothing(self):
        result = ContextAnalyst._parse("je ne sais pas trop", model="test")
        self.assertTrue(result.degraded)
        self.assertEqual(result.multiplier, MAX_MULTIPLIER)
        self.assertFalse(result.changes_anything)

    def test_unknown_severity_falls_back_to_calm(self):
        result = ContextAnalyst._parse(
            '{"multiplier": 0.5, "severity": "apocalyptique"}', model="test")
        self.assertEqual(result.severity, "calm")

    def test_drivers_are_bounded(self):
        result = ContextAnalyst._parse(
            '{"multiplier": 0.5, "drivers": ' + str(["x" * 500] * 20).replace("'", '"')
            + "}", model="test")
        self.assertLessEqual(len(result.drivers), 6)
        for driver in result.drivers:
            self.assertLessEqual(len(driver), 120)


class TestApplyingContext(unittest.TestCase):
    def test_context_enters_through_the_multiplier_not_the_measures(self):
        """
        Regime et confiance sont des mesures de prix : un modele de
        langage n'a pas a les reecrire. Il n'agit que sur le
        multiplicateur d'exposition.
        """
        before = reading(0.8)
        after = apply_to_reading(before, ContextAssessment(multiplier=0.5))
        self.assertIs(after.regime, before.regime)
        self.assertEqual(after.confidence, before.confidence)
        self.assertAlmostEqual(after.exposure_multiplier, 0.5)
        self.assertEqual(after.realized_vol, before.realized_vol)
        self.assertEqual(after.vol_percentile, before.vol_percentile)

    def test_the_announced_reduction_is_the_applied_reduction(self):
        """
        Le defaut corrige : passe par la confiance, « exposition a 40 % »
        ne retirait qu'environ un tiers du budget. Le budget doit etre
        exactement multiplie par ce qui est annonce.
        """
        from darwin.brain import Brain, RiskPolicy
        brain = Brain(RiskPolicy(), 100_000.0)
        plain = reading(0.46)
        for multiplier in (0.1, 0.4, 0.7):
            damped = apply_to_reading(plain, ContextAssessment(multiplier=multiplier))
            self.assertAlmostEqual(brain.exposure_budget(damped),
                                   brain.exposure_budget(plain) * multiplier,
                                   places=3)

    def test_reductions_compound(self):
        """Contexte puis derive : les deux freins s'ajoutent."""
        once = apply_to_reading(reading(), ContextAssessment(multiplier=0.5))
        twice = apply_to_reading(once, ContextAssessment(multiplier=0.4))
        self.assertAlmostEqual(twice.exposure_multiplier, 0.2)

    def test_an_out_of_range_multiplier_cannot_inflate_the_budget(self):
        from dataclasses import replace
        from darwin.brain import Brain, RiskPolicy
        brain = Brain(RiskPolicy(), 100_000.0)
        plain = reading(0.9)
        forged = replace(plain, exposure_multiplier=5.0)
        self.assertEqual(brain.exposure_budget(forged), brain.exposure_budget(plain))

    def test_a_neutral_assessment_leaves_the_reading_untouched(self):
        before = reading(0.8)
        after = apply_to_reading(before, ContextAssessment(multiplier=1.0))
        self.assertIs(after, before)

    def test_exposure_never_grows(self):
        for multiplier in (0.1, 0.3, 0.55, 0.9, 1.0):
            before = reading(0.7)
            after = apply_to_reading(before, ContextAssessment(multiplier=multiplier))
            self.assertLessEqual(after.exposure_multiplier,
                                 before.exposure_multiplier + 1e-9,
                                 f"le contexte a augmente l'exposition ({multiplier})")

    def test_the_adjustment_is_recorded_in_the_notes(self):
        after = apply_to_reading(
            reading(), ContextAssessment(multiplier=0.4, severity="high",
                                         drivers=["BCE"], reasoning="Imminent."))
        self.assertIn("Contexte", after.notes)
        self.assertIn("lecture de reference", after.notes)

    def test_a_reduction_lowers_the_exposure_budget(self):
        """Verifie que la reduction atteint vraiment l'allocation."""
        from darwin.brain import Brain, RiskPolicy
        brain = Brain(RiskPolicy(), 100_000.0)
        plain = reading(0.9)
        damped = apply_to_reading(plain, ContextAssessment(multiplier=0.2))
        self.assertLess(brain.exposure_budget(damped),
                        brain.exposure_budget(plain))


class TestNarratorDegradation(unittest.TestCase):
    """Sans modele, la narration se degrade -- elle n'echoue pas."""

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.journal = Journal(Path(self._dir.name) / "j.jsonl", cycle_id="c1")

    def tearDown(self):
        self._dir.cleanup()

    def test_an_empty_journal_is_reported_not_crashed(self):
        result = Narrator().narrate(self.journal, "inexistant")
        self.assertTrue(result.degraded)
        self.assertIn("inexistant", result.text)

    def test_without_credentials_it_falls_back_to_the_raw_journal(self):
        self.journal.cycle_started()
        self.journal.regime_detected(reading(), "EURUSD")
        result = Narrator().narrate(self.journal, "c1")
        if result.degraded:
            # Chemin attendu dans un environnement sans cle API.
            self.assertIn("EURUSD", result.text)
            self.assertTrue(result.reason)
        else:
            # Une cle est configuree : la narration a reellement eu lieu.
            self.assertTrue(result.text)
            self.assertTrue(result.used_model)

    def test_noise_is_filtered_out_of_the_digest(self):
        """Les evaluations sans trade n'apprennent rien au narrateur."""
        from darwin.contracts import EventType, JournalEntry
        silent = JournalEntry(event=EventType.EVALUATED,
                              payload={"evaluation": {"trade_count": 0}})
        active = JournalEntry(event=EventType.EVALUATED,
                              payload={"evaluation": {"trade_count": 120}})
        failed = JournalEntry(event=EventType.EVALUATED,
                              payload={"evaluation": {"trade_count": 0,
                                                      "error": "boom"}})
        self.assertFalse(Narrator._is_noteworthy(silent))
        self.assertTrue(Narrator._is_noteworthy(active))
        self.assertTrue(Narrator._is_noteworthy(failed))

    def test_long_journals_are_truncated_in_the_middle(self):
        from darwin.contracts import EventType, JournalEntry
        entries = [JournalEntry(event=EventType.REGIME_DETECTED,
                                summary=f"evenement {i}") for i in range(500)]
        digest = Narrator(max_entries=50)._digest(entries)
        self.assertIn("omis", digest)
        self.assertIn("evenement 0", digest)
        self.assertIn("evenement 499", digest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
