"""
Tests de la couche d'identifiants.

Elle ne fait rien d'intelligent : elle lit, elle verifie, elle refuse.
Les tests portent donc sur les refus, et sur le fait qu'aucune valeur
ne s'echappe.
"""

import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from darwin.credentials import (  # noqa: E402
    DEFAULT_PATH,
    ENV_PREFIX,
    TEMPLATE,
    CredentialsError,
    PlatformCredentials,
    load,
    redact,
)

SAMPLE = """\
[binance]
api_key = "CLE_FACTICE_abcdefghijklmnop12345"
api_secret = "SECRET_FACTICE_zyxwvutsrq0987654"
quote_asset = "USDT"
testnet = true

[mt5]
login = 5012345
password = "mot_de_passe_factice"
server = "MetaQuotes-Demo"
"""


class TestRedaction(unittest.TestCase):
    """Un secret ne doit jamais ressortir, meme partiellement utile."""

    def test_a_secret_is_never_shown_whole(self):
        secret = "CLE_FACTICE_abcdefghijklmnop12345"
        shown = redact(secret)
        self.assertNotIn(secret, shown)
        self.assertNotIn(secret[:8], shown)
        self.assertIn(str(len(secret)), shown)

    def test_only_the_last_two_characters_leak(self):
        """Assez pour reconnaitre une mauvaise cle, pas pour s'en servir."""
        self.assertTrue(redact("abcdefghij").endswith("ij (10 caracteres)"))

    def test_absence_is_stated_plainly(self):
        self.assertEqual(redact(None), "(absent)")
        self.assertEqual(redact(""), "(absent)")

    def test_a_suspiciously_short_value_is_called_out(self):
        self.assertIn("trop court", redact("abc"))

    def test_description_redacts_every_secret_shaped_field(self):
        creds = PlatformCredentials("test", {
            "api_key": "AAAAAAAAAAAAAAAA",
            "api_secret": "BBBBBBBBBBBBBBBB",
            "password": "CCCCCCCCCCCCCCCC",
            "token": "DDDDDDDDDDDDDDDD",
            "server": "MetaQuotes-Demo",
        })
        text = "\n".join(creds.describe())
        for secret in ("AAAAAAAAAAAAAAAA", "BBBBBBBBBBBBBBBB",
                       "CCCCCCCCCCCCCCCC", "DDDDDDDDDDDDDDDD"):
            self.assertNotIn(secret, text)
        # Ce qui n'est pas un secret reste lisible : sinon on ne peut
        # pas diagnostiquer un mauvais serveur.
        self.assertIn("MetaQuotes-Demo", text)


class TestFileProtection(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "credentials.toml"
        self.path.write_text(SAMPLE, encoding="utf-8")

    def tearDown(self):
        self._dir.cleanup()

    @unittest.skipIf(os.name == "nt", "modele de droits different sur Windows")
    def test_a_world_readable_file_is_refused(self):
        """Sur une machine partagee, un `cat` suffirait a tout prendre."""
        self.path.chmod(0o644)
        with self.assertRaises(CredentialsError) as caught:
            load("binance", self.path)
        self.assertIn("chmod 600", str(caught.exception))

    @unittest.skipIf(os.name == "nt", "modele de droits different sur Windows")
    def test_a_group_readable_file_is_refused(self):
        self.path.chmod(0o640)
        with self.assertRaises(CredentialsError):
            load("binance", self.path)

    @unittest.skipIf(os.name == "nt", "modele de droits different sur Windows")
    def test_a_private_file_is_accepted(self):
        self.path.chmod(0o600)
        creds = load("binance", self.path)
        self.assertEqual(creds.get("quote_asset"), "USDT")

    def test_a_missing_file_is_not_an_error(self):
        """Tout peut venir de l'environnement : l'absence est normale."""
        creds = load("binance", Path(self._dir.name) / "absent.toml")
        self.assertEqual(creds.values, {})

    def test_an_unreadable_file_does_not_leak_its_contents(self):
        broken = Path(self._dir.name) / "casse.toml"
        broken.write_text('[binance]\napi_key = "SECRET_QUI_NE_DOIT_PAS_FUIR"\n'
                          'ceci nest pas du toml\n', encoding="utf-8")
        broken.chmod(0o600)
        with self.assertRaises(CredentialsError) as caught:
            load("binance", broken)
        self.assertNotIn("SECRET_QUI_NE_DOIT_PAS_FUIR", str(caught.exception))


class TestLoading(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.path = Path(self._dir.name) / "credentials.toml"
        self.path.write_text(SAMPLE, encoding="utf-8")
        self.path.chmod(0o600)
        self._saved = {k: v for k, v in os.environ.items()
                       if k.startswith(ENV_PREFIX)}
        for key in self._saved:
            del os.environ[key]

    def tearDown(self):
        for key in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
            del os.environ[key]
        os.environ.update(self._saved)
        self._dir.cleanup()

    def test_the_environment_wins_over_the_file(self):
        os.environ[f"{ENV_PREFIX}_BINANCE_API_KEY"] = "VENANT_DE_L_ENVIRONNEMENT"
        creds = load("binance", self.path)
        self.assertEqual(creds.get("api_key"), "VENANT_DE_L_ENVIRONNEMENT")
        # Ce que l'environnement ne dit pas vient toujours du fichier.
        self.assertEqual(creds.get("quote_asset"), "USDT")

    def test_sandbox_is_the_default_when_nothing_says_otherwise(self):
        """Il faut une affirmation explicite pour engager de l'argent."""
        empty = Path(self._dir.name) / "vide.toml"
        empty.write_text("[binance]\napi_key = \"x\"\n", encoding="utf-8")
        empty.chmod(0o600)
        self.assertTrue(load("binance", empty).sandbox)

    def test_leaving_the_sandbox_requires_saying_so(self):
        real = Path(self._dir.name) / "reel.toml"
        real.write_text('[binance]\napi_key = "x"\ntestnet = false\n',
                        encoding="utf-8")
        real.chmod(0o600)
        creds = load("binance", real)
        self.assertFalse(creds.sandbox)
        self.assertIn("REEL", "\n".join(creds.describe()))

    def test_environment_can_leave_the_sandbox_too(self):
        os.environ[f"{ENV_PREFIX}_BINANCE_TESTNET"] = "false"
        self.assertFalse(load("binance", self.path).sandbox)

    def test_missing_fields_are_named_with_how_to_set_them(self):
        empty = Path(self._dir.name) / "vide.toml"
        empty.write_text("[binance]\n", encoding="utf-8")
        empty.chmod(0o600)
        creds = load("binance", empty)
        with self.assertRaises(CredentialsError) as caught:
            creds.require("api_key", "api_secret")
        message = str(caught.exception)
        self.assertIn("api_key", message)
        self.assertIn(f"{ENV_PREFIX}_BINANCE_API_KEY", message)

    def test_mt5_fields_are_read(self):
        creds = load("mt5", self.path)
        self.assertEqual(creds.get("login"), "5012345")
        self.assertEqual(creds.get("server"), "MetaQuotes-Demo")


class TestTemplate(unittest.TestCase):
    def test_the_template_ships_no_real_value(self):
        for line in TEMPLATE.splitlines():
            if "=" not in line or line.strip().startswith("#"):
                continue
            value = line.split("=", 1)[1]
            value = value.split("#", 1)[0].strip()      # commentaire en fin de ligne
            self.assertIn(value, ('""', "0", "true", "false", '"USDT"'),
                          f"le modele ne doit contenir aucune vraie valeur : {line}")

    def test_the_template_warns_against_committing(self):
        self.assertIn("NE JAMAIS COMMITER", TEMPLATE)

    def test_the_template_defaults_to_the_sandbox(self):
        self.assertIn("testnet = true", TEMPLATE)

    def test_the_default_path_sits_outside_the_repository(self):
        """Un `git add -A` distrait ne doit pas pouvoir le publier."""
        self.assertNotIn(str(_ROOT), str(DEFAULT_PATH))


if __name__ == "__main__":
    unittest.main(verbosity=2)
