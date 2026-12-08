"""
Les tests de darwin ne parlent jamais a l'API Claude.

Sans cette coupure, llm_config retrouverait la cle dans les variables
Windows et des tests censes verifier la degradation « sans cle »
feraient de vrais appels payants. On retire la cle du processus et on
interdit son rechargement, avant que le moindre module darwin ne soit
importe par les tests.
"""

import os

os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ["DARWIN_NO_KEY_AUTOLOAD"] = "1"

# Meme chose pour les identifiants de plateforme (DARWIN_<PLATEFORME>_*) :
# sinon un test qui attend « aucun identifiant » trouve les vraies cles
# du processus, echoue, et unittest les affiche en clair dans son diff.
_PLATFORMS = ("BINANCE", "MT5", "IQOPTION")
for _name in list(os.environ):
    if any(_name.startswith(f"DARWIN_{p}_") for p in _PLATFORMS):
        del os.environ[_name]

# Certains tests vident l'environnement, variable ci-dessus comprise :
# on coupe aussi la lecture du registre au niveau du module.
import darwin.credentials as _credentials  # noqa: E402

_credentials.REGISTRY_FALLBACK = False

# Le fichier d'arret du superviseur vit dans darwin_state/ : un test ne
# doit ni le lire (un vrai arret en cours ferait echouer la suite) ni
# l'ecrire (il arreterait le vrai trading).
import tempfile as _tempfile  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

import darwin.monitor as _monitor  # noqa: E402

_monitor.STOP_FILE = _Path(_tempfile.mkdtemp(prefix="darwin_tests_")) / "ARRET"
