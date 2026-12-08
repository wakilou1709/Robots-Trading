"""
credentials.py - Les identifiants, et ce qu'on en fait
=======================================================

Ce module ne stocke rien et ne transmet rien. Il lit des identifiants
la ou l'operateur les a mis, verifie que l'endroit est sur, et refuse
de continuer quand il ne l'est pas.

OU METTRE SES IDENTIFIANTS
---------------------------
Deux sources, dans cet ordre de priorite :

  1. Variables d'environnement -- a preferer. Rien sur le disque.
         export DARWIN_BINANCE_API_KEY=...
         export DARWIN_BINANCE_API_SECRET=...

  2. Un fichier TOML, hors du depot par defaut :
         ~/.config/darwin/credentials.toml

Le fichier doit etre lisible par son proprietaire SEUL (chmod 600).
Un fichier plus permissif est refuse : sur une machine partagee, un
`cat` suffirait a tout prendre.

CE QUI N'EST JAMAIS FAIT ICI
-----------------------------
  - aucune valeur n'est journalisee, affichee ou renvoyee dans un
    message d'erreur -- seulement sa presence et sa longueur ;
  - rien n'est ecrit : le fichier est cree par l'operateur, pas par le
    programme ;
  - aucun identifiant ne part vers le service Spring Boot ni dans le
    journal de darwin.

LE COMPTE DE DEMONSTRATION N'EST PAS UNE FORMALITE
---------------------------------------------------
`testnet` et `demo` valent VRAI par defaut. Passer en reel se fait
explicitement, et la verification le repete a chaque lancement.
"""

from __future__ import annotations

import logging
import os
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

#: Emplacement par defaut du fichier. Hors du depot, pour qu'un
#: `git add -A` distrait ne puisse pas le publier.
DEFAULT_PATH = Path.home() / ".config" / "darwin" / "credentials.toml"

#: Prefixe des variables d'environnement.
ENV_PREFIX = "DARWIN"


class CredentialsError(RuntimeError):
    """Identifiants absents, incomplets ou mal proteges."""


def redact(value: Optional[str]) -> str:
    """
    Represente un secret sans le reveler.

    Montre la longueur et les deux derniers caracteres : assez pour
    reconnaitre « j'ai colle la mauvaise cle », pas assez pour s'en
    servir.
    """
    if not value:
        return "(absent)"
    if len(value) <= 4:
        return f"(trop court : {len(value)} caracteres)"
    return f"{'•' * 8}{value[-2:]} ({len(value)} caracteres)"


def _check_file_permissions(path: Path) -> None:
    """
    Refuse un fichier que d'autres peuvent lire.

    Sur une machine partagee ou un serveur, un fichier en 644 est
    lisible par tout compte local. Le verifier coute une ligne et evite
    la fuite la plus banale qui soit.
    """
    if os.name == "nt":
        return                                 # Windows a un autre modele de droits

    mode = path.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH | stat.S_IWGRP | stat.S_IWOTH):
        raise CredentialsError(
            f"{path} est lisible par d'autres comptes ({oct(mode & 0o777)}).\n"
            f"Corriger avec :  chmod 600 {path}")


def _load_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    _check_file_permissions(path)

    if sys.version_info >= (3, 11):
        import tomllib
    else:                                      # pragma: no cover
        try:
            import tomli as tomllib            # type: ignore[no-redef]
        except ImportError as exc:
            raise CredentialsError(
                "lecture TOML indisponible : pip install tomli") from exc

    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except Exception as exc:                   # noqa: BLE001
        # Surtout ne pas inclure le contenu dans l'erreur.
        raise CredentialsError(f"{path} est illisible : {type(exc).__name__}") from exc


#: Interrupteur de la lecture du registre. Les tests le coupent ici, en
#: plus de DARWIN_NO_KEY_AUTOLOAD : certains tests vident l'environnement
#: (et donc la variable), et liraient alors les VRAIES cles du registre.
REGISTRY_FALLBACK = True


def windows_user_env(name: str) -> Optional[str]:
    """
    Lit une variable utilisateur Windows directement dans le registre.

    Une variable ajoutee avec setx / les parametres Windows n'est vue que
    des programmes lances APRES son ajout : un terminal, un IDE ou un
    service deja ouverts la ratent. La lire dans HKCU\\Environment evite
    de devoir tout relancer, sans recopier le secret sur disque.

    Coupe par DARWIN_NO_KEY_AUTOLOAD (les tests l'activent : une suite de
    tests ne doit jamais trouver de vrais identifiants).
    """
    if (os.name != "nt" or not REGISTRY_FALLBACK
            or os.environ.get("DARWIN_NO_KEY_AUTOLOAD")):
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _from_env(platform: str, key: str) -> Optional[str]:
    name = f"{ENV_PREFIX}_{platform.upper()}_{key.upper()}"
    return os.environ.get(name) or windows_user_env(name)


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "oui", "on")


@dataclass
class PlatformCredentials:
    """Ce qu'il faut pour joindre une plateforme, et rien de plus."""

    platform: str
    values: Dict[str, Any] = field(default_factory=dict)

    #: Faux signifie argent reel. Vrai par defaut, partout.
    sandbox: bool = True

    def get(self, key: str) -> Optional[str]:
        value = self.values.get(key)
        return str(value) if value is not None else None

    def require(self, *keys: str) -> None:
        missing = [k for k in keys if not self.values.get(k)]
        if missing:
            raise CredentialsError(
                f"identifiants {self.platform} incomplets : "
                f"{', '.join(missing)} manquant(s).\n"
                f"Les definir via les variables d'environnement "
                f"{', '.join(f'{ENV_PREFIX}_{self.platform.upper()}_{k.upper()}' for k in missing)}\n"
                f"ou dans {DEFAULT_PATH} sous [{self.platform}].")

    def describe(self) -> List[str]:
        """Ce qui est configure, sans jamais montrer une valeur."""
        lines = []
        for key in sorted(self.values):
            value = self.values[key]
            if any(secret in key.lower()
                   for secret in ("secret", "password", "key", "token", "pass")):
                lines.append(f"    {key:<12} {redact(str(value))}")
            else:
                lines.append(f"    {key:<12} {value}")
        lines.append(f"    {'mode':<12} "
                     f"{'DEMONSTRATION' if self.sandbox else 'REEL — argent engage'}")
        return lines


def load(platform: str, path: Optional[Path] = None) -> PlatformCredentials:
    """
    Charge les identifiants d'une plateforme.

    L'environnement prime sur le fichier : c'est ce qui permet de
    surcharger ponctuellement sans editer quoi que ce soit, et de ne
    rien poser sur disque en production.
    """
    file_path = Path(path) if path else DEFAULT_PATH
    section = _load_file(file_path).get(platform, {})
    if not isinstance(section, dict):
        raise CredentialsError(f"[{platform}] doit etre une section dans {file_path}")

    fields = {
        "binance": ("api_key", "api_secret", "quote_asset", "symbols"),
        "mt5": ("login", "password", "server", "path"),
        "iqoption": ("email", "password", "assets"),
    }.get(platform, tuple(section))

    values: Dict[str, Any] = {}
    for key in fields:
        from_env = _from_env(platform, key)
        value = from_env if from_env is not None else section.get(key)
        if value is not None and value != "":
            values[key] = value

    # Le bac a sable est le defaut, et il faut une affirmation explicite
    # pour en sortir -- pas une absence de configuration.
    sandbox_raw = _from_env(platform, "testnet")
    if sandbox_raw is None:
        sandbox_raw = section.get("testnet", section.get("demo"))
    sandbox = _as_bool(sandbox_raw, default=True)

    return PlatformCredentials(platform=platform, values=values, sandbox=sandbox)


def doctor(path: Optional[Path] = None) -> int:
    """
    Dit ce qui est configure et ce qui manque, sans rien reveler.

    Ne se connecte a rien : c'est une inspection locale. La connexion
    se verifie avec `python3 -m darwin.platforms --check <plateforme>`.
    """
    file_path = Path(path) if path else DEFAULT_PATH
    print(f"\n=== identifiants darwin ===\n")
    print(f"  fichier : {file_path}")

    if not file_path.exists():
        print(f"            absent — c'est normal si tout passe par "
              f"l'environnement\n")
    else:
        try:
            _check_file_permissions(file_path)
            print(f"            present, droits corrects\n")
        except CredentialsError as exc:
            print(f"            {exc}\n")
            return 1

    problems = 0
    for platform, required in (("binance", ("api_key", "api_secret")),
                               ("mt5", ("login", "password", "server")),
                               ("iqoption", ("email", "password"))):
        print(f"  [{platform}]")
        try:
            creds = load(platform, file_path)
        except CredentialsError as exc:
            print(f"    {exc}\n")
            problems += 1
            continue

        if not creds.values:
            print(f"    non configure\n")
            continue

        for line in creds.describe():
            print(line)
        try:
            creds.require(*required)
        except CredentialsError as exc:
            print(f"    INCOMPLET : {str(exc).splitlines()[0]}")
            problems += 1
        if not creds.sandbox:
            print(f"    ATTENTION : mode REEL. Les ordres engageront de l'argent.")
        print()

    print("  Aucune valeur n'est affichee ni journalisee.")
    print("  Verifier la connexion : python3 -m darwin.platforms --check <plateforme>\n")
    return 1 if problems else 0


TEMPLATE = """\
# Identifiants darwin — NE JAMAIS COMMITER CE FICHIER
#
# Emplacement attendu : ~/.config/darwin/credentials.toml
# Droits exiges        : chmod 600
#
# Les variables d'environnement priment sur ce fichier :
#   DARWIN_BINANCE_API_KEY, DARWIN_BINANCE_API_SECRET, DARWIN_BINANCE_TESTNET
#   DARWIN_MT5_LOGIN, DARWIN_MT5_PASSWORD, DARWIN_MT5_SERVER
#   DARWIN_IQOPTION_EMAIL, DARWIN_IQOPTION_PASSWORD, DARWIN_IQOPTION_TESTNET

[binance]
# Cles du TESTNET (testnet.binance.vision) — distinctes des cles reelles.
# Sur le compte reel, n'activer QUE la lecture et le trading spot.
# Ne jamais activer les retraits. Restreindre a une adresse IP.
api_key = ""
api_secret = ""
quote_asset = "USDT"
# Paires que darwin a le droit de gerer, separees par des virgules.
# Tout le reste du compte lui est invisible et n'est JAMAIS touche.
# Ne detiens pas ces actifs a titre perso sur le meme compte : au
# comptant, rien ne distingue « ton » BTC de celui de darwin.
# Exemple : symbols = "BTCUSDT,ETHUSDT"
symbols = ""
testnet = true          # false engage de l'argent reel

[mt5]
# Le paquet MetaTrader5 se connecte au TERMINAL, pas au courtier.
# Le terminal doit tourner, et le trading algorithmique y etre autorise.
login = 0               # numero de compte de DEMONSTRATION
password = ""
server = ""             # ex. "MetaQuotes-Demo"
testnet = true          # purement declaratif ici : c'est le compte qui decide

[iqoption]
# Preferer les variables d'environnement (setx) : ce fichier ne doit
# JAMAIS entrer dans git. Un mot de passe commite dans un depot public
# est lisible par tous, historique compris.
email = ""
password = ""
# Paires sur lesquelles darwin peut parier. Exemple : assets = "EURUSD,GBPUSD"
assets = ""
testnet = true            # true = compte PRACTICE ; false = argent reel
"""


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspecte les identifiants configures, sans rien reveler.")
    parser.add_argument("--path", type=Path, default=None)
    parser.add_argument("--template", action="store_true",
                        help="affiche un modele de fichier a remplir soi-meme")
    args = parser.parse_args()

    if args.template:
        print(TEMPLATE)
        print(f"# Enregistrer dans {DEFAULT_PATH}, puis : chmod 600 "
              f"{DEFAULT_PATH}", file=sys.stderr)
        return 0

    logging.basicConfig(level=logging.WARNING)
    return doctor(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
