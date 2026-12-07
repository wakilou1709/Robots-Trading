"""
windows_setup.py - Verifier qu'une machine Windows est prete
=============================================================

Lecture seule. N'installe rien, ne modifie rien, ne se connecte a aucun
courtier. Dit ce qui manque et comment le combler.

A lancer en premier sur la machine Windows :

    python -m darwin.windows_setup

Chaque controle repond par OUI, NON ou SANS OBJET, avec le remede quand
il manque quelque chose. Un NON bloquant arrete le compte a rebours :
inutile de continuer plus loin tant qu'il n'est pas leve.
"""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

OK, KO, NA = "OK", "MANQUE", "s.o."

# Les couleurs ANSI ne s'affichent pas partout sous Windows ; on les
# desactive hors terminal capable plutot que de polluer la sortie.
_COLOUR = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
BOLD = "\033[1m" if _COLOUR else ""
DIM = "\033[2m" if _COLOUR else ""
RESET = "\033[0m" if _COLOUR else ""
GREEN = "\033[32m" if _COLOUR else ""
RED = "\033[31m" if _COLOUR else ""
YELLOW = "\033[33m" if _COLOUR else ""


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""
    remedy: str = ""
    blocking: bool = False

    @property
    def passed(self) -> bool:
        return self.status in (OK, NA)


def _python_version() -> Check:
    major, minor = sys.version_info[:2]
    good = (major, minor) >= (3, 10)
    return Check(
        "Python 3.10 ou plus",
        OK if good else KO,
        f"{major}.{minor}.{sys.version_info[2]} ({sys.executable})",
        remedy="Installer depuis python.org, en cochant « Add python.exe to PATH ».",
        blocking=not good)


def _on_windows() -> Check:
    system = platform.system()
    return Check(
        "Systeme Windows",
        OK if system == "Windows" else NA,
        f"{system} {platform.release()}",
        remedy=("MetaTrader5 n'existe qu'en version Windows. Les autres "
                "controles restent valables ailleurs."))


def _package(module: str, label: str, remedy: str,
             blocking: bool = False) -> Check:
    try:
        imported = importlib.import_module(module)
        version = getattr(imported, "__version__", "?")
        return Check(label, OK, f"version {version}")
    except ImportError:
        return Check(label, KO, remedy=remedy, blocking=blocking)


def _mt5_terminal() -> Check:
    """
    Le paquet se connecte au TERMINAL, pas au courtier. Sans terminal
    lance, rien ne fonctionne, et l'erreur renvoyee est peu parlante.
    """
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return Check("Terminal MT5 joignable", NA,
                     "paquet MetaTrader5 absent — controle precedent")

    try:
        if not mt5.initialize():
            return Check(
                "Terminal MT5 joignable", KO,
                f"initialize() refuse : {mt5.last_error()}",
                remedy=("Lancer le terminal MetaTrader 5, s'y connecter, puis "
                        "Outils > Options > Expert Advisors > cocher « Autoriser "
                        "le trading algorithmique »."),
                blocking=True)
        account = mt5.account_info()
        mt5.shutdown()
        if account is None:
            return Check("Terminal MT5 joignable", KO,
                         "terminal ouvert mais aucun compte connecte",
                         remedy="Se connecter a un compte dans le terminal.",
                         blocking=True)
        kind = "DEMONSTRATION" if getattr(account, "trade_mode", 0) == 0 else "REEL"
        return Check("Terminal MT5 joignable", OK,
                     f"{account.login} @ {account.server} — compte {kind}")
    except Exception as exc:                          # noqa: BLE001
        return Check("Terminal MT5 joignable", KO, str(exc)[:70],
                     remedy="Verifier que le terminal tourne.", blocking=True)


def _git_lfs() -> Check:
    if shutil.which("git-lfs") or shutil.which("git"):
        try:
            out = subprocess.run(["git", "lfs", "version"], capture_output=True,
                                 text=True, timeout=15)
            if out.returncode == 0:
                return Check("Git LFS", OK, out.stdout.strip()[:50])
        except Exception:                             # noqa: BLE001
            pass
    return Check("Git LFS", KO,
                 remedy=("Installer depuis git-lfs.com, puis dans le depot : "
                         "git lfs install && git lfs pull --include='ML/data/**'"))


def _data_present() -> Check:
    root = Path(__file__).resolve().parents[1] / "ML" / "data" / "training"
    if not root.exists():
        return Check("Donnees de marche", KO, f"{root} absent",
                     remedy="git lfs pull --include='ML/data/**'")
    resolved = [p for p in root.glob("labeled_*.parquet")
                if p.stat().st_size > 10_000]
    pointers = [p for p in root.glob("labeled_*.parquet")
                if p.stat().st_size <= 10_000]
    if not resolved:
        return Check("Donnees de marche", KO,
                     f"{len(pointers)} fichier(s), tous des pointeurs Git LFS",
                     remedy="git lfs pull --include='ML/data/**'",
                     blocking=True)
    detail = f"{len(resolved)} marche(s) disponible(s)"
    if pointers:
        detail += f", {len(pointers)} encore en pointeur"
    return Check("Donnees de marche", OK, detail)


def _credentials() -> Check:
    try:
        from darwin.credentials import DEFAULT_PATH, load
    except ImportError as exc:
        return Check("Identifiants", KO, str(exc)[:60])

    configured = []
    for platform_name in ("binance", "mt5"):
        try:
            creds = load(platform_name)
            if creds.values:
                mode = "demo" if creds.sandbox else "REEL"
                configured.append(f"{platform_name} ({mode})")
        except Exception as exc:                      # noqa: BLE001
            return Check("Identifiants", KO, str(exc).splitlines()[0][:70],
                         remedy=f"Corriger {DEFAULT_PATH}")

    if not configured:
        return Check("Identifiants", KO, "aucune plateforme configuree",
                     remedy=("python -m darwin.credentials --template > "
                             f"{DEFAULT_PATH}  puis remplir le fichier"))
    return Check("Identifiants", OK, ", ".join(configured))


def _anthropic_key() -> Check:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return Check("Cle Anthropic", OK, "variable d'environnement definie")
    return Check("Cle Anthropic", KO,
                 "absente — narrateur, contexte et pilote seront inactifs",
                 remedy=("setx ANTHROPIC_API_KEY \"...\" puis rouvrir le "
                         "terminal. Sans elle le systeme tourne, mais sans "
                         "second regard sur les ordres."))


def _java() -> Check:
    if not shutil.which("java"):
        return Check("Java 21 (cerveau Spring Boot)", KO,
                     remedy=("Optionnel. Installer un JDK 21 pour faire tourner "
                             "brain-service ; la boucle Python s'en passe."))
    try:
        out = subprocess.run(["java", "-version"], capture_output=True,
                             text=True, timeout=15)
        # java -version ecrit sur stderr, precede le cas echeant des
        # JAVA_TOOL_OPTIONS de l'environnement : on garde la ligne qui
        # porte reellement la version.
        lines = (out.stderr or out.stdout).splitlines()
        line = next((l for l in lines if "version" in l.lower()
                     and "options" not in l.lower()), lines[0] if lines else "")
        return Check("Java 21 (cerveau Spring Boot)", OK, line.strip()[:60])
    except Exception:                                 # noqa: BLE001
        return Check("Java 21 (cerveau Spring Boot)", KO)


CHECKS: List[Callable[[], Check]] = [
    _python_version,
    _on_windows,
    lambda: _package("numpy", "numpy", "pip install numpy", blocking=True),
    lambda: _package("pandas", "pandas", "pip install pandas", blocking=True),
    lambda: _package("pyarrow", "pyarrow", "pip install pyarrow", blocking=True),
    lambda: _package("sklearn", "scikit-learn", "pip install scikit-learn",
                     blocking=True),
    lambda: _package("MetaTrader5", "paquet MetaTrader5",
                     "pip install MetaTrader5  (Windows uniquement)"),
    lambda: _package("binance", "python-binance", "pip install python-binance"),
    lambda: _package("anthropic", "SDK anthropic", "pip install anthropic"),
    _mt5_terminal,
    _git_lfs,
    _data_present,
    _credentials,
    _anthropic_key,
    _java,
]


def run() -> int:
    print(f"\n{BOLD}  darwin — la machine est-elle prete ?{RESET}\n")

    results = []
    for check in CHECKS:
        try:
            results.append(check())
        except Exception as exc:                      # noqa: BLE001
            results.append(Check("controle", KO, f"a echoue : {exc}"[:70]))

    width = max(len(r.name) for r in results) + 2
    for row in results:
        colour = GREEN if row.status == OK else (DIM if row.status == NA else
                                                 (RED if row.blocking else YELLOW))
        print(f"  {row.name:<{width}}{colour}{row.status:<8}{RESET}"
              f"{DIM}{row.detail}{RESET}")

    missing = [r for r in results if not r.passed]
    blocking = [r for r in missing if r.blocking]

    if missing:
        print(f"\n{BOLD}  a combler{RESET}")
        for row in missing:
            tag = f"{RED}bloquant{RESET}" if row.blocking else f"{YELLOW}optionnel{RESET}"
            print(f"\n  [{tag}] {row.name}")
            if row.remedy:
                for line in row.remedy.split(". "):
                    if line.strip():
                        print(f"      {line.strip().rstrip('.')}.")

    print(f"\n{BOLD}  {'─' * 60}{RESET}")
    if blocking:
        print(f"  {RED}{len(blocking)} point(s) bloquant(s).{RESET} "
              f"Les lever avant d'aller plus loin.\n")
        return 1

    print(f"  {GREEN}Rien de bloquant.{RESET} Suite, dans l'ordre :\n")
    print(f"    1. python -m darwin.platforms --check mt5      "
          f"{DIM}lecture seule{RESET}")
    print(f"    2. python -m darwin.run_cycle --symbol USDJPY --timeframe H4 \\")
    print(f"         --generations 8 --population 40 --overlap 0.5")
    print(f"       {DIM}dry_run actif par defaut : rien ne part{RESET}")
    print(f"    3. relire le journal, puis armer sur un compte de demonstration")
    print(f"    4. python -m darwin.monitor --platform mt5 --interval 60")
    print(f"       {DIM}le superviseur coupe tout seul si ca derape{RESET}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
