"""
monitor.py - Le superviseur : suivre, et pouvoir arreter
=========================================================

Un tableau de bord regarde. Un superviseur agit. Celui-ci lit le compte
a intervalle regulier, le compare au plan en vigueur, et quand quelque
chose derape il coupe -- sans attendre qu'un humain se reveille.

LA MEME ASYMETRIE QUE PARTOUT AILLEURS
---------------------------------------
Le superviseur ne peut QUE reduire l'activite : lever l'arret
d'urgence, desserrer un plafond, rouvrir une position, rien de tout
cela ne lui est possible. Au pire il arrete a tort et coute une
occasion ; il ne peut pas engager davantage par erreur.

Remettre en marche est une decision humaine, prise en regardant le
journal.

CE QU'IL SURVEILLE
-------------------
  drawdown        perte depuis le plus haut : le seul critere qui
                  justifie de tout couper sans discuter
  position fantome une position que darwin n'a pas ouverte -- soit une
                  intervention manuelle, soit un bug, les deux
                  meritent qu'on s'arrete pour regarder
  derive          l'ecart entre le plan et la realite s'installe au
                  lieu de se resorber
  plan perime     plus aucun cycle depuis trop longtemps : le cerveau
                  est mort et les positions courent sans pilote
  courtier muet   plusieurs lectures de compte echouees d'affilee
  emballement     trop d'ordres sur une fenetre courte

Usage :
    python3 -m darwin.monitor --platform paper --interval 60
    python3 -m darwin.monitor --platform binance --once
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.broker import AccountSnapshot, Broker, ExecutionGuards
from darwin.contracts import Allocation, EventType
from darwin.journal import Journal

logger = logging.getLogger(__name__)

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"


class Severity(str, Enum):
    INFO = "info"
    WARNING = "avertissement"
    CRITICAL = "critique"          # declenche l'arret


@dataclass
class Finding:
    """Quelque chose que le superviseur a remarque."""
    severity: Severity
    kind: str
    message: str
    detail: Dict[str, object] = field(default_factory=dict)

    @property
    def stops_trading(self) -> bool:
        return self.severity is Severity.CRITICAL


@dataclass
class WatchLimits:
    """
    Les seuils du superviseur.

    Volontairement plus serres que ceux de l'execution : le superviseur
    est la deuxieme ligne, il doit se declencher avant que la premiere
    ne soit depassee.
    """

    #: Perte depuis le plus haut au-dela de laquelle on coupe tout.
    max_drawdown: float = 0.15

    #: Perte sur une seule journee au-dela de laquelle on coupe.
    max_daily_loss: float = 0.05

    #: Ecart tolere entre la part visee et la part reelle.
    max_drift: float = 0.05

    #: Nombre de cycles consecutifs ou une derive peut persister avant
    #: qu'elle ne devienne un probleme. Une derive passagere est
    #: normale -- les prix bougent entre deux cycles.
    drift_patience: int = 3

    #: Sans nouveau plan depuis ce delai, le cerveau est considere mort.
    max_plan_age_seconds: float = 3600.0

    #: Lectures de compte echouees d'affilee avant de couper.
    max_broker_failures: int = 3

    #: Positions ouvertes au-dela desquelles on soupconne un emballement.
    max_positions: int = 12


class Notifier:
    """
    Achemine les constats. Chaque canal est optionnel et ne doit jamais
    faire echouer la surveillance : une alerte perdue est un probleme,
    un superviseur tombe en est un pire.
    """

    def __init__(self, journal: Optional[Journal] = None,
                 telegram: bool = True, console: bool = True):
        self.journal = journal
        self.console = console
        self._telegram = None
        if telegram:
            self._telegram = self._load_telegram()

    @staticmethod
    def _load_telegram():
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ML"))
            from smart_ai.telegram_alerts import TelegramAlertsSystem
            system = TelegramAlertsSystem()
            return system if getattr(system, "enabled", False) else None
        except Exception as exc:                      # noqa: BLE001
            logger.info("alertes Telegram indisponibles : %s", exc)
            return None

    @property
    def telegram_ready(self) -> bool:
        return self._telegram is not None

    def send(self, finding: Finding) -> None:
        if self.console:
            colour = {Severity.CRITICAL: RED, Severity.WARNING: YELLOW,
                      Severity.INFO: DIM}[finding.severity]
            print(f"  {colour}[{finding.severity.value}] {finding.message}{RESET}",
                  flush=True)

        if self.journal is not None:
            try:
                event = (EventType.ANOMALY if finding.severity is not Severity.INFO
                         else EventType.CYCLE_STARTED)
                self.journal.record(event, finding.message,
                                    kind=finding.kind, severity=finding.severity.value,
                                    **finding.detail)
            except Exception as exc:                  # noqa: BLE001
                logger.warning("journalisation impossible : %s", exc)

        if self._telegram is not None and finding.severity is not Severity.INFO:
            try:
                prefix = "ARRET" if finding.stops_trading else "Attention"
                self._telegram.send_message(f"[darwin / {prefix}] {finding.message}")
            except Exception as exc:                  # noqa: BLE001
                logger.warning("alerte Telegram non envoyee : %s", exc)


#: Fichier d'arret partage. Le superviseur et la boucle de trading sont
#: deux processus : un drapeau en memoire ne passe pas de l'un a l'autre.
#: Tant que ce fichier existe, darwin.trade n'envoie rien. Le supprimer
#: est la remise en marche manuelle, apres lecture du journal.
STOP_FILE = Path(__file__).resolve().parents[1] / "darwin_state" / "ARRET"


def stop_reason(path: Optional[Path] = None) -> Optional[str]:
    """La raison de l'arret en cours, ou None si rien n'est arrete."""
    path = Path(path) if path else STOP_FILE
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or "arret sans raison consignee"
    except OSError:
        return "fichier d'arret illisible"


class Monitor:
    """
    Surveille un compte et coupe quand il le faut.

    Le superviseur ne connait du plan que ce qu'on lui donne : il ne le
    recalcule pas et ne decide jamais d'ouvrir quoi que ce soit.
    """

    def __init__(self, broker: Broker,
                 guards: ExecutionGuards,
                 limits: Optional[WatchLimits] = None,
                 notifier: Optional[Notifier] = None,
                 journal: Optional[Journal] = None,
                 stop_file: Optional[Path] = None):
        self.broker = broker
        #: Ou ecrire l'arret pour qu'il atteigne la boucle de trading.
        #: None (tests, usages internes) : l'arret reste en memoire.
        self.stop_file = Path(stop_file) if stop_file else None
        self.guards = guards
        self.limits = limits or WatchLimits()
        self.notifier = notifier or Notifier(journal=journal)

        self.peak_equity: float = 0.0
        self.day_open_equity: float = 0.0
        self.day_stamp: str = ""
        self.broker_failures: int = 0
        self.drift_streak: Dict[str, int] = {}
        self.known_symbols: set = set()
        self.stopped_reason: str = ""

    # -- l'arret -----------------------------------------------------------

    def stop(self, reason: str) -> None:
        """
        Coupe. Irreversible depuis ce module : seule une intervention
        humaine remet le systeme en marche, apres lecture du journal.
        """
        if self.guards.kill_switch:
            return
        self.guards.kill_switch = True
        self.stopped_reason = reason
        if self.stop_file is not None:
            try:
                self.stop_file.parent.mkdir(parents=True, exist_ok=True)
                self.stop_file.write_text(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} {reason}\n",
                    encoding="utf-8")
            except OSError as exc:
                logger.error("fichier d'arret non ecrit (%s) : la boucle de "
                             "trading ne sera PAS arretee", exc)
        self.notifier.send(Finding(
            Severity.CRITICAL, "arret",
            f"TRADING ARRETE : {reason}. Remise en marche manuelle "
            f"uniquement, apres lecture du journal.",
            {"reason": reason}))

    @property
    def is_stopped(self) -> bool:
        return self.guards.kill_switch

    # -- les controles ------------------------------------------------------

    def _check_drawdown(self, account: AccountSnapshot) -> List[Finding]:
        findings: List[Finding] = []
        self.peak_equity = max(self.peak_equity, account.equity)
        if self.peak_equity <= 0:
            return findings

        drawdown = 1.0 - account.equity / self.peak_equity
        if drawdown >= self.limits.max_drawdown:
            findings.append(Finding(
                Severity.CRITICAL, "drawdown",
                f"Drawdown de {drawdown:.1%} depuis le plus haut "
                f"({self.peak_equity:,.0f} -> {account.equity:,.0f}), "
                f"au-dela de la limite de {self.limits.max_drawdown:.0%}.",
                {"drawdown": round(drawdown, 4), "peak": self.peak_equity,
                 "equity": account.equity}))
        elif drawdown >= self.limits.max_drawdown * 0.7:
            findings.append(Finding(
                Severity.WARNING, "drawdown",
                f"Drawdown de {drawdown:.1%}, approche de la limite de "
                f"{self.limits.max_drawdown:.0%}.",
                {"drawdown": round(drawdown, 4)}))
        return findings

    def _check_daily_loss(self, account: AccountSnapshot) -> List[Finding]:
        stamp = time.strftime("%Y-%m-%d", time.gmtime(account.read_at))
        if stamp != self.day_stamp:
            self.day_stamp = stamp
            self.day_open_equity = account.equity
            return []

        if self.day_open_equity <= 0:
            return []

        loss = 1.0 - account.equity / self.day_open_equity
        if loss >= self.limits.max_daily_loss:
            return [Finding(
                Severity.CRITICAL, "perte_journaliere",
                f"Perte de {loss:.1%} sur la journee, au-dela de la limite "
                f"de {self.limits.max_daily_loss:.0%}.",
                {"daily_loss": round(loss, 4)})]
        return []

    def _check_unknown_positions(self, account: AccountSnapshot) -> List[Finding]:
        """
        Une position que darwin n'a pas ouverte est soit une
        intervention manuelle, soit un bug. Les deux justifient qu'on
        s'arrete pour regarder plutot que de continuer a empiler.
        """
        findings = []
        for position in account.positions:
            if position.symbol not in self.known_symbols:
                findings.append(Finding(
                    Severity.CRITICAL, "position_fantome",
                    f"Position inattendue sur {position.symbol} "
                    f"({position.side.value} {position.quantity:.4f}) : darwin "
                    f"ne l'a pas ouverte.",
                    {"symbol": position.symbol,
                     "quantity": position.quantity}))
        return findings

    def _check_drift(self, account: AccountSnapshot,
                     plan: Optional[Allocation]) -> List[Finding]:
        """
        Une derive passagere est normale : les prix bougent entre deux
        cycles. Une derive qui s'installe ne l'est pas -- c'est un ordre
        qui n'est jamais parti, ou un plan qu'on n'applique plus.
        """
        if plan is None:
            return []

        findings = []
        targets: Dict[str, float] = {}
        for part in plan.slices:
            targets[part.symbol] = targets.get(part.symbol, 0.0) + part.fraction

        for symbol in set(targets) | {p.symbol for p in account.positions}:
            target = targets.get(symbol, 0.0)
            actual = account.exposure_in(symbol)
            gap = abs(target - actual)

            if gap > self.limits.max_drift:
                streak = self.drift_streak.get(symbol, 0) + 1
                self.drift_streak[symbol] = streak
                if streak >= self.limits.drift_patience:
                    findings.append(Finding(
                        Severity.WARNING, "derive",
                        f"{symbol} s'ecarte du plan depuis {streak} releves : "
                        f"vise {target:.1%}, detient {actual:.1%}.",
                        {"symbol": symbol, "target": target,
                         "actual": actual, "streak": streak}))
            else:
                self.drift_streak.pop(symbol, None)

        return findings

    def _check_plan_age(self, plan: Optional[Allocation]) -> List[Finding]:
        if plan is None:
            return []
        age = time.time() - plan.decided_at
        if age > self.limits.max_plan_age_seconds:
            return [Finding(
                Severity.CRITICAL, "plan_perime",
                f"Aucun nouveau plan depuis {age / 60:.0f} minutes : le cerveau "
                f"ne repond plus et les positions courent sans pilote.",
                {"age_seconds": round(age)})]
        return []

    def _check_crowding(self, account: AccountSnapshot) -> List[Finding]:
        if len(account.positions) > self.limits.max_positions:
            return [Finding(
                Severity.CRITICAL, "emballement",
                f"{len(account.positions)} positions ouvertes, au-dela de "
                f"{self.limits.max_positions} : emballement probable.",
                {"positions": len(account.positions)})]
        return []

    # -- un tour de surveillance -------------------------------------------

    def check(self, plan: Optional[Allocation] = None) -> List[Finding]:
        """
        Un releve. Ne leve jamais : un superviseur qui tombe est pire
        qu'une alerte perdue.
        """
        try:
            account = self.broker.read_account()
            self.broker_failures = 0
        except Exception as exc:                      # noqa: BLE001
            self.broker_failures += 1
            finding = Finding(
                Severity.CRITICAL if self.broker_failures >= self.limits.max_broker_failures
                else Severity.WARNING,
                "courtier_muet",
                f"Lecture du compte impossible ({self.broker_failures}e echec "
                f"consecutif) : {exc}",
                {"failures": self.broker_failures})
            self.notifier.send(finding)
            if finding.stops_trading:
                self.stop("le courtier ne repond plus")
            return [finding]

        if plan is not None:
            self.known_symbols |= {part.symbol for part in plan.slices}

        findings: List[Finding] = []
        findings += self._check_drawdown(account)
        findings += self._check_daily_loss(account)
        findings += self._check_unknown_positions(account)
        findings += self._check_crowding(account)
        findings += self._check_drift(account, plan)
        findings += self._check_plan_age(plan)

        for finding in findings:
            self.notifier.send(finding)

        critical = next((f for f in findings if f.stops_trading), None)
        if critical is not None:
            self.stop(critical.message)

        return findings

    def watch(self, interval: float = 60.0,
              plan_source: Optional[Callable[[], Optional[Allocation]]] = None,
              max_rounds: int = 0) -> int:
        """
        Boucle de surveillance. S'arrete d'elle-meme apres un arret :
        continuer a relever un compte fige n'apprend rien.
        """
        rounds = 0
        print(f"\n{BOLD}  superviseur darwin{RESET}")
        print(f"  courtier   : {self.broker.name}")
        print(f"  releve     : toutes les {interval:.0f}s")
        print(f"  drawdown   : arret a {self.limits.max_drawdown:.0%}")
        print(f"  telegram   : {'actif' if self.notifier.telegram_ready else 'inactif'}")
        print(f"  {DIM}Ctrl+C pour arreter la surveillance "
              f"(cela n'arrete pas le trading){RESET}\n")

        try:
            while not self.is_stopped:
                rounds += 1
                plan = plan_source() if plan_source else None
                findings = self.check(plan)
                if not findings:
                    print(f"  {DIM}releve {rounds} : rien a signaler{RESET}", flush=True)
                if max_rounds and rounds >= max_rounds:
                    break
                if not self.is_stopped:
                    time.sleep(interval)
        except KeyboardInterrupt:
            print(f"\n  {YELLOW}surveillance interrompue. Le trading, lui, "
                  f"continue.{RESET}\n")
            return 130

        if self.is_stopped:
            print(f"\n  {RED}{BOLD}TRADING ARRETE{RESET} — {self.stopped_reason}")
            print(f"  {DIM}Relire le journal, corriger, puis remettre en marche "
                  f"a la main.{RESET}\n")
            return 1
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Surveille un compte et coupe le trading quand il derape.")
    parser.add_argument("--platform", default="paper")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="un seul releve")
    parser.add_argument("--max-drawdown", type=float, default=0.15)
    parser.add_argument("--journal", type=Path, default=None)
    parser.add_argument("--symbols", default="",
                        help="symboles que darwin trade (ex. GBPJPY) : une position "
                             "darwin ailleurs est traitee comme un emballement")
    parser.add_argument("--brain-url", default=None,
                        help="recupere le plan en vigueur depuis le service Spring Boot")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    from darwin.credentials import CredentialsError
    from darwin.platforms import PlatformUnavailable, from_credentials

    try:
        broker = from_credentials(args.platform)
    except (CredentialsError, PlatformUnavailable) as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        return 1

    journal = Journal(args.journal) if args.journal else Journal()
    already = stop_reason()
    if already:
        print(f"{RED}arret deja en vigueur : {already}{RESET}\n"
              f"  supprimer {STOP_FILE} apres lecture du journal pour reprendre.")
        return 1

    monitor = Monitor(broker, ExecutionGuards(),
                      WatchLimits(max_drawdown=args.max_drawdown),
                      journal=journal, stop_file=STOP_FILE)
    # L'adaptateur ne montre que les positions de darwin (numero magique) ;
    # sans la liste de ses symboles, la premiere passait pour un fantome.
    monitor.known_symbols |= {s.strip() for s in args.symbols.split(",") if s.strip()}

    plan_source = None
    if args.brain_url:
        def plan_source():                            # noqa: ANN202
            from darwin.publisher import BrainUnavailable, fetch_allocation
            try:
                fetch_allocation(args.brain_url)
            except BrainUnavailable:
                return None
            return None                               # lecture seule pour l'instant

    if args.once:
        findings = monitor.check()
        if not findings:
            print("  rien a signaler")
        return 1 if monitor.is_stopped else 0

    return monitor.watch(args.interval, plan_source)


if __name__ == "__main__":
    raise SystemExit(main())
