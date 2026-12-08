"""
trade.py - Du cycle au compte, sous garde-fous
================================================

Relie les deux moities de darwin, qui jusqu'ici ne se parlaient pas :

    run_cycle  ->  plan d'allocation  ->  ExecutionEngine  ->  plateforme
                                             (garde-fous, pilote)
                                                    |
                                                superviseur

PAR DEFAUT, RIEN NE PART. La commande lit le vrai compte, calcule les
ordres qui ameneraient le compte au plan, les fait relire, les journalise
-- et s'arrete la. Pour envoyer :

    --arm            envoie, mais SEULEMENT sur un compte de demonstration
    --arm --real     envoie sur un compte reel

Et meme arme, rien ne part si les donnees du cycle sont perimees : un
plan tire d'un marche vieux de plusieurs mois decrit un marche qui
n'existe plus. Le refus est dit, pas silencieux.

Les garde-fous par defaut sont ceux de l'etape 3 du guide de
branchement : 1 % du capital par ordre, 5 % d'exposition totale, 3
ordres par cycle. On les desserre a la main, progressivement.

Usage :
    python -m darwin.trade --platform mt5 --symbol EURUSD           # a blanc
    python -m darwin.trade --platform mt5 --symbol EURUSD --arm     # demo
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.broker import Broker, ExecutionEngine, ExecutionGuards  # noqa: E402
from darwin.contracts import Allocation  # noqa: E402

logger = logging.getLogger(__name__)

BOLD, DIM, RESET = "\033[1m", "\033[2m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"

#: Au-dela, les donnees sont trop vieilles pour decider aujourd'hui.
DEFAULT_MAX_DATA_AGE_DAYS = 7.0

BAR_SECONDS = {"M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D1": 86400}


def monitored_plan(plan: Allocation, targets) -> Allocation:
    """Le plan tel que le superviseur doit le lire : la part VISEE, en valeur absolue."""
    slices = []
    for s in plan.slices:
        share = s.fraction * (abs(targets.get(s.symbol, 0.0)) /
                              max(sum(x.fraction for x in plan.slices if x.symbol == s.symbol),
                                  1e-12))
        slices.append(replace(s, fraction=share))
    return replace(plan, slices=slices,
                   cash_fraction=1.0 - sum(s.fraction for s in slices))


@dataclass
class ArmingDecision:
    """Faut-il vraiment envoyer ? Et sinon, pourquoi pas."""
    armed: bool
    reasons: List[str] = field(default_factory=list)


def decide_arming(wants_arm: bool, account_is_real: bool, allow_real: bool,
                  data_age_days: Optional[float],
                  max_data_age_days: float = DEFAULT_MAX_DATA_AGE_DAYS) -> ArmingDecision:
    """
    Tranche entre « a blanc » et « arme ».

    Chaque condition ne peut que DESARMER. Aucune combinaison d'options ne
    peut armer un compte reel sans --real, ni armer sur des donnees
    perimees ou d'age inconnu.
    """
    if not wants_arm:
        return ArmingDecision(False, ["a blanc (ajouter --arm pour envoyer)"])

    reasons: List[str] = []
    if account_is_real and not allow_real:
        reasons.append("compte REEL : --arm seul ne suffit pas, ajouter --real "
                       "apres plusieurs jours sans surprise sur la demo")
    if data_age_days is None:
        reasons.append("age des donnees inconnu : impossible de savoir si le "
                       "plan decrit le marche d'aujourd'hui")
    elif data_age_days > max_data_age_days:
        reasons.append(f"donnees vieilles de {data_age_days:.0f} jours (limite "
                       f"{max_data_age_days:.0f}) : le plan decrit un marche passe. "
                       f"Mettre les donnees a jour avant d'armer")

    return ArmingDecision(armed=not reasons, reasons=reasons)


def account_is_real(broker: Broker) -> bool:
    """
    Le compte engage-t-il de l'argent reel ? Lu chez la plateforme,
    jamais devine ; dans le doute, on le considere reel.
    """
    if broker.name == "paper":
        return False
    if hasattr(broker, "is_demo"):
        return not broker.is_demo
    if hasattr(broker, "testnet"):
        return not broker.testnet
    return True


def remap_symbol(allocation: Allocation, darwin_symbol: str,
                 broker_symbol: str) -> Allocation:
    """
    Certains courtiers suffixent leurs symboles (EURUSD.m, EURUSDpro).
    Le plan parle le nom de darwin ; l'execution, celui du courtier.
    """
    if broker_symbol == darwin_symbol:
        return allocation
    slices = [replace(s, symbol=broker_symbol) if s.symbol == darwin_symbol else s
              for s in allocation.slices]
    return replace(allocation, slices=slices)


def scale_plan(allocation: Allocation, factor: float) -> Allocation:
    """
    Reduit le plan entier dans la meme proportion ; le reste va en reserve.

    Sert a l'etape 3 : le cerveau decide 25 %, on en engage 1 % pour
    voir la mecanique tourner avec de l'argent qui ne fait pas mal. Le
    facteur est borne a [0, 1] -- il ne peut jamais AGRANDIR le plan.
    """
    factor = min(1.0, max(0.0, factor))
    if factor == 1.0:
        return allocation
    slices = [replace(s, fraction=s.fraction * factor,
                      reason=f"{s.reason} (reduit a {factor:.0%} pour l'essai)")
              for s in allocation.slices]
    invested = sum(s.fraction for s in slices)
    return replace(allocation, slices=slices, cash_fraction=1.0 - invested)


def paper_as_live_on_demo(records, account_real: bool):
    """
    Sur un compte de DEMONSTRATION, les strategies PAPER peuvent trader :
    le stade paper sert precisement a trader sans argent reel, et une
    demo en fournit l'occasion sur le marche en direct.

    Retourne des COPIES (la population enregistree n'est pas touchee :
    aucune strategie n'est promue pour de bon). Sur un compte reel, rend
    la liste inchangee -- seules les LIVE, auditees, y ont acces.
    """
    from darwin.contracts import LifecycleStage
    if account_real:
        return list(records)
    return [replace(r, stage=LifecycleStage.LIVE) if r.stage is LifecycleStage.PAPER else r
            for r in records]


def plan_from_population(records, symbol: str, timeframe: str,
                         journal_path: Optional[Path], drift_multiplier: float = 1.0):
    """
    Le chemin d'execution : pas d'evolution, la population enregistree
    telle quelle. On ne relit que le regime, sur les donnees fraiches,
    puis le cerveau alloue. La strategie LIVE reste celle d'hier.

    Pas de nouvel appel au detecteur de derive : il compare des cycles
    d'EVOLUTION, et un cycle d'execution horaire n'en est pas un. Son
    dernier verdict, enregistre avec la population, continue en revanche
    de freiner (`drift_multiplier`, borne a [0, 1]).
    """
    import pandas as pd

    from darwin.arena import DATA_ROOT
    from darwin.brain import Brain, RiskPolicy
    from darwin.context import apply_to_reading
    from darwin.drift_detector import DriftReport
    from darwin.journal import Journal
    from darwin.live_signals import HISTORICAL_ROOT
    from darwin.regime import read_regime
    from darwin.run_cycle import CycleOutcome, _drift_as_assessment

    journal = Journal(journal_path)
    journal.cycle_started(f"{symbol} {timeframe}, execution sur la population "
                          f"enregistree ({len(records)} strategies), sans evolution.",
                          kind="execution")

    path = DATA_ROOT / f"labeled_{symbol}_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"donnees absentes : {path}")
    df = pd.read_parquet(path).sort_index()
    # Meme profondeur que le dernier monde d'un cycle : environ un an.
    recent = df.loc[df.index[-1] - pd.Timedelta(days=365):]
    reading = read_regime(recent, timeframe)

    drift_multiplier = min(1.0, max(0.0, drift_multiplier))
    if drift_multiplier < 1.0:
        stored = DriftReport(severity="enregistre", suggested_multiplier=drift_multiplier,
                             report="frein de la derniere evolution, toujours applique")
        reading = apply_to_reading(reading, _drift_as_assessment(stored))
        print(f"  derive  : frein de la derniere evolution maintenu ({drift_multiplier:.0%})")

    # La fraicheur se juge sur les barres BRUTES : les etiquetees perdent
    # leurs 10 dernieres barres (l'etiquette regarde 10 barres devant).
    raw = HISTORICAL_ROOT / f"{symbol}_{timeframe}.parquet"
    data_end = (float(pd.read_parquet(raw, columns=["close"]).index[-1].timestamp())
                if raw.exists() else float(df.index[-1].timestamp()))

    journal.regime_detected(reading, symbol)
    brain = Brain(RiskPolicy())
    print(f"  regime  : {reading.regime.label_fr} (confiance {reading.confidence:.0%}) | "
          f"budget d'exposition {brain.exposure_budget(reading):.0%}")
    allocation = brain.allocate(records, reading)
    journal.allocated(allocation)
    print(f"  {allocation.rationale}")
    journal.cycle_finished()
    return CycleOutcome(journal=journal, allocation=allocation, data_end=data_end,
                        population=list(records), drift_multiplier=drift_multiplier)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fait tourner un cycle darwin et l'applique a une plateforme. "
                    "A blanc par defaut.")
    p.add_argument("--platform", required=True, choices=["mt5", "binance", "paper"])
    p.add_argument("--symbol", default="EURUSD", help="symbole des donnees darwin")
    p.add_argument("--broker-symbol", default=None,
                   help="nom du symbole chez le courtier, s'il differe (ex. EURUSD.m)")
    p.add_argument("--timeframe", default="H1")
    today = time.strftime("%Y-%m-%d")
    p.add_argument("--start", default=f"{int(today[:4]) - 5}{today[4:]}",
                   help="defaut : il y a 5 ans")
    p.add_argument("--end", default=today,
                   help="defaut : aujourd'hui -- le plan doit decrire le marche actuel")
    p.add_argument("--generations", type=int, default=6,
                   help="6 minimum pour qu'une strategie puisse atteindre LIVE")
    p.add_argument("--population", type=int, default=24)
    p.add_argument("--overlap", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--evolve", action="store_true",
                   help="force une nouvelle evolution (repart des genomes enregistres)")
    p.add_argument("--evolve-every-days", type=float, default=7.0,
                   help="au-dela, la population enregistree est re-evoluee (defaut 7)")

    arming = p.add_argument_group("armement")
    arming.add_argument("--arm", action="store_true",
                        help="envoie vraiment les ordres (compte de demo uniquement)")
    arming.add_argument("--real", action="store_true",
                        help="autorise l'envoi sur un compte REEL (avec --arm)")
    arming.add_argument("--paper-on-demo", action="store_true",
                        help="laisse trader les strategies PAPER, sur compte de demo "
                             "uniquement (ignore sur un compte reel)")
    arming.add_argument("--join-bars", type=int, default=1,
                        help="une position de la strategie ouverte il y a plus de N "
                             "barres n'est pas rejointe en cours de route (defaut 1)")
    arming.add_argument("--max-lag-bars", type=float, default=2.0,
                        help="retard maximal des signaux, en barres, pour armer")
    arming.add_argument("--every-bar", action="store_true",
                        help="tourne en continu : donnees, signaux, ordres a chaque "
                             "nouvelle barre close (Ctrl+C pour arreter)")
    arming.add_argument("--max-data-age-days", type=float,
                        default=DEFAULT_MAX_DATA_AGE_DAYS)

    guards = p.add_argument_group("garde-fous (serres par defaut)")
    guards.add_argument("--scale", type=float, default=1.0,
                        help="reduit tout le plan (0.04 : 25 %% -> 1 %%). Jamais > 1")
    guards.add_argument("--max-order", type=float, default=0.01,
                        help="part max du capital par ordre (defaut 1 %%)")
    guards.add_argument("--max-exposure", type=float, default=0.05,
                        help="exposition totale max (defaut 5 %%)")
    guards.add_argument("--max-orders", type=int, default=3,
                        help="ordres max par cycle (defaut 3)")

    claude = p.add_argument_group("Claude (ne peut que freiner)")
    claude.add_argument("--no-pilot", action="store_true",
                        help="pas de relecture des ordres par Claude")
    claude.add_argument("--no-review", action="store_true")
    claude.add_argument("--no-drift", action="store_true")

    p.add_argument("--journal", type=Path, default=None)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    if not args.every_bar:
        return _once(args)

    # En continu : a chaque barre close, donnees -> signaux -> ordres.
    # Les stops vivent chez le courtier : entre deux barres, ou si cette
    # boucle s'arrete, les positions restent protegees.
    period = BAR_SECONDS.get(args.timeframe, 3600)
    print(f"{BOLD}darwin.trade en continu{RESET} : {args.symbol} {args.timeframe}, "
          f"une passe par barre close. Ctrl+C pour arreter (les positions et "
          f"leurs stops restent chez le courtier).")
    try:
        while True:
            if args.platform == "mt5":
                from darwin import update_data
                update_data.main(["--symbols", args.symbol,
                                  "--timeframes", args.timeframe, "--years", "0.25"])
            code = _once(args)
            if code == 2:
                print(f"{RED}superviseur : trading arrete, boucle interrompue. "
                      f"Relire le journal avant toute reprise.{RESET}")
                return code
            args.evolve = False          # une seule evolution forcee, au premier tour
            now = time.time()
            wake = (now // period + 1) * period + 90     # 90 s apres la cloture
            print(f"  {DIM}prochaine passe : {time.strftime('%H:%M:%S', time.localtime(wake))}"
                  f"{RESET}", flush=True)
            time.sleep(max(1.0, wake - now))
    except KeyboardInterrupt:
        print(f"\n{YELLOW}boucle arretee. Positions et stops restent chez le courtier.{RESET}")
        return 130


def _once(args: argparse.Namespace) -> int:
    from darwin.credentials import CredentialsError
    from darwin.platforms import PlatformUnavailable, from_credentials

    # 1. La plateforme d'abord : inutile de calculer un plan pour un
    #    compte qu'on ne peut pas lire.
    try:
        broker = from_credentials(args.platform)
    except (CredentialsError, PlatformUnavailable) as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        return 1

    try:
        return _trade(args, broker)
    finally:
        close = getattr(broker, "close", None)
        if callable(close):
            close()


def _trade(args: argparse.Namespace, broker: Broker) -> int:
    from darwin.monitor import STOP_FILE, Monitor, stop_reason
    from darwin.run_cycle import run

    # 0. Un arret pose par le superviseur (autre processus) prime sur tout.
    halted = stop_reason()
    if halted:
        print(f"{RED}{BOLD}TRADING ARRETE{RESET}{RED} par le superviseur : {halted}{RESET}\n"
              f"  Relire le journal, puis supprimer {STOP_FILE} pour reprendre.")
        return 2

    real = account_is_real(broker)
    label = getattr(broker, "account_label", broker.name)
    print(f"\n{BOLD}darwin.trade{RESET} — {broker.name} ({label}) — "
          f"{RED + 'COMPTE REEL' + RESET if real else 'demonstration'}")

    try:
        account = broker.read_account()
    except Exception as exc:                          # noqa: BLE001
        print(f"{RED}compte illisible : {exc}{RESET}", file=sys.stderr)
        return 1
    print(f"  capital : {account.equity:,.2f} {account.currency} | "
          f"positions darwin : {len(account.positions)}")

    # 2. Le plan. Avec une population enregistree recente : on la reprend
    #    telle quelle (la strategie LIVE reste la meme). Sinon, ou sur
    #    demande, un cycle d'evolution complet, ensemence par les genomes
    #    enregistres, puis on enregistre le resultat.
    from darwin import population_store

    stored = population_store.load(args.symbol, args.timeframe)
    reuse = (stored is not None and not args.evolve
             and stored.age_days <= args.evolve_every_days)
    try:
        if reuse:
            live = [r.strategy_id for r in stored.records if r.stage.value == "live"]
            print(f"  population enregistree il y a {stored.age_days:.1f} jour(s) : "
                  f"{len(stored.records)} strategies, LIVE : {', '.join(live) or 'aucune'}"
                  f" {DIM}(--evolve pour re-evoluer){RESET}")
            outcome = plan_from_population(stored.records, args.symbol, args.timeframe,
                                           args.journal,
                                           drift_multiplier=stored.drift_multiplier)
        else:
            if stored is not None:
                print(f"  re-evolution a partir de {len(stored.records)} genomes enregistres")
            outcome = run(symbol=args.symbol, timeframe=args.timeframe,
                          start=args.start, end=args.end,
                          generations=args.generations, population=args.population,
                          seed=args.seed, journal_path=args.journal,
                          overlap=args.overlap,
                          review_live=not args.no_review, drift=not args.no_drift,
                          seed_genomes=stored.genomes() if stored else None)
            saved = population_store.save(outcome.population, args.symbol, args.timeframe,
                                          outcome.generation, outcome.data_end,
                                          drift_multiplier=outcome.drift_multiplier)
            print(f"  {DIM}population enregistree : {saved}{RESET}")
    except FileNotFoundError as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        print(f"  darwin n'a pas de donnees pour {args.symbol} {args.timeframe} : "
              f"rien a trader.", file=sys.stderr)
        return 1

    allocation = outcome.allocation
    if args.paper_on_demo and allocation is not None:
        if real:
            print(f"  {YELLOW}--paper-on-demo ignore : compte REEL, seules les "
                  f"strategies LIVE auditees y tradent{RESET}")
        else:
            from darwin.brain import Brain, RiskPolicy
            from darwin.contracts import EventType
            papers = [r.strategy_id for r in outcome.population or []
                      if r.stage.value == "paper"]
            allocation = Brain(RiskPolicy()).allocate(
                paper_as_live_on_demo(outcome.population or [], real), allocation.regime)
            print(f"  {YELLOW}--paper-on-demo : strategies paper admises sur la demo "
                  f"({', '.join(papers) or 'aucune'}){RESET}")
            outcome.journal.record(
                EventType.ALLOCATED,
                f"Compte de demonstration : strategies paper admises a trader "
                f"({', '.join(papers) or 'aucune'}). {allocation.rationale}",
                paper_on_demo=papers)
    if allocation is None:
        print(f"{RED}le cycle n'a produit aucun plan{RESET}", file=sys.stderr)
        return 1

    # 3. Armer ou non : chaque condition ne peut que desarmer.
    age_days = ((time.time() - outcome.data_end) / 86400.0
                if outcome.data_end is not None else None)
    decision = decide_arming(args.arm, real, args.real, age_days,
                             args.max_data_age_days)

    print(f"\n{BOLD}{'─' * 78}{RESET}\n{BOLD}  7. L'EXECUTION{RESET}\n{BOLD}{'─' * 78}{RESET}")
    if age_days is not None:
        colour = YELLOW if age_days > args.max_data_age_days else DIM
        print(f"  {colour}donnees : derniere barre il y a {age_days:.0f} jour(s){RESET}")
    if decision.armed:
        print(f"  {RED}{BOLD}ARME{RESET} — les ordres partent vraiment")
    else:
        for reason in decision.reasons:
            print(f"  {YELLOW}a blanc : {reason}{RESET}")

    broker_symbol = args.broker_symbol or args.symbol
    plan = scale_plan(remap_symbol(allocation, args.symbol, broker_symbol), args.scale)
    for s in plan.slices:
        print(f"  plan : {s.symbol} {s.fraction:.2%} du capital ({s.strategy_id})")

    # 3b. Ce que chaque strategie financee ferait MAINTENANT : le cerveau
    #     dit combien, la strategie dit dans quel sens -- ou rester a plat.
    from darwin.live_signals import (protection_for, signed_targets, stances_for,
                                     without_late_entries)  # noqa: F401
    funded_ids = {s.strategy_id for s in plan.slices}
    funded = [r for r in (outcome.population or []) if r.strategy_id in funded_ids]
    stances = stances_for(funded, args.symbol, args.timeframe) if funded else {}
    stances = without_late_entries(stances, account, broker_symbol, args.timeframe,
                                   join_bars=args.join_bars)
    for sid, stance in stances.items():
        print(f"  strategie {sid} : {stance.describe()}")
    targets = signed_targets(plan, stances, can_short=getattr(broker, "can_short", False))
    protection = protection_for(plan, stances, targets)
    # Testnet : prix fictifs. Les niveaux sont ramenes a l'echelle du courtier.
    from darwin.live_signals import rescale_protection
    # A l'echelle des barres (yens sur GBPJPY), pas en devise du compte.
    protection = rescale_protection(protection, stances, broker.market_price)
    for symbol, target in targets.items():
        print(f"  cible : {symbol} {target:+.2%} du capital")

    # Des signaux en retard decrivent un marche passe : on n'arme pas.
    lag_bars = None
    as_of = max((s.as_of for s in stances.values() if s.as_of is not None), default=None)
    if as_of is not None:
        clock = getattr(broker, "server_clock", None)
        now = (clock(broker_symbol) if callable(clock) else None) or time.time()
        lag_bars = (now - as_of.timestamp()) / BAR_SECONDS.get(args.timeframe, 3600) - 1
        print(f"  {DIM}derniere barre close : {as_of:%Y-%m-%d %H:%M} (heure serveur), "
              f"retard {max(0.0, lag_bars):.1f} barre(s){RESET}")
        if decision.armed and lag_bars > args.max_lag_bars:
            decision = ArmingDecision(False, [
                f"derniere barre close il y a {lag_bars + 1:.0f} barre(s) : signaux en "
                f"retard (marche ferme, ou python -m darwin.update_data a relancer)"])
            print(f"  {YELLOW}a blanc : {decision.reasons[0]}{RESET}")

    guards = ExecutionGuards(dry_run=not decision.armed,
                             max_order_fraction=args.max_order,
                             max_total_exposure=args.max_exposure,
                             max_orders_per_cycle=args.max_orders)
    print(f"  garde-fous : {guards.max_order_fraction:.0%} par ordre, "
          f"{guards.max_total_exposure:.0%} d'exposition, "
          f"{guards.max_orders_per_cycle} ordres max")

    pilot = None
    if not args.no_pilot:
        from darwin.pilot import Pilot
        pilot = Pilot()

    engine = ExecutionEngine(broker, guards, journal=outcome.journal, pilot=pilot)
    results = engine.apply(plan, targets=targets)

    if engine.last_review is not None:
        print(f"  pilote : {engine.last_review.summary_fr(len(results))}")
    if not results:
        print(f"  {GREEN}aucun ordre necessaire : le compte est deja a la cible{RESET}")
    for r in results:
        if r.executed:
            print(f"  {GREEN}✓ envoye{RESET} {r.intent.describe()} "
                  f"(rempli {r.filled_quantity:,.4f} @ {r.filled_price:,.5f})")
        else:
            reason = r.rejected_by.value if r.rejected_by else "?"
            print(f"  {DIM}· non envoye [{reason}] {r.intent.describe()} — {r.detail}{RESET}")

    # Stop et objectif chez le courtier : la position reste protegee meme
    # si ce programme ne tourne plus.
    for symbol, status in engine.protect(protection).items():
        sl, tp = protection[symbol]
        print(f"  protection {symbol} : stop {sl:.5f}, objectif {tp:.5f} -> {status}")

    # 4. Un releve du superviseur, sur le plan qu'on vient d'appliquer.
    # Les positions lues au depart sont deja filtrees par l'adaptateur
    # (numero magique MT5, paires confiees Binance) : elles sont a darwin,
    # meme si le nouveau plan ne les reprend pas -- pas des fantomes.
    monitor = Monitor(broker, guards, journal=outcome.journal, stop_file=STOP_FILE)
    monitor.known_symbols |= {p.symbol for p in account.positions}
    # Le superviseur compare le compte a ce qui est VISE : une strategie a
    # plat vise 0, pas sa part du plan -- sinon il crierait a la derive.
    monitor.check(monitored_plan(plan, targets))
    print(f"\n  {DIM}journal : {outcome.journal.path}{RESET}\n")
    return 2 if monitor.is_stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
