"""
run_cycle.py - Un tour complet de la boucle
============================================

    arene  ->  usine  ->  cerveau  ->  journal
      ^                                   |
      +-------- generation suivante <-----+

Chaque generation : l'arene juge toute la population dans un monde
unique, l'usine promeut et retire, le cerveau alloue selon le regime, le
journal consigne tout en francais.

Usage :
    python3 -m darwin.run_cycle
    python3 -m darwin.run_cycle --symbol EURUSD --generations 5 --population 24
    python3 -m darwin.run_cycle --oracle      # plafond theorique, resultats irrealisables
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darwin.arena import (  # noqa: E402
    Arena,
    OracleSignals,
    WalkForwardSignals,
    rolling_worlds,
)
from darwin.brain import Brain, RiskPolicy  # noqa: E402
from darwin.contracts import (  # noqa: E402
    Allocation,
    EventType,
    Evaluation,
    Genome,
    LifecycleStage,
    StrategyRecord,
    WorldSpec,
)
from darwin.factory import EvolutionSettings, Factory  # noqa: E402
from darwin.context import ContextAnalyst, ContextAssessment, apply_to_reading  # noqa: E402
from darwin.drift_detector import DriftDetector, DriftReport  # noqa: E402
from darwin.journal import Journal  # noqa: E402
from darwin.strategy_reviewer import StrategyReviewer, filter_promotions_for_live  # noqa: E402
from darwin.narrator import Narrator  # noqa: E402
from darwin.publisher import DEFAULT_URL, BrainUnavailable, publish  # noqa: E402
from darwin.regime import read_regime  # noqa: E402

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"
GREEN, RED, YELLOW = "\033[32m", "\033[31m", "\033[33m"


@dataclass
class CycleOutcome:
    """
    Ce qu'un cycle produit : le journal, le plan, et l'age des donnees.

    `data_end` est la date de la derniere barre jouee. C'est d'elle que
    date la lecture du regime -- un plan tire de donnees vieilles de
    plusieurs mois decrit un marche qui n'existe plus.
    """
    journal: Journal
    allocation: Optional[Allocation]
    data_end: Optional[float]          # horodatage unix de la derniere barre
    stages: Optional[Dict[str, int]] = None        # stade -> nombre de strategies
    best_fitness_by_world: Optional[List[float]] = None
    population: Optional[List[StrategyRecord]] = None
    generation: int = 0
    #: Frein de la detection de derive (1.0 = aucun). Enregistre avec la
    #: population pour que les cycles d'execution le respectent aussi.
    drift_multiplier: float = 1.0


def _hr(title: str = "") -> None:
    print(f"\n{BOLD}{'─' * 78}{RESET}")
    if title:
        print(f"{BOLD}  {title}{RESET}")
        print(f"{BOLD}{'─' * 78}{RESET}")


def _report_live_audit(audit, journal: Journal) -> None:
    """
    Affiche et consigne l'audit des promotions LIVE d'une generation.

    Rien n'est ecrit quand aucune promotion LIVE n'etait en jeu : le
    reviewer n'a alors rien regarde, il n'y a rien a raconter.
    """
    if audit is None or not (audit.reviews or audit.degraded):
        return
    total = len(audit.reviews) or 1
    print(f"    {BOLD}audit LIVE{RESET} : {audit.summary_fr(total)}")
    for review in audit.reviews:
        mark = f"{RED}bloquee{RESET}" if review.blocks else f"{GREEN}approuvee{RESET}"
        print(f"      {review.strategy_id} {mark} : {review.reason}")
    journal.record(EventType.AUDITED,
                   f"Audit des promotions LIVE. {audit.summary_fr(total)}",
                   kind="live_promotion", audit=audit.to_dict())


def _drift_as_assessment(report: DriftReport) -> ContextAssessment:
    """
    Traduit un rapport de derive dans la forme que comprend
    apply_to_reading. Le multiplicateur est deja borne par le detecteur.
    """
    return ContextAssessment(
        multiplier=report.suggested_multiplier,
        severity=report.severity,
        drivers=[s.name for s in report.signals],
        reasoning=f"Derive detectee : {report.report}",
        model=report.model,
        # Le detecteur lit le journal, pas le web : la mention
        # « aucune source consultee » de context.py ne s'applique pas.
        searched=report.cycles_scanned,
    )


def run(symbol: str = "EURUSD",
        timeframe: str = "H1",
        start: str = "2021-02-15",
        end: str = "2026-02-12",
        generations: int = 3,
        population: int = 16,
        capital: float = 100_000.0,
        seed: int = 42,
        oracle: bool = False,
        journal_path: Path | None = None,
        publish_to: str | None = None,
        context_text: str | None = None,
        research: bool = False,
        narrate: bool = False,
        overlap: float = 0.0,
        review_live: bool = True,
        drift: bool = True,
        seed_genomes: Optional[List[Genome]] = None) -> CycleOutcome:
    """
    Fait tourner la boucle et retourne le journal du cycle.

    review_live : Claude audite chaque promotion PAPER -> LIVE et peut la
                  bloquer (la strategie reste en PAPER). Aucun appel tant
                  qu'aucune strategie ne monte en LIVE.
    drift       : Claude relit les derniers cycles du journal avant
                  l'allocation et peut reduire l'exposition (10%-100%).
                  Aucun appel tant qu'il n'y a qu'un seul cycle.
    Les deux ne peuvent que freiner, et sans cle API ils se retirent
    sans rien changer.
    """

    logging.getLogger("backtesting.backtest_engine").setLevel(logging.ERROR)

    journal = Journal(journal_path)
    journal.cycle_started(f"{symbol} {timeframe}, {generations} generations, "
                          f"population {population}.")

    # --- les mondes -------------------------------------------------------
    #
    # Une periode differente par generation. L'arene est deterministe :
    # rejuger un genome dans le meme monde rend le meme resultat, donc
    # exiger « plusieurs evaluations credibles consecutives » avant de
    # promouvoir ne voudrait rien dire. Ici, la serie signifie « a tenu
    # sur plusieurs marches distincts ».
    _hr("1. LES MONDES")
    base = WorldSpec(symbol, timeframe, start, end,
                     initial_capital=capital, seed=seed)
    # Un chevauchement allonge chaque fenetre. Necessaire sur les
    # timeframes longs : decouper 7 779 barres H4 en cinq tranches donne
    # moins que le minimum d'entrainement du walk-forward, et presque
    # aucune tranche ne produirait de signal.
    windows = rolling_worlds(base, generations, overlap=overlap)
    make_source = ((lambda: OracleSignals()) if oracle
                   else (lambda: WalkForwardSignals(n_folds=5, seed=seed)))

    print(f"  periode totale : {start} -> {end}, decoupee en {generations} monde(s)")
    for i, w in enumerate(windows):
        print(f"    monde {i} : {w.start} -> {w.end}")
    if oracle:
        print(f"  {RED}{BOLD}ATTENTION : signaux « oracle » — ils voient le futur. "
              f"Plafond theorique, pas une performance atteignable.{RESET}")

    # --- la population ----------------------------------------------------
    gate = None
    if review_live:
        reviewer = StrategyReviewer()
        gate = lambda decisions: filter_promotions_for_live(decisions, reviewer)  # noqa: E731
    factory = Factory(symbol,
                      EvolutionSettings(population_size=population),
                      seed=seed,
                      promotion_gate=gate)
    factory.seed_population()
    if seed_genomes:
        # Les genomes d'un lancement precedent remplacent les tires au
        # hasard. Stades et evaluations repartent de zero : ils refont
        # leurs preuves, sans compter deux fois les memes mondes.
        known = [g for g in seed_genomes if g.label_hint != Factory.CONTROL_LABEL]
        known = known[:population - 1]
        control = factory.control
        fresh = [r for r in factory.population if r is not control]
        factory.population = ([control]
                              + [StrategyRecord(genome=g, symbol=symbol) for g in known]
                              + fresh[:max(0, population - 1 - len(known))])
        print(f"  {len(known)} genome(s) repris du lancement precedent")
    for record in factory.population:
        journal.genome_born(record.genome, symbol)
    print(f"  population  : {len(factory.population)} genomes "
          f"(dont le temoin, qui reproduit tes reglages actuels)")

    brain = Brain(RiskPolicy(), total_capital=capital)

    # --- les generations --------------------------------------------------
    arena = None
    best_by_world: List[float] = []
    for generation, window in enumerate(windows):
        _hr(f"2. GENERATION {generation}  —  monde {window.start} → {window.end}, "
            f"{len(factory.population)} genomes")

        t0 = time.time()
        arena = Arena(window, make_source())
        sealed = arena.build()
        journal.world_built(sealed, arena.is_honest, arena.signals_source.name)
        print(f"  {sealed.describe()}")
        print(f"  {DIM}monde construit en {time.time() - t0:.1f}s | couts reels : "
              f"spread {sealed.spread_pips} pips, slippage {sealed.slippage_pips} pips{RESET}")

        t0 = time.time()
        evaluations: Dict[str, Evaluation] = {}
        stages_before = {r.strategy_id: r.stage for r in factory.population}
        # Garde les objets : une strategie retiree peut avoir quitte la
        # population au repeuplement, mais son passage doit etre consigne.
        records_before = {r.strategy_id: r for r in factory.population}
        for record in factory.population:
            ev = arena.evaluate(record.genome)
            evaluations[record.genome.genome_id] = ev
            journal.evaluated(record, ev)

        report = factory.advance(evaluations)
        best_by_world.append(report.best_fitness)
        print(f"  {report.summary_fr()}")
        print(f"  {DIM}juge en {time.time() - t0:.1f}s{RESET}")

        verdict_colour = GREEN if report.evolution_earned_its_keep else YELLOW
        print(f"  {verdict_colour}meilleure fitness {report.best_fitness:+.4f}  "
              f"vs  temoin {report.control_fitness:+.4f}{RESET}")

        # Chaque changement de stage est consigne, descentes comprises :
        # un journal qui ne garde que les montees montre des « paper ->
        # live » a repetition sans les retours entre deux, et le detecteur
        # de derive y lit -- a raison -- un etat incoherent.
        def _consign(sid: str, after: LifecycleStage, reason: str) -> None:
            rec = records_before.get(sid)
            if rec is not None:
                journal.stage_changed(
                    rec, stages_before.get(sid, LifecycleStage.CANDIDATE),
                    after, reason)

        for sid, stage, reason in report.promotions:
            print(f"    {GREEN}↑{RESET} {sid} → {stage} : {reason}")
            _consign(sid, LifecycleStage(stage), reason)
        for sid, stage, reason in report.demotions:
            print(f"    {YELLOW}↓{RESET} {sid} → {stage} : {reason}")
            _consign(sid, LifecycleStage(stage), reason)
        for sid, reason in report.retirements:
            print(f"    {RED}✕{RESET} {sid} retiree : {reason}")
            _consign(sid, LifecycleStage.RETIRED, reason)

        _report_live_audit(report.live_audit, journal)

        top = factory.leaderboard(5)
        print(f"\n  {BOLD}classement{RESET}")
        print(f"    {'strategie':<26} {'stade':<11} {'fitness':>9} {'trades':>7} "
              f"{'rendement':>10} {'DD':>7}")
        for rec in top:
            ev = rec.latest
            tag = f" {DIM}(temoin){RESET}" if rec.label == "temoin" else ""
            print(f"    {rec.genome.genome_id:<26} {rec.stage.value:<11} "
                  f"{rec.fitness:>9.4f} {ev.trade_count if ev else 0:>7} "
                  f"{(ev.total_return if ev else 0):>9.2%} "
                  f"{(ev.max_drawdown if ev else 0):>6.2%}{tag}")

    # --- le cerveau -------------------------------------------------------
    _hr("3. LE CERVEAU  —  regime et allocation")

    reading = read_regime(arena._df, timeframe)   # dernier monde = marche le plus recent

    # Le contexte exterieur ne peut que REDUIRE l'exposition, jamais
    # l'augmenter : un modele qui lit des textes ecrits par des tiers
    # est manipulable, et le pire cas doit rester « on a trade moins ».
    if context_text or research:
        analyst = ContextAnalyst()
        if research:
            # Claude va chercher le contexte lui-meme. Il lit alors des
            # pages du web ouvert, donc le plafond compte davantage, pas
            # moins : la sortie passe par le meme clamp.
            assessment = analyst.research([symbol], reading)
            print(f"  recherche : {assessment.searched} resultat(s) consulte(s)")
        else:
            assessment = analyst.assess(context_text, reading)
        print(f"  contexte : {assessment.summary_fr()}")
        if assessment.changes_anything:
            reading = apply_to_reading(reading, assessment)
        journal.record(EventType.REGIME_DETECTED,
                       f"Contexte exterieur evalue. {assessment.summary_fr()}",
                       assessment=assessment.to_dict())

    # Meme regle que le contexte : la derive ne peut que reduire, et passe
    # par la meme porte (la confiance) et le meme plafond.
    drift_multiplier = 1.0
    if drift:
        drift_report = DriftDetector().scan(journal)
        drift_multiplier = drift_report.suggested_multiplier
        print(f"  derive  : {drift_report.summary_fr()}")
        if drift_report.changes_anything:
            reading = apply_to_reading(reading, _drift_as_assessment(drift_report))
        journal.record(EventType.AUDITED,
                       f"Detection de derive. {drift_report.summary_fr()}",
                       kind="drift", drift=drift_report.to_dict())

    journal.regime_detected(reading, symbol)
    print(f"  regime  : {BOLD}{reading.regime.label_fr}{RESET} "
          f"(confiance {reading.confidence:.0%})")
    print(f"  mesures : volatilite au percentile {reading.vol_percentile:.0%} | "
          f"tendance {reading.trend_strength:.2f}")
    print(f"  budget d'exposition : {brain.exposure_budget(reading):.0%} du capital")

    allocation = brain.allocate(factory.population, reading)
    journal.allocated(allocation)

    print()
    if allocation.slices:
        for s in allocation.slices:
            print(f"    {s.symbol} {s.fraction:>6.1%}  "
                  f"({s.fraction * capital:>10,.0f})  {DIM}{s.reason}{RESET}")
    print(f"    {'reserve':<7} {allocation.cash_fraction:>6.1%}  "
          f"({allocation.cash_fraction * capital:>10,.0f})")
    print(f"\n  {allocation.rationale}")

    problems = allocation.check()
    if problems:
        print(f"  {RED}plan incoherent : {'; '.join(problems)}{RESET}")

    # --- publication vers le cerveau Spring Boot --------------------------
    #
    # Facultatif par construction : une simulation ne doit pas echouer
    # parce qu'un service web n'est pas demarre.
    if publish_to:
        _hr("4. PUBLICATION  —  vers le cerveau Spring Boot")
        try:
            answer = publish(factory.population, reading,
                             brain.policy, capital, base_url=publish_to)
            print(f"  cycle accepte (#{answer['cycle_count']}) par {publish_to}")
            print(f"  le cerveau Java a decide : {answer['slices']} ligne(s), "
                  f"reserve {answer['cash_fraction']:.1%}")
            if abs(answer["cash_fraction"] - allocation.cash_fraction) > 1e-6:
                print(f"  {RED}DIVERGENCE : Python dit "
                      f"{allocation.cash_fraction:.6f}, Java dit "
                      f"{answer['cash_fraction']:.6f}{RESET}")
                journal.anomaly(
                    "Les deux cerveaux ne sont pas d'accord sur la reserve : "
                    f"Python {allocation.cash_fraction:.6f}, "
                    f"Java {answer['cash_fraction']:.6f}.",
                    python=allocation.cash_fraction, java=answer["cash_fraction"])
            else:
                print(f"  {GREEN}les deux cerveaux sont d'accord{RESET}")
        except BrainUnavailable as exc:
            print(f"  {YELLOW}non publie : {exc}{RESET}")

    # --- le journal -------------------------------------------------------
    _hr("5. LE JOURNAL  —  la boucle, en francais, sans LLM")
    entries = journal.entries(cycle_id=journal.cycle_id)
    print(f"  {len(entries)} evenements consignes dans {journal.path}")
    print(f"\n{journal.story(journal.cycle_id, limit=8)}")

    journal.cycle_finished()

    if narrate:
        _hr("6. LE NARRATEUR  —  le cycle raconte")
        told = Narrator().narrate(journal, journal.cycle_id)
        print(f"\n{told.text}\n")
        if told.degraded:
            print(f"  {YELLOW}[journal brut — narration indisponible : "
                  f"{told.reason}]{RESET}")
        else:
            print(f"  {DIM}[{told.model} — {told.input_tokens} jetons en entree, "
                  f"{told.output_tokens} en sortie]{RESET}")

    data_end = None
    if arena is not None and arena._df is not None and len(arena._df):
        data_end = float(arena._df.index[-1].timestamp())
    stages: Dict[str, int] = {}
    for record in factory.population:
        stages[record.stage.value] = stages.get(record.stage.value, 0) + 1
    return CycleOutcome(journal=journal, allocation=allocation, data_end=data_end,
                        stages=stages, best_fitness_by_world=best_by_world,
                        population=list(factory.population),
                        generation=factory.generation,
                        drift_multiplier=drift_multiplier)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Un tour complet de la boucle darwin.")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--timeframe", default="H1")
    parser.add_argument("--start", default="2021-02-15")
    parser.add_argument("--end", default="2026-02-12")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oracle", action="store_true",
                        help="signaux qui voient le futur : plafond theorique, "
                             "resultats irrealisables")
    parser.add_argument("--journal", type=Path, default=None)
    parser.add_argument("--overlap", type=float, default=0.0, metavar="0..0.9",
                        help="chevauchement des fenetres ; allonge chaque monde "
                             "quand la periode est courte (ex. 0.5 en H4)")
    parser.add_argument("--context", type=Path, default=None, metavar="FICHIER",
                        help="fichier texte (calendrier macro, nouvelles) evalue "
                             "pour reduire l'exposition si besoin")
    parser.add_argument("--research", action="store_true",
                        help="Claude cherche lui-meme le contexte macro sur le web "
                             "(ne peut que reduire l'exposition)")
    parser.add_argument("--narrate", action="store_true",
                        help="fait raconter le cycle en francais par un modele")
    parser.add_argument("--no-review", action="store_true",
                        help="desactive l'audit Claude des promotions vers LIVE")
    parser.add_argument("--no-drift", action="store_true",
                        help="desactive la detection de derive avant l'allocation")
    parser.add_argument("--publish", nargs="?", const=DEFAULT_URL, default=None,
                        metavar="URL",
                        help=f"publie le cycle vers le cerveau Spring Boot "
                             f"(par defaut {DEFAULT_URL})")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        run(symbol=args.symbol, timeframe=args.timeframe, start=args.start,
            end=args.end, generations=args.generations, population=args.population,
            capital=args.capital, seed=args.seed, oracle=args.oracle,
            journal_path=args.journal, publish_to=args.publish,
            context_text=(args.context.read_text(encoding="utf-8")
                          if args.context else None),
            research=args.research,
            narrate=args.narrate, overlap=args.overlap,
            review_live=not args.no_review, drift=not args.no_drift)
    except FileNotFoundError as exc:
        print(f"{RED}{exc}{RESET}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
