"""
journal.py - La memoire du systeme
===================================

Tout ce que l'organisme decide passe ici : une naissance de genome, un
verdict d'arene, une promotion, un changement de regime, une
reallocation. Append-only, une ligne JSON par evenement.

Pourquoi append-only : un systeme qui s'auto-modifie doit pouvoir
repondre a « pourquoi detenais-tu cette position le 14 mars ». Un etat
courant ne repond pas a cette question, seul un historique le peut. Et
un historique qu'on peut reecrire ne prouve rien.

C'est aussi le substrat du narrateur : chaque entree porte deja une
phrase en francais, de sorte que le journal se lit sans LLM, et que le
LLM n'a qu'a relier des phrases existantes plutot qu'a inventer un
recit a partir de chiffres bruts.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

from darwin.contracts import (
    Allocation,
    Evaluation,
    EventType,
    Genome,
    JournalEntry,
    LifecycleStage,
    RegimeReading,
    StrategyRecord,
    WorldSpec,
)

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "darwin_state" / "journal.jsonl"


class Journal:
    """
    Journal append-only sur disque.

    Les ecritures sont serialisees par un verrou : plusieurs couches
    ecrivent pendant un meme cycle, et une ligne JSONL coupee en deux
    rendrait tout le fichier illisible en aval.
    """

    def __init__(self, path: Optional[Path] = None, cycle_id: Optional[str] = None):
        self.path = Path(path) if path else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cycle_id = cycle_id or uuid.uuid4().hex[:8]
        self._lock = threading.Lock()

    # -- ecriture ----------------------------------------------------------

    def append(self, entry: JournalEntry) -> JournalEntry:
        """Ajoute une entree et la retourne."""
        if not entry.cycle_id:
            entry.cycle_id = self.cycle_id
        line = json.dumps(entry.to_dict(), ensure_ascii=False, default=str)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return entry

    def record(self, event: EventType, summary: str, **payload: Any) -> JournalEntry:
        """Raccourci : construit l'entree et l'ecrit."""
        return self.append(JournalEntry(event=event, summary=summary, payload=payload))

    # -- evenements du domaine ---------------------------------------------
    #
    # Chaque methode ecrit la phrase francaise en meme temps que les
    # donnees, pour qu'aucune entree ne soit un tas de chiffres muet.

    def cycle_started(self, note: str = "", kind: str = "evolution") -> JournalEntry:
        """
        `kind` distingue un cycle d'evolution (population jugee et
        renouvelee) d'un cycle d'execution (population enregistree
        reprise telle quelle, pour suivre le marche barre apres barre).
        """
        return self.record(EventType.CYCLE_STARTED,
                           f"Debut du cycle {self.cycle_id}." + (f" {note}" if note else ""),
                           cycle=self.cycle_id, kind=kind)

    def cycle_kind(self, cycle_id: str) -> str:
        """« evolution » par defaut : les cycles anterieurs a l'etiquette en etaient."""
        for entry in self.entries(EventType.CYCLE_STARTED, cycle_id=cycle_id):
            return str(entry.payload.get("kind", "evolution"))
        return "evolution"

    def world_built(self, world: WorldSpec, honest: bool, signal_source: str) -> JournalEntry:
        caveat = "" if honest else " ATTENTION : signaux qui voient le futur, resultats non atteignables."
        return self.record(
            EventType.WORLD_BUILT,
            f"Monde scelle : {world.describe()}, signaux « {signal_source} ».{caveat}",
            world=world.to_dict(), honest=honest, signal_source=signal_source)

    def genome_born(self, genome: Genome, symbol: str) -> JournalEntry:
        lineage = (f"issu de {', '.join(genome.parents)}" if genome.parents
                   else "sans ascendance")
        return self.record(
            EventType.GENOME_BORN,
            f"Naissance du genome {genome.genome_id} sur {symbol} "
            f"(generation {genome.generation}, {genome.origin}, {lineage}).",
            genome=genome.to_dict(), symbol=symbol)

    def evaluated(self, record: StrategyRecord, evaluation: Evaluation) -> JournalEntry:
        if evaluation.error:
            summary = (f"{record.strategy_id} n'a pas pu etre evalue : {evaluation.error}")
        else:
            summary = (
                f"{record.strategy_id} juge dans le monde {evaluation.world_id} : "
                f"{evaluation.trade_count} trades, rendement {evaluation.total_return:+.2%}, "
                f"drawdown {evaluation.max_drawdown:.2%}, fitness {evaluation.fitness:.4f}"
                f"{'' if evaluation.is_credible else f' — {evaluation.credibility_note}'}.")
        return self.record(EventType.EVALUATED, summary,
                           strategy_id=record.strategy_id,
                           evaluation=evaluation.to_dict())

    def stage_changed(self, record: StrategyRecord, before: LifecycleStage,
                      after: LifecycleStage, reason: str) -> JournalEntry:
        verb = "promue" if after.rank > before.rank else "retrogradee"
        if after is LifecycleStage.RETIRED:
            verb = "retiree"
        return self.record(
            EventType.STAGE_CHANGED,
            f"{record.strategy_id} {verb} : {before.value} -> {after.value}. {reason}",
            strategy_id=record.strategy_id, before=before.value,
            after=after.value, reason=reason)

    def regime_detected(self, reading: RegimeReading, symbol: str = "") -> JournalEntry:
        where = f" sur {symbol}" if symbol else ""
        return self.record(
            EventType.REGIME_DETECTED,
            f"Regime{where} : « {reading.regime.label_fr} » "
            f"(confiance {reading.confidence:.0%}, volatilite au percentile "
            f"{reading.vol_percentile:.0%}). {reading.notes}",
            regime=reading.to_dict(), symbol=symbol)

    def allocated(self, allocation: Allocation) -> JournalEntry:
        problems = allocation.check()
        if problems:
            return self.record(
                EventType.ANOMALY,
                f"Plan d'allocation incoherent, non applique : {'; '.join(problems)}.",
                allocation=allocation.to_dict(), problems=problems)

        if not allocation.slices:
            summary = (f"Capital entierement en reserve "
                       f"({allocation.cash_fraction:.0%}). {allocation.rationale}")
        else:
            parts = ", ".join(f"{s.symbol} {s.fraction:.1%}" for s in allocation.slices)
            summary = (f"Capital reparti sur {len(allocation.slices)} strategie(s) : "
                       f"{parts} ; reserve {allocation.cash_fraction:.0%}. "
                       f"{allocation.rationale}")
        return self.record(EventType.ALLOCATED, summary,
                           allocation=allocation.to_dict())

    def anomaly(self, summary: str, **payload: Any) -> JournalEntry:
        logger.warning("anomalie : %s", summary)
        return self.record(EventType.ANOMALY, summary, **payload)

    def cycle_finished(self, note: str = "") -> JournalEntry:
        return self.record(EventType.CYCLE_FINISHED,
                           f"Fin du cycle {self.cycle_id}." + (f" {note}" if note else ""),
                           cycle=self.cycle_id)

    # -- lecture -----------------------------------------------------------

    def __iter__(self) -> Iterator[JournalEntry]:
        """
        Parcourt le journal. Une ligne illisible est signalee et sautee
        plutot que de faire echouer la lecture entiere : un journal
        tronque par une coupure reste exploitable.
        """
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield JournalEntry.from_dict(json.loads(line))
                except (json.JSONDecodeError, KeyError, ValueError) as exc:
                    logger.warning("ligne %d du journal illisible, ignoree : %s", number, exc)

    def entries(self, event: Optional[EventType] = None,
                cycle_id: Optional[str] = None) -> List[JournalEntry]:
        """Toutes les entrees, filtrables par type d'evenement et par cycle."""
        return [e for e in self
                if (event is None or e.event == event)
                and (cycle_id is None or e.cycle_id == cycle_id)]

    def tail(self, n: int = 20) -> List[JournalEntry]:
        return self.entries()[-n:]

    def cycles(self) -> List[str]:
        """Identifiants de cycle rencontres, dans l'ordre d'apparition."""
        seen: List[str] = []
        for entry in self:
            if entry.cycle_id and entry.cycle_id not in seen:
                seen.append(entry.cycle_id)
        return seen

    def story(self, cycle_id: Optional[str] = None, limit: int = 0) -> str:
        """
        Le journal en francais, lisible tel quel -- sans LLM.

        C'est le niveau zero de la narration : si cette sortie n'est pas
        comprehensible, aucun modele ne la rendra comprehensible.
        """
        rows = self.entries(cycle_id=cycle_id)
        if limit:
            rows = rows[-limit:]
        return "\n".join(f"  [{e.event.value}] {e.summary}" for e in rows)
