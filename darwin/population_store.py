"""
population_store.py - La population survit d'un lancement a l'autre
=====================================================================

Sans memoire, chaque lancement de darwin tirait une population neuve :
la strategie LIVE d'hier disparaissait, une autre prenait sa place, et
le compte changeait de mains sans que rien ne l'ait justifie.

Ce module enregistre la population apres un cycle d'evolution, et la
relit aux lancements suivants. Deux usages, deux regles :

  EXECUTER   on relit la population telle quelle (stades, evaluations)
             et on ne fait que relire le regime sur les donnees fraiches
             puis allouer. Rapide, et la strategie LIVE reste la meme.

  EVOLUER    on repart des GENOMES enregistres, mais avec stades et
             evaluations remis a zero : ils doivent refaire leurs preuves
             sur tout l'historique. Garder leurs anciennes evaluations
             reviendrait a compter deux fois les memes mondes -- une
             strategie deviendrait LIVE en rejouant le passe qu'elle a
             deja passe.

Fichier : darwin_state/population_<SYMBOLE>_<TF>.json (hors git).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from darwin.contracts import Evaluation, Genome, LifecycleStage, StrategyRecord

STATE_DIR = Path(__file__).resolve().parents[1] / "darwin_state"
FORMAT_VERSION = 1

_EVALUATION_FIELDS = {f.name for f in fields(Evaluation)}
_GENOME_FIELDS = {f.name for f in fields(Genome)}


@dataclass
class StoredPopulation:
    symbol: str
    timeframe: str
    records: List[StrategyRecord]
    generation: int
    saved_at: float                    # horodatage unix de l'enregistrement
    data_end: Optional[float]          # derniere barre vue par l'evolution
    drift_multiplier: float = 1.0      # frein de derive de la derniere evolution

    @property
    def age_days(self) -> float:
        return (time.time() - self.saved_at) / 86400.0

    def genomes(self) -> List[Genome]:
        return [r.genome for r in self.records]


def path_for(symbol: str, timeframe: str, root: Optional[Path] = None) -> Path:
    return Path(root or STATE_DIR) / f"population_{symbol.upper()}_{timeframe.upper()}.json"


def _record_to_dict(record: StrategyRecord) -> Dict[str, Any]:
    return {
        "genome": asdict(record.genome),
        "symbol": record.symbol,
        "stage": record.stage.value,
        "evaluations": [asdict(e) for e in record.evaluations],
        "allocated_fraction": record.allocated_fraction,
        "consecutive_failures": record.consecutive_failures,
        "stage_changed_at": record.stage_changed_at,
        "label": record.label,
    }


def _record_from_dict(d: Dict[str, Any]) -> StrategyRecord:
    genome = Genome(**{k: v for k, v in d["genome"].items() if k in _GENOME_FIELDS})
    evaluations = [Evaluation(**{k: v for k, v in e.items() if k in _EVALUATION_FIELDS})
                   for e in d.get("evaluations", [])]
    return StrategyRecord(
        genome=genome, symbol=d["symbol"], stage=LifecycleStage(d["stage"]),
        evaluations=evaluations,
        allocated_fraction=float(d.get("allocated_fraction", 0.0)),
        consecutive_failures=int(d.get("consecutive_failures", 0)),
        stage_changed_at=float(d.get("stage_changed_at", time.time())),
        label=d.get("label", ""))


def save(records: List[StrategyRecord], symbol: str, timeframe: str,
         generation: int, data_end: Optional[float],
         root: Optional[Path] = None, drift_multiplier: float = 1.0) -> Path:
    """Ecriture atomique : un fichier a moitie ecrit ne doit jamais etre relu."""
    path = path_for(symbol, timeframe, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    living = [r for r in records if r.stage is not LifecycleStage.RETIRED]
    payload = {
        "format": FORMAT_VERSION, "symbol": symbol.upper(),
        "timeframe": timeframe.upper(), "generation": generation,
        "saved_at": time.time(), "data_end": data_end,
        # Borne a [0, 1] a l'ecriture comme a la lecture : un fichier
        # retouche ne doit pas pouvoir AUGMENTER l'exposition.
        "drift_multiplier": min(1.0, max(0.0, float(drift_multiplier))),
        "records": [_record_to_dict(r) for r in living],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load(symbol: str, timeframe: str, root: Optional[Path] = None) -> Optional[StoredPopulation]:
    """None si rien n'est enregistre, ou si le fichier est illisible."""
    path = path_for(symbol, timeframe, root)
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("format") != FORMAT_VERSION:
            return None
        return StoredPopulation(
            symbol=d["symbol"], timeframe=d["timeframe"],
            records=[_record_from_dict(r) for r in d["records"]],
            generation=int(d["generation"]), saved_at=float(d["saved_at"]),
            data_end=d.get("data_end"),
            drift_multiplier=min(1.0, max(0.0, float(d.get("drift_multiplier", 1.0)))))
    except (OSError, ValueError, KeyError, TypeError):
        return None
