"""
publisher.py - Le pont entre la boucle Python et le cerveau Spring Boot
========================================================================

La boucle Python simule, fait evoluer et juge. Le service Java detient
l'etat vivant et decide ou va le capital reel. Ce module les relie :
a la fin d'un cycle, il pousse la population et le regime lu, et
recupere le plan que le cerveau en tire.

Le service est deliberement facultatif. Si personne n'ecoute, la boucle
le dit et continue : une simulation qui echoue parce qu'un service web
n'est pas demarre serait une dependance absurde.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

from darwin.brain import RiskPolicy
from darwin.contracts import RegimeReading, StrategyRecord

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:8088"


class BrainUnavailable(RuntimeError):
    """Le service ne repond pas. Jamais fatal pour la simulation."""


def strategy_payload(record: StrategyRecord) -> Dict[str, Any]:
    """
    Traduit une strategie pour le service.

    Le genome n'est pas envoye : le cerveau decide ou va le capital, il
    n'a pas besoin de savoir comment la strategie est faite. Moins de
    surface partagee, moins de couplage a maintenir.
    """
    latest = record.latest
    return {
        "strategy_id": record.strategy_id,
        "genome_id": record.genome.genome_id,
        "symbol": record.symbol,
        "stage": record.stage.value,
        "latest": latest.to_dict() if latest else None,
    }


def cycle_payload(population: Sequence[StrategyRecord],
                  reading: RegimeReading,
                  policy: Optional[RiskPolicy] = None,
                  total_capital: float = 100_000.0) -> Dict[str, Any]:
    return {
        "population": [strategy_payload(r) for r in population],
        "regime": reading.to_dict(),
        "policy": asdict(policy or RiskPolicy()),
        "total_capital": total_capital,
    }


def _post(url: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def publish(population: Sequence[StrategyRecord],
            reading: RegimeReading,
            policy: Optional[RiskPolicy] = None,
            total_capital: float = 100_000.0,
            base_url: str = DEFAULT_URL,
            timeout: float = 5.0) -> Dict[str, Any]:
    """
    Pousse un cycle vers le cerveau et retourne ce qu'il en a decide.

    Leve BrainUnavailable si le service ne repond pas -- a l'appelant de
    decider si c'est grave. Dans run_cycle, ce ne l'est pas.
    """
    payload = cycle_payload(population, reading, policy, total_capital)
    try:
        return _post(f"{base_url.rstrip('/')}/api/cycle", payload, timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise BrainUnavailable(
            f"le cerveau a refuse le cycle (HTTP {exc.code}) : {detail}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BrainUnavailable(
            f"cerveau injoignable sur {base_url} ({exc}). "
            f"Le demarrer avec : cd brain-service && mvn spring-boot:run") from exc


def fetch_allocation(base_url: str = DEFAULT_URL,
                     timeout: float = 5.0) -> Dict[str, Any]:
    """Lit le plan de capital en vigueur cote service."""
    try:
        with urllib.request.urlopen(
                f"{base_url.rstrip('/')}/api/allocation", timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            raise BrainUnavailable("aucun cycle n'a encore ete publie") from exc
        raise BrainUnavailable(f"HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BrainUnavailable(f"cerveau injoignable sur {base_url} ({exc})") from exc
