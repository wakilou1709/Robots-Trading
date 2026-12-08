"""
llm_config.py - Configuration centrale des appels Claude
=========================================================

Un seul endroit pour choisir le modele Claude utilise par darwin, et
l'effort de reflexion par role. Les trois modules qui parlent a Claude
(pilot.py, narrator.py, context.py, explainer.py, strategy_reviewer.py,
drift_detector.py) importent d'ici.

POURQUOI UNE CONFIG CENTRALE
-----------------------------
Avant : chaque module hardcodait son DEFAULT_MODEL. Changer de modele
demandait d'editer plusieurs fichiers, et le risque d'oublier etait
reel. Un seul import ici suffit maintenant.

LES VARIABLES D'ENVIRONNEMENT
------------------------------
  DARWIN_CLAUDE_MODEL   remplace le modele par defaut (toute occurrence)
  DARWIN_CLAUDE_EFFORT  remplace l'effort par defaut pour les roles sans
                        valeur fixee (valeurs : low, medium, high, xhigh, max)

Un role peut forcer son effort via `effort_for()` : par exemple le
reviewer d'ordres reste en "low" meme si l'operateur monte le default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

#: Modele par defaut. Opus 5.5 = raisonnement le plus fin, plus cher que
#: Sonnet. Pour reduire la facture, exporter DARWIN_CLAUDE_MODEL=claude-sonnet-5-5
#: en gardant le meme SDK.
#: Note Opus 5.5 : son effort par defaut est "medium" (pas "high") ; ici
#: chaque role fixe le sien explicitement, donc rien ne change.
DEFAULT_MODEL = "claude-opus-5-5"

#: Effort par role. Les roles rapides (reviewer d'ordres en boucle de
#: trading) restent en "low" ; les roles d'analyse profonde ("drift",
#: "strategy review") peuvent monter.
_EFFORT_BY_ROLE: dict[str, str] = {
    "pilot": "low",           # dans la boucle d'execution : rapide
    "context": "low",         # multiplicateur simple a calculer
    "narrator": "medium",     # recit, mais court
    "explainer": "medium",    # repond a une question operateur
    "strategy_review": "high",  # audit profond d'une strategie
    "drift_detector": "high",  # lecture de plusieurs cycles
}

Effort = Literal["low", "medium", "high", "xhigh", "max"]


def model_for(role: str = "default") -> str:
    """
    Modele a utiliser pour un role.

    Pour l'instant, tous les roles utilisent le meme modele. Separer
    role et modele ici permet plus tard de router des roles bon marche
    vers Sonnet et les roles d'audit vers Opus, sans toucher les
    appelants.
    """
    override = os.environ.get("DARWIN_CLAUDE_MODEL")
    if override:
        return override
    return DEFAULT_MODEL


def effort_for(role: str, fallback: str = "medium") -> str:
    """
    Effort de reflexion pour un role.

    L'ordre de priorite :
      1. une valeur explicite dans _EFFORT_BY_ROLE
      2. la variable DARWIN_CLAUDE_EFFORT
      3. le fallback passe par l'appelant
    """
    if role in _EFFORT_BY_ROLE:
        return _EFFORT_BY_ROLE[role]
    return os.environ.get("DARWIN_CLAUDE_EFFORT", fallback)


@dataclass(frozen=True)
class LLMCallSettings:
    """Reglages d'un appel Claude. Immuable : clair, pas de surprise."""
    model: str
    effort: str
    max_tokens: int

    @classmethod
    def for_role(cls, role: str, max_tokens: int = 16000) -> "LLMCallSettings":
        return cls(model=model_for(role),
                   effort=effort_for(role),
                   max_tokens=max_tokens)


def _load_key_from_windows_user_env() -> None:
    """
    Recupere ANTHROPIC_API_KEY depuis les variables utilisateur Windows
    si le processus ne l'a pas heritee.

    Pourquoi : une variable ajoutee avec setx / les parametres Windows
    n'est visible que des terminaux ouverts APRES son ajout. Un terminal,
    un IDE ou MetaTrader deja ouverts la ratent, et darwin passait alors
    en mode degrade sans prevenir. On la lit ici directement dans le
    registre (HKCU\\Environment) : aucune copie de la cle sur disque.
    Les tests coupent ce chargement (DARWIN_NO_KEY_AUTOLOAD).
    """
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return
    from darwin.credentials import windows_user_env
    value = windows_user_env("ANTHROPIC_API_KEY")
    if value:
        os.environ["ANTHROPIC_API_KEY"] = value


_load_key_from_windows_user_env()


def api_key_present() -> bool:
    """Vrai si ANTHROPIC_API_KEY est dans l'environnement."""
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
