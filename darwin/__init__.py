"""
darwin - Organisme de trading auto-evolutif
===========================================

Quatre couches en boucle fermee :

    arena    (le monde)    -> juge toutes les strategies dans un monde identique
    factory  (l'evolution) -> fait naitre, muter, promouvoir et retirer les strategies
    brain    (le systeme nerveux) -> alloue le capital selon le regime de marche
    journal  (la memoire)  -> enregistre chaque decision, pour audit et narration

Le vocabulaire commun des quatre couches vit dans contracts.py.
"""

__version__ = "0.1.0"

import sys as _sys

# Sortie redirigee (fichier, tache planifiee, pipe) : Windows choisit
# cp1252, qui ne connait pas les traits de cadre ni les guillemets
# francais. Un caractere remplace par « ? » vaut mieux qu'un superviseur
# qui meurt sur un print.
for _stream in (_sys.stdout, _sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(errors="replace")
        except (ValueError, OSError):
            pass
