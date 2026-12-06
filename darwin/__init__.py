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
