# darwin — organisme de trading auto-évolutif

Les stratégies ne sont plus écrites. Elles sont cultivées, jugées dans un monde
identique pour toutes, financées selon le régime de marché, et retirées quand
elles cessent de convaincre.

```
        🧠 CERVEAU (alloue le capital, coupe ce qui décroche)
              ▲                              │
     fitness  │                              │ décisions
              │                              ▼
        🏭 USINE  ──génère / tue──►  POPULATION DE STRATÉGIES
              ▲                              │
     verdict  │                              │ s'entraînent
              │                              ▼
        🌍 ARÈNE (le monde : spread, slippage, latence réels)
              ▲
              │ contexte (macro, nouvelles)
        👁️ LLM — réduit l'exposition et raconte le cycle en français
```

## Démarrage

```bash
# Dépendances
python3 -m pip install numpy pandas pyarrow scikit-learn scipy joblib
git lfs pull --include='ML/data/**'      # les données sont en Git LFS

# Un tour complet de la boucle
python3 -m darwin.run_cycle --generations 3 --population 16
```

Options utiles :

| Option | Effet |
|---|---|
| `--generations N` | N générations, chacune sur **une période différente** |
| `--population N` | taille de la population |
| `--oracle` | signaux qui voient le futur — plafond théorique, irréalisable |
| `--context FICHIER` | évalue un contexte macro pour **réduire** l'exposition |
| `--narrate` | fait raconter le cycle en français |
| `--publish [URL]` | publie vers le cerveau Spring Boot et vérifie l'accord |

## Les règles que le code applique

**Le monde fait foi.** Deux évaluations ne sont comparables que si leur
`world_id` est identique. Ce hash couvre les données, la période, le modèle de
coûts et la graine. Un backtest cherry-pické ne peut pas entrer en concurrence
avec un autre.

**Les preuves dégonflent la chance.** +60 % sur 12 trades perd contre +25 % sur
300. Une stratégie qui ne trade jamais obtient 0, pas un score neutre.

**Le témoin fait foi.** Un génome reproduisant les réglages actuels du dépôt
court dans chaque monde. Une stratégie ne gagne du capital qu'en le battant —
sinon le rapport dit que l'évolution n'a rien apporté.

**On monte lentement, on descend vite.** Promouvoir exige plusieurs évaluations
crédibles sur des **périodes distinctes** ; une seule mauvaise suffit à
rétrograder. Se tromper en promouvant coûte de l'argent, se tromper en
rétrogradant coûte une opportunité.

**Ne rien investir est une décision.** Si rien ne mérite le capital, il reste en
réserve et le journal dit pourquoi.

**Le LLM ne peut que réduire le risque.** Un modèle qui lit des textes écrits
par des tiers est manipulable. Son ajustement est borné dans `[0.10, 1.00]` :
au pire on coupe, jamais on n'augmente. Voir `context.py`.

## Modules

| Fichier | Rôle |
|---|---|
| `contracts.py` | Le vocabulaire commun : génome, monde, évaluation, allocation |
| `regime.py` | **Une seule** définition du régime, par percentiles — portable entre symboles |
| `arena.py` | Le monde scellé ; sources de signaux honnête (walk-forward) ou oracle |
| `factory.py` | Population : naissance, mutation, croisement, promotion, retrait |
| `brain.py` | Régime → budget de risque → allocation (implémentation de référence) |
| `journal.py` | Mémoire append-only, lisible en français **sans** LLM |
| `narrator.py` | Raconte un cycle ; se replie sur le journal brut sans clé API |
| `context.py` | Évalue un contexte externe ; ne peut que réduire l'exposition |
| `publisher.py` | Pont vers le cerveau Spring Boot |
| `conformance.py` | Les cas de référence qui empêchent les deux cerveaux de diverger |

## Le cerveau Spring Boot

```bash
cd brain-service && mvn spring-boot:run          # port 8088
```

| Endpoint | Rôle |
|---|---|
| `GET /api/health` | état du service |
| `GET /api/state` | population, régime, allocation |
| `GET /api/allocation` | le plan en vigueur (**503** tant qu'aucun cycle) |
| `POST /api/cycle` | ingestion d'un cycle depuis Python |
| `GET /api/journal?limit=N` | les N dernières entrées du journal |
| `WS /ws/live` | diffusion temps réel |

La logique d'allocation existe en Python **et** en Java. Pour qu'elles ne
divergent jamais :

```bash
python3 -m darwin.conformance --write    # après toute modification des règles
cd brain-service && mvn test             # le Java rejoue les mêmes cas
```

Le test Java recalcule la fitness depuis les métriques brutes plutôt que de la
lire — il vérifie la règle, pas une recopie.

## Narration et contexte : la clé API

`narrator.py` et `context.py` appellent l'API Claude. **Sans identifiants, les
deux se dégradent proprement** : le narrateur rend le journal brut, le contexte
laisse l'exposition inchangée. La boucle ne dépend jamais d'un service externe.

Pour activer le chemin réel, il faut `ANTHROPIC_API_KEY` dans l'environnement.

## Tests

```bash
python3 -m unittest discover darwin/tests     # 116 tests
cd brain-service && mvn test                  #  17 tests
```

## Ce qui n'est pas fait

- **Aucune source de contexte branchée.** `context.py` évalue un texte que tu
  lui donnes. Brancher un fil de nouvelles est un choix délibéré, pas un défaut
  silencieux.
- **Pas d'exécution live.** La boucle simule et alloue ; rien n'envoie d'ordre.
  Le pont vers MT5 reste à écrire.
- **`MetaTrader5` est Windows-only.** Toute la boucle `darwin/` tourne sur
  Linux ; MT5 ne sert qu'au bout de la chaîne.
