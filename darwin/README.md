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
| `--research` | Claude cherche lui-même le contexte macro sur le web |
| `--overlap 0..0.9` | allonge les fenêtres (nécessaire en H4 et au-delà) |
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
| `diagnose.py` | Dit si le plafond est dans le modèle, les coûts ou l'exécution |
| `broker.py` | Réconciliation plan → ordres, garde-fous, journalisation |
| `platforms.py` | Adaptateurs MT5 et Binance |
| `credentials.py` | Chargement des identifiants, caviardage, contrôle des droits |
| `pilot.py` | Claude révise chaque ordre — peut réduire ou rejeter, jamais grossir |
| `monitor.py` | Superviseur : surveille le compte et **coupe** tout seul |
| `sweep.py` | Où un edge existe-t-il sur la grille des marchés |
| `validate.py` | Cet edge persiste-t-il, ou n'était-ce qu'un épisode |
| `windows_setup.py` | Contrôle de préparation d'une machine Windows |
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
python3 -m unittest discover darwin/tests     # 199 tests
cd brain-service && mvn test                  #  17 tests
```

## Où est le plafond ?

Quand rien n'atteint la production, assouplir les critères cache la cause.

```bash
python3 -m darwin.diagnose --symbol EURUSD --timeframe H4
```

Le diagnostic rejoue le **même monde** avec des signaux parfaits. Une stratégie
qui ne gagne pas d'argent en connaissant le futur a un problème **en aval** du
modèle. Trois verdicts possibles : `MODELE`, `COUTS`, `EXECUTION`.

Mesuré sur ce dépôt : en **H1**, le modèle donne le bon sens dans 50,5 % des cas
— pile ou face, rien à convertir. En **H4**, 53,1 % sur 4 921 cas, et le verdict
bascule sur `EXECUTION`. **Travailler en H4, pas en H1.**

## Passer en exécution réelle

Rien ne part sans armement explicite (`dry_run=True` par défaut). Le plan est
une **cible**, pas un flux d'ordres : on lit la position réelle et on n'envoie
que l'écart. Rejouer un plan inchangé n'envoie rien.

```bash
python3 -m darwin.platforms --check paper      # lecture seule
python3 -m darwin.platforms --check mt5
```

Les garde-fous bornent le plan sans le lire : taille par ordre, nombre d'ordres
par cycle, exposition totale, fraîcheur du plan, arrêt d'urgence. **Les
fermetures échappent toujours au plafond d'exposition** — sinon un compte trop
exposé devient un piège.

**Déploiement Windows : [WINDOWS.md](WINDOWS.md)** — la séquence du réveil.

**Guide complet : [BRANCHEMENT.md](BRANCHEMENT.md)** — où mettre les clés,
réglages Binance et MT5, et pourquoi IQ Option n'est pas branché.

```bash
python3 -m darwin.credentials --template > ~/.config/darwin/credentials.toml
chmod 600 ~/.config/darwin/credentials.toml   # le code refuse un fichier plus permissif
python3 -m darwin.credentials                 # ce qui est configuré, sans rien révéler
```

### Les quatre étapes avant d'engager du capital

1. `--check` en lecture seule : connexion, compte, prix
2. un cycle complet en `dry_run=True`, puis relire le journal
3. compte de démonstration, taille minimale, quelques jours
4. seulement ensuite, du capital réel

Sauter une étape n'accélère rien : ça déplace la découverte du bug vers le
moment où il coûte de l'argent.

## Ce qui n'est pas fait

- **Les adaptateurs ne sont pas éprouvés en réel.** MT5 et Binance n'ont jamais
  tourné contre la vraie plateforme — ni terminal, ni compte, ni clé n'étaient
  disponibles. `verified_live = False` le dit dans le code. La réconciliation et
  les garde-fous, eux, sont testés contre `PaperBroker`.
- **IQ Option n'est délibérément pas adapté.** Un pari à échéance fixe n'a pas de
  position à réconcilier : « réduire de 3 % » n'existe pas. Voir
  `BinaryOptionsNotSupported`.
- **`MetaTrader5` est Windows-only.** Toute la boucle `darwin/` tourne sur
  Linux ; MT5 ne sert qu'au bout de la chaîne.
- **Rien n'a encore atteint `LIVE`** sur ces données. C'est le comportement
  correct : la sélection refuse de financer ce qui n'a pas tenu sur plusieurs
  périodes.
