# Déploiement Windows — à faire au réveil

Une seule commande dit ce qui manque :

```cmd
python -m darwin.windows_setup
```

Elle est en **lecture seule** : elle n'installe rien, ne modifie rien, ne se
connecte à aucun courtier. Chaque point manquant vient avec son remède, et les
points *bloquants* sont distingués des optionnels.

---

## Installation

```cmd
git clone https://github.com/wakilou1709/Robots-Trading.git
cd Robots-Trading
git lfs install
git lfs pull --include="ML/data/**"

python -m pip install numpy pandas pyarrow scikit-learn scipy joblib
python -m pip install MetaTrader5 python-binance anthropic
```

`MetaTrader5` n'existe **qu'en version Windows** — c'est la seule raison pour
laquelle cette machine est nécessaire.

## Le terminal MT5

Le paquet Python parle **au terminal**, pas au courtier. Donc :

1. lancer MetaTrader 5 et s'y connecter
2. *Outils → Options → Expert Advisors → cocher « Autoriser le trading algorithmique »*
3. laisser le terminal ouvert

```cmd
python -m darwin.platforms --check mt5
```

Le contrôle affiche le numéro de compte, le serveur, et surtout **`DEMONSTRATION`
ou `REEL`** — lu depuis MT5, pas deviné.

## Les identifiants

```cmd
mkdir %USERPROFILE%\.config\darwin
python -m darwin.credentials --template > %USERPROFILE%\.config\darwin\credentials.toml
notepad %USERPROFILE%\.config\darwin\credentials.toml
```

Le plus sûr pour MT5 : **laisser `login = 0`** et connecter le terminal à la
main. Aucun mot de passe ne transite alors par le programme.

Pour la clé Anthropic (narrateur, contexte, pilote) :

```cmd
setx ANTHROPIC_API_KEY "..."
```

Puis **rouvrir le terminal** — `setx` ne s'applique qu'aux nouveaux processus.
Sans cette clé, le système tourne mais sans second regard sur les ordres.

---

## La séquence

### 1. Lecture seule

```cmd
python -m darwin.windows_setup
python -m darwin.platforms --check mt5
```

### 2. Où un edge existe-t-il, sur TES données

```cmd
python -m darwin.sweep
```

Mesuré ici : **8 marchés sur 20** dépassent le seuil, dont 6 paires JPY.
Validé hors échantillon sur GBPJPY, EURJPY et USDJPY en H4 — l'edge tient sur
la période la plus récente.

### 3. Évolution, sans rien envoyer

```cmd
python -m darwin.run_cycle --symbol USDJPY --timeframe H4 ^
    --generations 8 --population 40 --overlap 0.5 --narrate
```

`dry_run` est actif par défaut : **rien ne part**. `--narrate` fait raconter le
cycle en français.

Résultat obtenu cette nuit : 5 stratégies promues en production, et le cerveau
a alloué 25 % du capital à l'une d'elles. Sur GBPJPY il a **refusé d'allouer**
malgré 6 stratégies en production, parce qu'elles perdent dans le régime
courant — c'est le comportement voulu.

### 4. Compte de démonstration, garde-fous serrés

```python
from darwin.broker import ExecutionEngine, ExecutionGuards
from darwin.platforms import from_credentials
from darwin.pilot import Pilot

guards = ExecutionGuards(
    dry_run=False,              # armé
    max_order_fraction=0.01,    # 1 % du capital par ordre
    max_total_exposure=0.05,    # 5 % d'exposition
    max_orders_per_cycle=3,
)
engine = ExecutionEngine(from_credentials("mt5"), guards,
                         journal=journal, pilot=Pilot())
```

On ne vérifie pas la rentabilité ici, mais **la mécanique** : les ordres
partent-ils, à la bonne taille, le compte converge-t-il vers la cible,
rejouer un plan inchangé n'envoie-t-il rien ?

### 5. Le superviseur, en permanence

```cmd
python -m darwin.monitor --platform mt5 --interval 60 --symbols GBPJPY
```

`--symbols` liste les marchés que darwin trade : une position darwin sur un
autre symbole est traitée comme un emballement.

Il lit le compte toutes les minutes et **coupe tout seul** sur : drawdown de
15 %, perte journalière de 5 %, position qu'il n'a pas ouverte, courtier muet
trois fois de suite, plan périmé depuis une heure, ou emballement du nombre
d'ordres.

Pour couper, il écrit `darwin_state/ARRET` (avec la raison). `darwin.trade`
lit ce fichier avant chaque passe et n'envoie plus rien tant qu'il existe.

Il peut **arrêter, jamais démarrer**. Remettre en marche est une décision
humaine, prise en relisant le journal : supprimer `darwin_state/ARRET`.

### 6. Capital réel

Seulement après plusieurs jours d'étape 4 sans surprise, et en desserrant les
garde-fous **progressivement**.

---

## Claude aux commandes

Avec `pilot=Pilot()`, Claude voit **chaque ordre avant qu'il ne parte**, avec le
compte, le plan, le régime et le journal récent. Il rend un verdict par ordre,
en français, lisible dans l'interface :

```
Revision : 2/3 approuve(s), 1 reduit(s), 1 rejete(s).
Le lot concentre 38 % du capital sur le yen alors que le régime vient
de basculer en volatil. Le troisième ordre double une position déjà
ouverte sans que le plan l'explique.
```

**Ce qu'il peut faire** : approuver, réduire, rejeter.

**Ce qu'il ne peut pas faire** : agrandir un ordre, en ajouter un, changer un
symbole ou un sens, lever l'arrêt d'urgence. La contrainte est appliquée en
Python *après* sa réponse — pas demandée dans la consigne. Une règle qu'on
demande poliment n'est pas une contrainte.

---

## Suivre dans l'interface

Le service Spring Boot sert l'état et le diffuse en temps réel :

```cmd
cd brain-service
mvnw.cmd spring-boot:run
```

| Endpoint | Rôle |
|---|---|
| `GET /api/state` | population, régime, allocation |
| `GET /api/allocation` | le plan en vigueur |
| `GET /api/journal?limit=50` | les décisions, en français |
| `WS /ws/live` | diffusion temps réel |

Et le tableau de bord existant reste sur `http://localhost:5000`.

---

## Ce qui n'a pas été vérifié

Les adaptateurs MT5 et Binance **n'ont jamais tourné contre les vraies
plateformes** — aucun terminal ni compte n'était disponible pendant leur
écriture. `verified_live = False` le dit dans le code.

Ce qui *est* testé : réconciliation, garde-fous, pilote, caviardage des
secrets, refus des fichiers mal protégés, détection des mondes vides.

L'étape 1 existe exactement pour ça. Si `--check` renvoie quelque chose
d'inattendu, la sortie ne contient aucun secret — elle est sûre à partager.
