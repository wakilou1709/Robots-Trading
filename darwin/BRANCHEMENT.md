# Brancher tes comptes pour un test réel

## Avant tout

**Ne colle jamais une clé ou un mot de passe dans une conversation.** Ni ici, ni
dans un ticket, ni dans un commit. Si une clé a traîné quelque part, révoque-la
et génères-en une autre — c'est gratuit et immédiat.

**Le branchement réel se fait sur ta machine, pas dans un conteneur cloud.** Un
conteneur de session est éphémère et partagé avec l'infrastructure : il est
recyclé après inactivité, et tout ce qui y passe est à considérer comme exposé.

`darwin/` est sur la branche `claude/brave-volta-9w4gvl`, pas sur `main`.

```bash
git clone -b claude/brave-volta-9w4gvl \
    https://github.com/wakilou1709/Robots-Trading.git
cd Robots-Trading
python3 -m pip install numpy pandas pyarrow scikit-learn scipy joblib
```

## Où mettre les identifiants

Deux sources, l'environnement l'emportant sur le fichier.

**Option A — variables d'environnement (préférable).** Rien sur le disque.

```bash
export DARWIN_BINANCE_API_KEY=...
export DARWIN_BINANCE_API_SECRET=...
export DARWIN_BINANCE_TESTNET=true
```

**Option B — fichier local, hors du dépôt.**

```bash
mkdir -p ~/.config/darwin
python3 -m darwin.credentials --template > ~/.config/darwin/credentials.toml
chmod 600 ~/.config/darwin/credentials.toml
$EDITOR ~/.config/darwin/credentials.toml
```

Le `chmod 600` n'est pas décoratif : **le code refuse de lire un fichier que
d'autres comptes peuvent lire.** Sur une machine partagée ou un VPS, un `cat`
suffirait sinon à tout prendre.

Vérifier sans rien révéler :

```bash
python3 -m darwin.credentials
```

```
  [binance]
    api_key      ••••••••90 (39 caracteres)
    api_secret   ••••••••21 (36 caracteres)
    mode         DEMONSTRATION
```

Seuls la longueur et les deux derniers caractères apparaissent : assez pour
reconnaître « j'ai collé la mauvaise clé », pas assez pour s'en servir.

---

## Binance

### 1. Compte de démonstration d'abord

Le testnet est un environnement **séparé**, avec ses propres clés — celles de
ton compte réel n'y fonctionnent pas, et c'est voulu. Les clés se créent sur
`testnet.binance.vision` (connexion par compte GitHub), et le code y pointe
automatiquement quand `testnet = true`.

```toml
[binance]
api_key = "<clé du testnet>"
api_secret = "<secret du testnet>"
quote_asset = "USDT"
testnet = true
```

```bash
python3 -m darwin.platforms --check binance
```

La commande est en **lecture seule** : elle lit le compte et les prix, elle
n'envoie rien et ne prépare aucun ordre.

### 2. Passage au compte réel

Sur le compte réel, en créant la clé :

| Permission | Réglage | Pourquoi |
|---|---|---|
| Lecture | ✅ activée | nécessaire pour lire le solde |
| Trading spot | ✅ activée | nécessaire pour exécuter |
| **Retraits** | ❌ **jamais** | une clé volée ne doit pas pouvoir vider le compte |
| Marge / futures | ❌ sauf besoin | surface d'attaque inutile |
| Restriction IP | ✅ ton IP fixe | la protection la plus efficace du lot |

Puis `testnet = false`. Le code le répète à chaque lancement :
`mode REEL — argent engage`.

---

## MetaTrader 5

### Le point à comprendre

**Le paquet Python se connecte au terminal MT5, pas au courtier.** Le terminal
doit tourner sur la même machine, connecté, avec le trading algorithmique
autorisé (*Outils → Options → Expert Advisors → Autoriser le trading
algorithmique*).

Conséquence : `MetaTrader5` n'existe qu'en version **Windows**. Sur Ubuntu, le
`--check` échoue avec le motif exact plutôt qu'une erreur obscure.

### Trois montages possibles

| Montage | Ce qu'il faut | Quand |
|---|---|---|
| Tout sur Windows | MT5 + Python sur la même machine | le plus simple |
| Windows pour MT5, Linux pour le reste | pont réseau entre les deux | tu veux garder ton Ubuntu |
| MT5 sous Wine | Wine + Python Windows dans le même préfixe | fragile, en dernier recours |

Le montage recommandé est le deuxième : MT5 reste sur Windows, l'EA pousse ses
données via le pont HTTP déjà présent (`/api/mt5/update`), et toute la boucle
`darwin/` tourne sur Ubuntu.

### Connexion

Le plus sûr est de **ne mettre aucun mot de passe** : connecte le terminal à la
main, et laisse `login` à `0`. Le code se raccroche à la session ouverte, aucun
mot de passe ne transite par le programme.

```toml
[mt5]
login = 0
password = ""
server = ""
```

Si tu veux une connexion automatique (serveur sans surveillance) :

```toml
[mt5]
login = 5012345            # numéro de compte de DÉMONSTRATION
password = "..."
server = "MetaQuotes-Demo"
```

```bash
python3 -m darwin.platforms --check mt5
```

Le `--check` lit le type de compte depuis MT5 et l'affiche : **`DEMONSTRATION`
ou `REEL`**. Il n'est pas deviné.

---

## IQ Option

**Délibérément non branché.** Les options binaires sont des paris à échéance
fixe : il n'y a pas de position à réconcilier. « Réduire de 3 % » n'existe pas
quand la seule action possible est « miser X sur 5 minutes ». Le brancher sur ce
moteur produirait des ordres absurdes.

Pour les binaires, `ML/iqoption_bridge.py` reste adapté — il est piloté par
signal, pas par état cible.

---

## Les quatre étapes, dans l'ordre

Sauter une étape n'accélère rien : ça déplace la découverte du bug vers le
moment où il coûte de l'argent.

### 1. Lecture seule

```bash
python3 -m darwin.credentials                    # ce qui est configuré
python3 -m darwin.platforms --check binance      # connexion, compte, prix
```

### 2. Simulation, puis relire le journal

```bash
python3 -m darwin.run_cycle --symbol EURUSD --timeframe H4 \
    --generations 6 --population 24 --overlap 0.5
```

`dry_run = True` est le défaut : **rien ne part**. Le journal montre chaque
ordre qui *aurait* été envoyé, et pourquoi il aurait été accepté ou refusé.

Lis-le vraiment. C'est là qu'on voit les tailles aberrantes.

### 3. Compte de démonstration, taille minimale, plusieurs jours

Arme l'exécution en laissant les garde-fous serrés :

```python
from darwin.broker import ExecutionEngine, ExecutionGuards
from darwin.platforms import from_credentials

guards = ExecutionGuards(
    dry_run=False,              # armé
    max_order_fraction=0.01,    # 1 % du capital par ordre
    max_total_exposure=0.05,    # 5 % d'exposition totale
    max_orders_per_cycle=3,
)
engine = ExecutionEngine(from_credentials("binance"), guards, journal=journal)
```

Ce qu'on vérifie ici n'est pas la rentabilité mais la **mécanique** : les ordres
partent-ils, sont-ils de la bonne taille, le compte converge-t-il vers la cible,
rejouer un plan inchangé n'envoie-t-il rien ?

### 4. Capital réel

Seulement après que l'étape 3 a tourné plusieurs jours sans surprise. Et en
desserrant les garde-fous **progressivement**, pas d'un coup.

---

## Les garde-fous

Ils bornent le plan sans le lire. Un cerveau qui déraille reste enfermé.

| Garde-fou | Défaut | Effet |
|---|---|---|
| `dry_run` | `True` | rien ne part |
| `kill_switch` | `False` | refuse tout, même armé |
| `max_order_fraction` | `0.10` | taille maximale d'un ordre |
| `max_orders_per_cycle` | `10` | une boucle emballée se voit ici |
| `max_total_exposure` | `0.80` | exposition **que l'ordre créerait** |
| `max_plan_age_seconds` | `300` | un plan périmé ne s'exécute pas |
| `min_order_fraction` | `0.005` | pas de miettes qui paient surtout des frais |

**Les fermetures échappent toujours au plafond d'exposition** — sinon un compte
trop exposé ne pourrait plus se dégager, et le garde-fou deviendrait un piège.

---

## Si quelque chose tourne mal

```python
guards.kill_switch = True     # refuse tout ordre, immédiatement
```

Puis solder à la main chez le courtier, et relire le journal : chaque intention
y est écrite **avant** l'envoi, donc « qu'as-tu essayé de faire à 14h32 » a une
réponse même quand le courtier n'a jamais répondu.

---

## Ce qui n'a pas été vérifié

Les adaptateurs MT5 et Binance **n'ont jamais tourné contre les vraies
plateformes** — ni terminal, ni compte, ni clé n'étaient disponibles pendant
leur écriture. `verified_live = False` le dit dans le code.

Ce qui *est* testé : la réconciliation, les garde-fous, le caviardage des
secrets, le refus des fichiers mal protégés — 175 tests contre `PaperBroker`.

C'est précisément pour ça que les étapes 1 à 3 existent.
