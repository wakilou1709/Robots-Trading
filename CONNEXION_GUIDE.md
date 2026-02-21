# ProTrendEA - Guide de Connexion Multi-Plateforme

Ce guide explique comment connecter chaque robot de trading a sa plateforme respective.

---

## Architecture du Systeme

```
                    +-------------------+
                    |  Dashboard Web    |
                    |  http://localhost:5000
                    +--------+----------+
                             |
         +-------------------+-------------------+
         |                   |                   |
+--------v--------+ +--------v--------+ +--------v--------+
|   MT5 Servers   | | Binance Bridge  | |IQ Option Bridge |
+--------+--------+ +-----------------+ +-----------------+
         |
    +----+----+----+
    |    |    |    |
+---v--+ +--v--+ +-v---+
|Forex | |Gold | |Indices
|5556  | |5557 | |5559 |
+------+ +-----+ +-----+
```

---

## 1. Demarrage Rapide

### Option A: Demarrer TOUS les serveurs
```batch
# Double-cliquez sur:
start_all_trading.bat
```

### Option B: Demarrer par categorie
```batch
# MT5 seulement (Forex, Gold, Indices)
start_mt5_only.bat

# Crypto seulement (Binance)
start_crypto.bat

# Binary seulement (IQ Option)
start_binary.bat
```

### Option C: Ligne de commande Python
```bash
cd ML
python run_all_servers.py              # Tous les serveurs
python run_all_servers.py --mt5        # MT5 seulement
python run_all_servers.py --forex      # Forex seulement
python run_all_servers.py --gold       # Gold seulement
python run_all_servers.py --indices    # Indices seulement
python run_all_servers.py --crypto     # Binance seulement
python run_all_servers.py --binary     # IQ Option seulement
```

---

## 2. Connexion MT5 (Forex, Gold, Indices)

### 2.1 Prerequis
1. MetaTrader 5 installe et connecte a votre broker
2. Python ML servers en cours d'execution
3. Fichiers EA compiles (.ex5)

### 2.2 Compilation des Expert Advisors

1. Ouvrez MetaEditor depuis MT5 (F4)
2. Ouvrez chaque fichier EA:
   - `Experts/ProTrendEA.mq5` (Forex)
   - `Experts/GoldTradingEA.mq5` (Gold)
   - `Experts/IndicesTradingEA.mq5` (Indices)
3. Compilez chaque fichier (F7)
4. Verifiez qu'il n'y a pas d'erreurs

### 2.3 Configuration des Ports

| Robot | Port | Symboles |
|-------|------|----------|
| Forex (ProTrendEA) | 5556 | EURUSD, GBPUSD, etc. |
| Gold (GoldTradingEA) | 5557 | XAUUSD, XAUEUR, etc. |
| Indices (IndicesTradingEA) | 5559 | US500, US100, US30, DE40, UK100 |

### 2.4 Installation sur MT5

1. Demarrez les serveurs ML:
   ```bash
   python run_all_servers.py --mt5
   ```

2. Dans MT5:
   - Ouvrez le graphique du symbole souhaite (ex: XAUUSD H1)
   - Outils > Options > Expert Advisors:
     - [x] Autoriser le trading automatise
     - [x] Autoriser les imports DLL
   - Glissez l'EA sur le graphique
   - Configurez les parametres (port, risque, etc.)
   - Cliquez OK

3. Verifiez la connexion:
   - L'icone EA doit etre verte
   - Onglet Experts: "ML Server connecte" ou similaire

### 2.5 Depannage MT5

**Erreur: "ML Server non disponible"**
- Verifiez que le serveur Python est lance
- Verifiez le firewall Windows (autoriser Python)
- Testez avec: `telnet 127.0.0.1 5557` (Gold par exemple)

**Erreur: "Impossible de charger l'EA"**
- Recompilez le fichier .mq5
- Verifiez les fichiers Include/ sont presents

---

## 3. Connexion Binance (Crypto)

### 3.1 Creation des Cles API

1. Connectez-vous a [Binance](https://www.binance.com)
2. Allez dans: Profil > API Management
3. Creez une nouvelle API key:
   - Nom: "ProTrendEA Trading Bot"
   - Permissions:
     - [x] Enable Reading
     - [x] Enable Spot & Margin Trading
     - [ ] Enable Withdrawals (JAMAIS!)
4. Ajoutez votre IP a la whitelist
5. Copiez la cle API et le secret

### 3.2 Configuration Testnet (Recommande pour tests)

1. Allez sur [Binance Testnet](https://testnet.binance.vision/)
2. Connectez-vous avec GitHub
3. Generez des cles testnet
4. Copiez les cles

### 3.3 Configuration

Editez le fichier `ML/.env`:
```env
# Mode Testnet (recommande pour debuter)
BINANCE_TESTNET_API_KEY=votre_cle_testnet
BINANCE_TESTNET_API_SECRET=votre_secret_testnet
BINANCE_USE_TESTNET=true

# OU Mode Live (avec precaution!)
# BINANCE_API_KEY=votre_cle_live
# BINANCE_API_SECRET=votre_secret_live
# BINANCE_USE_TESTNET=false
```

### 3.4 Demarrage

```bash
# Demarrer le bridge Binance
python run_all_servers.py --crypto

# Ou directement
python binance_bridge.py
```

### 3.5 Depannage Binance

**Erreur: "Invalid API key"**
- Verifiez que les cles sont correctes
- Verifiez que l'IP est dans la whitelist
- Verifiez que vous utilisez testnet OU live, pas les deux

**Erreur: "Insufficient balance"**
- En testnet: regenerez des fonds sur le site testnet
- En live: verifiez votre solde USDT

---

## 4. Connexion IQ Option (Binary)

### 4.1 Prerequis

- Compte IQ Option (meme en mode demo)
- Python avec `iqoptionapi` installe

### 4.2 Configuration

Editez le fichier `ML/config/iqoption_config.yaml`:
```yaml
connection:
  email: "votre_email@example.com"
  password: "votre_mot_de_passe"
  mode: "PRACTICE"  # PRACTICE ou REAL
```

**IMPORTANT:** Utilisez TOUJOURS le mode PRACTICE d'abord!

### 4.3 Demarrage

```bash
# Demarrer le bridge IQ Option
python run_all_servers.py --binary

# Ou directement
python iqoption_bridge.py
```

### 4.4 Depannage IQ Option

**Erreur: "Authentication failed"**
- Verifiez email et mot de passe
- Desactivez 2FA temporairement si active

**Erreur: "Market closed"**
- IQ Option ferme certains actifs le weekend
- Attendez l'ouverture du marche

---

## 5. Dashboard Web

Le dashboard est accessible a:
- **Command Center:** http://localhost:5000/unified
- **Forex:** http://localhost:5000
- **Gold:** http://localhost:5000/gold
- **Crypto:** http://localhost:5000/crypto
- **Binary:** http://localhost:5000/binary
- **Indices:** http://localhost:5000/indices

### Fonctionnalites
- Vue en temps reel des predictions ML
- Historique des trades
- Activation/desactivation du trading
- Alertes et notifications

---

## 6. Resultats d'Entrainement

### Forex
- Precision moyenne: 52.96%
- Meilleur: EURGBP 56.52%

### Gold
- Precision moyenne: 58.37%
- Meilleur: XAUEUR 83.49% @ 75% confiance

### Indices
- Precision moyenne: 81.46%
- Meilleur: US30 85.68% (100% @ 60% confiance)

### Crypto
- Direction: 71.88%
- Regime: 83.07%

### Binary
- Base: 53.35%
- @ 70% confiance: 75.46%

---

## 7. Checklist de Demarrage

### Avant de trader:

- [ ] Fichier `.env` configure avec les cles API
- [ ] Serveurs ML demarres (`start_all_trading.bat`)
- [ ] Dashboard accessible (http://localhost:5000)
- [ ] EAs compiles si MT5
- [ ] Mode DEMO/TESTNET active pour les premiers tests
- [ ] Risk management configure (1-2% max par trade)

### Premiers pas recommandes:

1. Testez d'abord en mode demo/testnet pendant 1-2 semaines
2. Analysez les performances sur le dashboard
3. Ajustez les seuils de confiance si necessaire
4. Passez en mode live progressivement avec des petits montants

---

## 8. Support

En cas de probleme:
1. Verifiez les logs dans `ML/logs/`
2. Consultez l'onglet Experts dans MT5
3. Verifiez la connexion reseau

Bonne chance avec votre trading!
