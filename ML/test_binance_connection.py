"""
Test de connexion Binance
Verifie que les cles API fonctionnent correctement
"""

import os
import sys
from pathlib import Path

# Load environment
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')
except ImportError:
    print("Installing python-dotenv...")
    os.system(f"{sys.executable} -m pip install python-dotenv")
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / '.env')

def test_connection():
    print("=" * 60)
    print("  TEST DE CONNEXION BINANCE")
    print("=" * 60)
    print()

    # Check if binance package is installed
    try:
        from binance.client import Client
        from binance.exceptions import BinanceAPIException
    except ImportError:
        print("Installation de python-binance...")
        os.system(f"{sys.executable} -m pip install python-binance")
        from binance.client import Client
        from binance.exceptions import BinanceAPIException

    # Check environment variables
    testnet_key = os.getenv('BINANCE_TESTNET_API_KEY', '')
    testnet_secret = os.getenv('BINANCE_TESTNET_API_SECRET', '')
    live_key = os.getenv('BINANCE_API_KEY', '')
    live_secret = os.getenv('BINANCE_API_SECRET', '')

    print("1. Verification des cles API:")
    print(f"   Testnet Key: {'Configuree' if testnet_key and testnet_key != 'your_binance_testnet_key_here' else 'Non configuree'}")
    print(f"   Testnet Secret: {'Configuree' if testnet_secret and testnet_secret != 'your_binance_testnet_secret_here' else 'Non configuree'}")
    print(f"   Live Key: {'Configuree' if live_key and live_key != 'votre_cle_api_binance_ici' else 'Non configuree'}")
    print()

    # Test testnet connection
    if testnet_key and testnet_secret and testnet_key != 'your_binance_testnet_key_here':
        print("2. Test connexion Testnet...")
        try:
            client = Client(testnet_key, testnet_secret, testnet=True)

            # Test ping
            client.ping()
            print("   [OK] Ping reussi")

            # Get server time
            server_time = client.get_server_time()
            print(f"   [OK] Server time: {server_time}")

            # Get account info
            account = client.get_account()
            print("   [OK] Compte accessible")

            # Show balances
            print()
            print("3. Balances Testnet:")
            balances = account.get('balances', [])
            has_balance = False
            for b in balances:
                try:
                    free = float(b['free'])
                    locked = float(b['locked'])
                    asset = b['asset']
                    if free > 0 or locked > 0:
                        has_balance = True
                        print(f"   {asset}: {free:.8f} (locked: {locked:.8f})")
                except Exception:
                    pass

            if not has_balance:
                print("   Aucun solde. Allez sur https://testnet.binance.vision/ pour obtenir des fonds de test.")

            # Get current prices
            print()
            print("4. Prix actuels (Testnet):")
            for symbol in ['BTCUSDT', 'ETHUSDT', 'SOLUSDT']:
                try:
                    ticker = client.get_symbol_ticker(symbol=symbol)
                    print(f"   {symbol}: ${float(ticker['price']):,.2f}")
                except Exception as e:
                    print(f"   {symbol}: Erreur - {e}")

            print()
            print("=" * 60)
            print("  CONNEXION TESTNET REUSSIE!")
            print("=" * 60)
            print()
            print("Vous pouvez maintenant lancer le bridge Binance:")
            print("  python binance_bridge.py")
            print()
            return True

        except BinanceAPIException as e:
            print(f"   [ERREUR] API Binance: {e.message}")
            print()
            print("Solutions possibles:")
            print("  1. Verifiez vos cles API sur https://testnet.binance.vision/")
            print("  2. Regenerez de nouvelles cles")
            return False

        except Exception as e:
            print(f"   [ERREUR] {type(e).__name__}: {e}")
            return False

    else:
        print("2. Aucune cle testnet configuree!")
        print()
        print("Pour configurer:")
        print("  1. Allez sur https://testnet.binance.vision/")
        print("  2. Connectez-vous avec GitHub")
        print("  3. Generez des cles API")
        print("  4. Editez ML/.env et ajoutez vos cles")
        return False


if __name__ == '__main__':
    success = test_connection()
    sys.exit(0 if success else 1)
