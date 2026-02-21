"""
Test de connexion IQ Option
"""

import os
import sys
import yaml
from pathlib import Path

def test_connection():
    print("=" * 60)
    print("  TEST DE CONNEXION IQ OPTION")
    print("=" * 60)
    print()

    # Load config
    config_path = Path(__file__).parent / 'config' / 'iqoption_config.yaml'

    if not config_path.exists():
        print("[ERREUR] Fichier de configuration non trouve!")
        return False

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    email = config.get('connection', {}).get('email', '')
    password = config.get('connection', {}).get('password', '')
    mode = config.get('connection', {}).get('mode', 'PRACTICE')

    print(f"1. Configuration:")
    print(f"   Email: {email}")
    print(f"   Password: {'*' * len(password)}")
    print(f"   Mode: {mode}")
    print()

    # Check if iqoptionapi is installed
    try:
        from iqoptionapi.stable_api import IQ_Option
        print("2. Module iqoptionapi: Installe")
    except ImportError:
        print("2. Module iqoptionapi: Non installe")
        print("   Installation en cours...")
        os.system(f"{sys.executable} -m pip install iqoptionapi")
        try:
            from iqoptionapi.stable_api import IQ_Option
            print("   Installation reussie!")
        except ImportError:
            print("   [ERREUR] Impossible d'installer iqoptionapi")
            return False

    print()
    print("3. Connexion a IQ Option...")

    try:
        api = IQ_Option(email, password)
        check, reason = api.connect()

        if check:
            print("   [OK] Connexion reussie!")

            # Change to practice mode
            api.change_balance(mode)
            balance = api.get_balance()

            print()
            print(f"4. Compte {mode}:")
            print(f"   Solde: ${balance:.2f}")

            # Get some open assets
            print()
            print("5. Actifs disponibles:")
            try:
                all_assets = api.get_all_open_time()
                count = 0
                for asset_type in ['binary', 'turbo']:
                    if asset_type in all_assets:
                        for asset, data in all_assets[asset_type].items():
                            if data.get('open') and count < 10:
                                print(f"   - {asset} ({asset_type})")
                                count += 1
                if count == 0:
                    print("   (Marches fermes actuellement)")
            except Exception as e:
                print(f"   Erreur: {e}")

            api.disconnect()

            print()
            print("=" * 60)
            print("  CONNEXION IQ OPTION REUSSIE!")
            print("=" * 60)
            print()
            print("Vous pouvez maintenant lancer le bridge:")
            print("  python iqoption_bridge.py")
            print()
            return True

        else:
            print(f"   [ERREUR] Echec connexion: {reason}")
            print()
            print("Causes possibles:")
            print("  - Email ou mot de passe incorrect")
            print("  - Compte non verifie")
            print("  - 2FA active (desactivez-le temporairement)")
            print("  - IP bloquee par IQ Option")
            return False

    except Exception as e:
        print(f"   [ERREUR] {type(e).__name__}: {e}")
        return False


if __name__ == '__main__':
    success = test_connection()
    sys.exit(0 if success else 1)
