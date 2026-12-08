"""
ProTrendEA - Lanceur du systeme de trading binaire IQ Option
"""

import os
import sys
import time
import subprocess
import threading

# Ajouter le chemin parent
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_iqoption_bridge():
    """Lance le bridge IQ Option"""
    print("[BINARY] Demarrage du bridge IQ Option...")
    subprocess.run([sys.executable, "iqoption_bridge.py"])


def main():
    print("="*60)
    print("  ProTrendEA - Systeme de Trading Binaire")
    print("="*60)
    print()
    print("Ce script lance le bridge IQ Option pour le trading binaire.")
    print()
    print("Prerequis:")
    print("  1. Installez iqoptionapi: pip install iqoptionapi")
    print("  2. Configurez vos identifiants dans config/iqoption_config.yaml")
    print("  3. Lancez le dashboard server: python dashboard/dashboard_server.py")
    print()
    print("Dashboard binaire: http://localhost:5000/binary")
    print()
    print("="*60)
    print()

    # Verifie si iqoptionapi est installe
    try:
        import iqoptionapi
        print("[OK] iqoptionapi est installe")
    except ImportError:
        print("[ERREUR] iqoptionapi n'est pas installe!")
        print("         Executez: pip install iqoptionapi")
        return

    # Verifie le fichier de config
    config_path = "config/iqoption_config.yaml"
    if os.path.exists(config_path):
        print(f"[OK] Configuration trouvee: {config_path}")
    else:
        print(f"[ERREUR] Configuration manquante: {config_path}")
        return

    # Verifie si le dashboard server est lance
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    result = sock.connect_ex(('localhost', 5000))
    sock.close()

    if result == 0:
        print("[OK] Dashboard server en cours d'execution (port 5000)")
    else:
        print("[ATTENTION] Dashboard server non detecte sur port 5000")
        print("            Lancez-le avec: python dashboard/dashboard_server.py")

    print()
    print("Demarrage du bridge IQ Option...")
    print()

    # Lance le bridge
    try:
        from iqoption_bridge import IQOptionBridge
        import yaml

        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        bridge = IQOptionBridge(config)

        # Connexion
        from iqoption_bridge import _secret
        email = _secret('DARWIN_IQOPTION_EMAIL')
        password = _secret('DARWIN_IQOPTION_PASSWORD')

        if not email or not password:
            print("[ERREUR] Identifiants IQ Option absents. Dans PowerShell :")
            print('  setx DARWIN_IQOPTION_EMAIL "ton_email"')
            print('  setx DARWIN_IQOPTION_PASSWORD "ton_mot_de_passe"')
            print("Jamais dans config/iqoption_config.yaml : ce fichier est dans git.")
            return

        if bridge.connect(email, password):
            print()
            print("="*60)
            print("  CONNECTE A IQ OPTION")
            print("="*60)
            print()
            bridge.run()
        else:
            print("[ERREUR] Impossible de se connecter a IQ Option")
            print("         Verifiez vos identifiants")

    except KeyboardInterrupt:
        print("\nArret demande...")
    except Exception as e:
        print(f"\n[ERREUR] {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
