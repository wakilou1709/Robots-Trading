"""
ProTrendEA ML - Server Runner
Easy script to start the ML prediction server
"""

import os
import sys

# Add ML directory to path
ml_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ml_dir)

from ml_server import MLPredictionServer


def main():
    """Start the ML server"""
    print("""
    ============================================================
    |         ProTrendEA - ML Prediction Server                |
    |                                                          |
    |  Ce serveur permet au robot MT5 d'utiliser l'IA          |
    |  pour ameliorer ses predictions de trading.              |
    ============================================================
    """)

    # Configuration
    host = '127.0.0.1'
    port = 5555
    config_path = os.path.join(ml_dir, 'config', 'model_config.yaml')

    # Check if models are trained
    models_path = os.path.join(ml_dir, 'saved_models')
    if not os.path.exists(models_path) or not os.listdir(models_path):
        print("\n[!] ATTENTION: Les modeles ML ne sont pas encore entraines!")
        print("    Le serveur fonctionnera mais donnera des predictions neutres.")
        print("    Executez 'python train_models.py' pour entrainer les modeles.\n")

    # Start server
    server = MLPredictionServer(
        host=host,
        port=port,
        config_path=config_path if os.path.exists(config_path) else None
    )

    print(f"Demarrage du serveur sur {host}:{port}...")
    print("Appuyez sur Ctrl+C pour arreter.\n")

    try:
        server.start()
    except KeyboardInterrupt:
        print("\n\nArret du serveur...")
        server.stop()
        print("Serveur arrete.")


if __name__ == '__main__':
    main()
