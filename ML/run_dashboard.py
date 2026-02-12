"""
ProTrendEA - Lanceur du Dashboard
Demarre l'interface de controle web
"""

import os
import sys
import subprocess

def main():
    print("""
    ================================================================
    |          ProTrendEA - Dashboard de Controle                  |
    |                                                              |
    |  Interface web pour surveiller et commander le robot         |
    |                                                              |
    |  Fonctionnalites:                                            |
    |  - Suivi en temps reel des trades et profits                 |
    |  - Definir des objectifs (ex: "Je veux 100$ aujourd'hui")    |
    |  - Controler le robot (pause, stop, reprendre)               |
    |  - Voir les predictions de l'IA                              |
    |  - Fermer des positions manuellement                         |
    ================================================================
    """)

    # Verifie les dependances
    try:
        import flask
        import flask_socketio
    except ImportError:
        print("Installation des dependances...")
        subprocess.run([sys.executable, "-m", "pip", "install", "flask", "flask-socketio"])

    # Change vers le dossier dashboard
    dashboard_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard')
    os.chdir(dashboard_dir)

    # Lance le dashboard
    print("\n  Demarrage du dashboard...")
    print("  -> Ouvrez http://localhost:5000 dans votre navigateur\n")

    from dashboard.dashboard_server import main as run_dashboard
    run_dashboard()

if __name__ == '__main__':
    main()
