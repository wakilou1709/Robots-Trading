"""
ProTrendEA - Unified Server Launcher
Starts all trading system servers for multi-market trading

Servers:
- Forex Smart ML Server (Port 5556) - MT5
- Gold ML Server (Port 5557) - MT5
- Binary/IQ Option Bridge (Port 5558) - IQ Option
- Indices ML Server (Port 5559) - MT5
- Crypto Bridge - Binance
- Dashboard Server (Port 5000) - Web UI
"""

import os
import sys
import time
import signal
import logging
import argparse
import threading
import subprocess
from pathlib import Path
from datetime import datetime

# Add project paths
PROJECT_ROOT = Path(__file__).parent.parent
ML_DIR = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ML_DIR))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('UnifiedLauncher')

# Load environment variables
try:
    from dotenv import load_dotenv
    env_path = ML_DIR / '.env'
    if env_path.exists():
        load_dotenv(env_path)
        logger.info(f"Loaded environment from {env_path}")
except ImportError:
    logger.warning("python-dotenv not installed, using system environment")


class ServerManager:
    """Manages multiple trading server processes"""

    def __init__(self):
        self.processes = {}
        self.threads = {}
        self.running = False
        self.servers_config = {
            'forex': {
                'name': 'Forex Smart ML Server',
                'port': 5556,
                'module': 'smart_ai.smart_ml_server',
                'platform': 'MT5',
                'enabled': True
            },
            'gold': {
                'name': 'Gold ML Server',
                'port': 5557,
                'module': 'smart_ai.markets.gold.gold_ml_server',
                'platform': 'MT5',
                'enabled': True
            },
            'indices': {
                'name': 'Indices ML Server',
                'port': 5559,
                'module': 'smart_ai.markets.indices.indices_ml_server',
                'platform': 'MT5',
                'enabled': True
            },
            'crypto': {
                'name': 'Crypto Binance Bridge',
                'port': None,  # Uses REST API
                'module': 'binance_bridge',
                'platform': 'Binance',
                'enabled': True,
                'requires_api_key': True,
                'env_vars': ['BINANCE_API_KEY', 'BINANCE_API_SECRET']
            },
            'binary': {
                'name': 'Binary IQ Option Bridge',
                'port': 5558,
                'module': 'iqoption_bridge',
                'platform': 'IQ Option',
                'enabled': True,
                'requires_credentials': True
            },
            'dashboard': {
                'name': 'Dashboard Server',
                'port': 5000,
                'module': 'dashboard.dashboard_server',
                'platform': 'Web',
                'enabled': True
            }
        }

    def check_dependencies(self, server_key: str) -> tuple:
        """Check if server dependencies are met"""
        config = self.servers_config[server_key]
        issues = []
        warnings = []

        # Check for required environment variables
        if config.get('requires_api_key'):
            env_vars = config.get('env_vars', [])
            for var in env_vars:
                if not os.getenv(var):
                    issues.append(f"Missing environment variable: {var}")

        # Check for required credentials (from config files)
        if config.get('requires_credentials'):
            if server_key == 'binary':
                config_path = ML_DIR / 'config' / 'iqoption_config.yaml'
                if config_path.exists():
                    try:
                        import yaml
                        with open(config_path) as f:
                            iq_config = yaml.safe_load(f)
                        email = iq_config.get('connection', {}).get('email', '')
                        if email == 'votre_email@example.com' or not email:
                            warnings.append("IQ Option credentials not configured in config/iqoption_config.yaml")
                    except Exception as e:
                        warnings.append(f"Could not read IQ Option config: {e}")

        # Check if models exist for ML servers
        if server_key in ['forex', 'gold', 'indices']:
            models_dir = ML_DIR / 'saved_models'
            if server_key == 'forex':
                models_path = models_dir / 'smart_ensemble'
            elif server_key == 'gold':
                models_path = models_dir / 'gold_optimized'
            elif server_key == 'indices':
                models_path = models_dir / 'indices_optimized'

            if not models_path.exists() or not any(models_path.iterdir()):
                warnings.append(f"No trained models found in {models_path}")

        return issues, warnings

    def start_server(self, server_key: str) -> bool:
        """Start a specific server"""
        if server_key not in self.servers_config:
            logger.error(f"Unknown server: {server_key}")
            return False

        config = self.servers_config[server_key]

        if not config.get('enabled', True):
            logger.info(f"Server {config['name']} is disabled, skipping")
            return True

        # Check dependencies
        issues, warnings = self.check_dependencies(server_key)

        for warning in warnings:
            logger.warning(f"[{server_key}] {warning}")

        if issues:
            for issue in issues:
                logger.error(f"[{server_key}] {issue}")
            logger.error(f"Cannot start {config['name']} due to missing dependencies")
            return False

        try:
            # Build command
            python_exec = sys.executable
            module = config['module']

            cmd = [python_exec, '-m', module]

            logger.info(f"Starting {config['name']}...")
            logger.info(f"  Platform: {config['platform']}")
            if config.get('port'):
                logger.info(f"  Port: {config['port']}")

            # Start process
            process = subprocess.Popen(
                cmd,
                cwd=str(ML_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            self.processes[server_key] = process

            # Start output reader thread
            thread = threading.Thread(
                target=self._read_output,
                args=(server_key, process),
                daemon=True
            )
            thread.start()
            self.threads[server_key] = thread

            # Wait a moment to check if it started successfully
            time.sleep(1)
            if process.poll() is not None:
                logger.error(f"Server {config['name']} failed to start (exit code: {process.returncode})")
                return False

            logger.info(f"Started {config['name']} successfully (PID: {process.pid})")
            return True

        except Exception as e:
            logger.error(f"Error starting {config['name']}: {e}")
            return False

    def _read_output(self, server_key: str, process: subprocess.Popen):
        """Read and log server output"""
        config = self.servers_config[server_key]
        prefix = f"[{server_key.upper()}]"

        try:
            for line in process.stdout:
                line = line.strip()
                if line:
                    # Filter out verbose logs
                    if 'DEBUG' not in line:
                        logger.info(f"{prefix} {line}")
        except Exception as e:
            if self.running:
                logger.error(f"{prefix} Output reader error: {e}")

    def stop_server(self, server_key: str):
        """Stop a specific server"""
        if server_key in self.processes:
            process = self.processes[server_key]
            config = self.servers_config[server_key]

            logger.info(f"Stopping {config['name']}...")

            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning(f"Force killing {config['name']}")
                process.kill()

            del self.processes[server_key]
            logger.info(f"Stopped {config['name']}")

    def start_all(self, servers: list = None):
        """Start all or specified servers"""
        self.running = True

        # Default order: dashboard first, then ML servers, then bridges
        start_order = ['dashboard', 'forex', 'gold', 'indices', 'crypto', 'binary']

        if servers:
            start_order = [s for s in start_order if s in servers]

        logger.info("=" * 60)
        logger.info("PROTREND EA - UNIFIED SERVER LAUNCHER")
        logger.info("=" * 60)
        logger.info(f"Starting {len(start_order)} servers...")
        logger.info("")

        started = []
        failed = []

        for server_key in start_order:
            if self.start_server(server_key):
                started.append(server_key)
            else:
                failed.append(server_key)
            time.sleep(0.5)  # Brief pause between starts

        logger.info("")
        logger.info("=" * 60)
        logger.info("SERVER STATUS SUMMARY")
        logger.info("=" * 60)

        for server_key in start_order:
            config = self.servers_config[server_key]
            status = "RUNNING" if server_key in started else "FAILED"
            port_info = f":{config['port']}" if config.get('port') else ""
            logger.info(f"  {config['name']:<25} [{status}] {config['platform']}{port_info}")

        logger.info("")
        logger.info("Dashboard URLs:")
        logger.info("  - Command Center: http://localhost:5000/unified")
        logger.info("  - MT5 Forex:      http://localhost:5000")
        logger.info("  - Gold:           http://localhost:5000/gold")
        logger.info("  - Crypto:         http://localhost:5000/crypto")
        logger.info("  - Binary:         http://localhost:5000/binary")
        logger.info("  - Indices:        http://localhost:5000/indices")
        logger.info("")
        logger.info("Press Ctrl+C to stop all servers")
        logger.info("=" * 60)

        return started, failed

    def stop_all(self):
        """Stop all running servers"""
        self.running = False
        logger.info("Stopping all servers...")

        for server_key in list(self.processes.keys()):
            self.stop_server(server_key)

        logger.info("All servers stopped")

    def status(self):
        """Print status of all servers"""
        print("\nServer Status:")
        print("-" * 50)

        for server_key, config in self.servers_config.items():
            if server_key in self.processes:
                process = self.processes[server_key]
                if process.poll() is None:
                    status = f"RUNNING (PID: {process.pid})"
                else:
                    status = f"STOPPED (exit: {process.returncode})"
            else:
                status = "NOT STARTED"

            print(f"  {config['name']:<25} {status}")

        print("-" * 50)


def main():
    parser = argparse.ArgumentParser(
        description='ProTrendEA Unified Server Launcher',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all_servers.py              # Start all servers
  python run_all_servers.py --mt5        # Start only MT5 servers (forex, gold, indices)
  python run_all_servers.py --crypto     # Start only crypto/Binance
  python run_all_servers.py --binary     # Start only binary/IQ Option
  python run_all_servers.py --no-dashboard  # Start without dashboard
        """
    )

    parser.add_argument('--mt5', action='store_true',
                       help='Start only MT5 servers (forex, gold, indices)')
    parser.add_argument('--forex', action='store_true',
                       help='Start Forex server only')
    parser.add_argument('--gold', action='store_true',
                       help='Start Gold server only')
    parser.add_argument('--indices', action='store_true',
                       help='Start Indices server only')
    parser.add_argument('--crypto', action='store_true',
                       help='Start Crypto/Binance bridge only')
    parser.add_argument('--binary', action='store_true',
                       help='Start Binary/IQ Option bridge only')
    parser.add_argument('--no-dashboard', action='store_true',
                       help='Do not start the dashboard')

    args = parser.parse_args()

    # Determine which servers to start
    servers = None

    if args.mt5:
        servers = ['dashboard', 'forex', 'gold', 'indices']
    elif args.forex:
        servers = ['dashboard', 'forex']
    elif args.gold:
        servers = ['dashboard', 'gold']
    elif args.indices:
        servers = ['dashboard', 'indices']
    elif args.crypto:
        servers = ['dashboard', 'crypto']
    elif args.binary:
        servers = ['dashboard', 'binary']

    if args.no_dashboard and servers:
        servers = [s for s in servers if s != 'dashboard']
    elif args.no_dashboard:
        servers = ['forex', 'gold', 'indices', 'crypto', 'binary']

    # Create manager and start
    manager = ServerManager()

    # Handle Ctrl+C gracefully
    def signal_handler(signum, frame):
        print("\n")
        manager.stop_all()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start servers
    started, failed = manager.start_all(servers)

    if not started:
        logger.error("No servers were started successfully!")
        sys.exit(1)

    # Keep running until interrupted
    try:
        while manager.running:
            time.sleep(1)

            # Check for crashed servers and log
            for server_key in list(manager.processes.keys()):
                process = manager.processes[server_key]
                if process.poll() is not None:
                    config = manager.servers_config[server_key]
                    logger.warning(f"{config['name']} has stopped (exit code: {process.returncode})")
                    del manager.processes[server_key]

    except KeyboardInterrupt:
        pass
    finally:
        manager.stop_all()


if __name__ == '__main__':
    main()
