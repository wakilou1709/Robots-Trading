"""
Run Smart AI Trading Server
Start this server for enhanced predictions with regime, quality, and no-trade detection
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from smart_ai.smart_ml_server import SmartMLServer, main

if __name__ == '__main__':
    main()
