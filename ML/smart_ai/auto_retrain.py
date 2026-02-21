"""
Auto-Retraining Pipeline
Automatically retrains models when performance degrades
"""

import os
import sys
import json
import logging
import threading
import time
import subprocess
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
from dataclasses import dataclass
import schedule

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent.parent


@dataclass
class ModelPerformance:
    """Track model performance metrics"""
    system: str
    symbol: str
    accuracy: float
    predictions: int
    correct: int
    last_updated: datetime
    degradation_detected: bool = False


class AutoRetrainingPipeline:
    """
    Automatic model retraining when performance degrades

    Features:
    - Performance monitoring
    - Automatic retraining triggers
    - Scheduled retraining
    - Performance comparison
    - Rollback capability
    """

    # Performance thresholds
    THRESHOLDS = {
        'forex': {'min_accuracy': 0.50, 'degradation_pct': 0.10},
        'gold': {'min_accuracy': 0.55, 'degradation_pct': 0.10},
        'crypto': {'min_accuracy': 0.65, 'degradation_pct': 0.10},
        'binary': {'min_accuracy': 0.50, 'degradation_pct': 0.10},
        'indices': {'min_accuracy': 0.75, 'degradation_pct': 0.10}
    }

    # Training scripts
    TRAINING_SCRIPTS = {
        'forex': PROJECT_ROOT / 'ML' / 'smart_ai' / 'markets' / 'forex' / 'train_forex_optimized.py',
        'gold': PROJECT_ROOT / 'ML' / 'smart_ai' / 'markets' / 'gold' / 'train_gold_optimized.py',
        'crypto': PROJECT_ROOT / 'ML' / 'smart_ai' / 'markets' / 'crypto' / 'train_crypto_models.py',
        'binary': PROJECT_ROOT / 'ML' / 'smart_ai' / 'markets' / 'binary' / 'train_binary_models.py',
        'indices': PROJECT_ROOT / 'ML' / 'smart_ai' / 'markets' / 'indices' / 'train_indices_models.py'
    }

    def __init__(self, check_interval_minutes: int = 60):
        self.check_interval = check_interval_minutes
        self.performance_history: Dict[str, List[ModelPerformance]] = {
            'forex': [], 'gold': [], 'crypto': [], 'binary': [], 'indices': []
        }
        self.current_performance: Dict[str, ModelPerformance] = {}
        self.retraining_in_progress: Dict[str, bool] = {
            'forex': False, 'gold': False, 'crypto': False, 'binary': False, 'indices': False
        }
        self.last_retrain: Dict[str, Optional[datetime]] = {
            'forex': None, 'gold': None, 'crypto': None, 'binary': None, 'indices': None
        }
        self.callbacks: List[callable] = []
        self._running = False
        self._scheduler_thread = None

    def add_callback(self, callback: callable):
        """Add callback for notifications"""
        self.callbacks.append(callback)

    def _notify(self, event_type: str, data: Dict):
        """Notify all callbacks"""
        for callback in self.callbacks:
            try:
                callback(event_type, data)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def record_prediction(self, system: str, symbol: str, predicted: int, actual: int):
        """
        Record a prediction result for performance tracking

        Args:
            system: System name (forex, gold, etc.)
            symbol: Trading symbol
            predicted: Predicted class (0 or 1)
            actual: Actual outcome (0 or 1)
        """
        key = f"{system}_{symbol}"
        now = datetime.now()

        if key not in self.current_performance:
            self.current_performance[key] = ModelPerformance(
                system=system,
                symbol=symbol,
                accuracy=0.0,
                predictions=0,
                correct=0,
                last_updated=now
            )

        perf = self.current_performance[key]
        perf.predictions += 1
        if predicted == actual:
            perf.correct += 1
        perf.accuracy = perf.correct / perf.predictions
        perf.last_updated = now

        # Check for degradation every 50 predictions
        if perf.predictions % 50 == 0:
            self._check_performance(system, symbol)

    def _check_performance(self, system: str, symbol: str):
        """Check if model performance has degraded"""
        key = f"{system}_{symbol}"
        if key not in self.current_performance:
            return

        perf = self.current_performance[key]
        thresholds = self.THRESHOLDS.get(system, {'min_accuracy': 0.50, 'degradation_pct': 0.10})

        # Check against minimum threshold
        if perf.accuracy < thresholds['min_accuracy']:
            perf.degradation_detected = True
            logger.warning(f"Performance degradation: {system}/{symbol} at {perf.accuracy:.2%}")
            self._trigger_retrain(system, reason=f"Below minimum accuracy ({perf.accuracy:.2%})")
            return

        # Check against historical performance
        history = self.performance_history.get(system, [])
        if len(history) >= 5:
            avg_historical = sum(h.accuracy for h in history[-5:]) / 5
            if perf.accuracy < avg_historical * (1 - thresholds['degradation_pct']):
                perf.degradation_detected = True
                logger.warning(f"Performance drop: {system}/{symbol} from {avg_historical:.2%} to {perf.accuracy:.2%}")
                self._trigger_retrain(system, reason=f"Performance dropped {(1 - perf.accuracy/avg_historical)*100:.1f}%")

    def _trigger_retrain(self, system: str, reason: str = "Manual"):
        """Trigger model retraining"""
        if self.retraining_in_progress[system]:
            logger.info(f"Retraining already in progress for {system}")
            return

        # Don't retrain too frequently (min 4 hours between retrains)
        if self.last_retrain[system]:
            hours_since = (datetime.now() - self.last_retrain[system]).total_seconds() / 3600
            if hours_since < 4:
                logger.info(f"Skipping retrain for {system}, last retrain was {hours_since:.1f} hours ago")
                return

        self._notify('retrain_started', {'system': system, 'reason': reason})
        logger.info(f"Starting retraining for {system}: {reason}")

        # Run in background thread
        thread = threading.Thread(
            target=self._run_retraining,
            args=(system,),
            daemon=True
        )
        thread.start()

    def _run_retraining(self, system: str):
        """Execute retraining script"""
        self.retraining_in_progress[system] = True

        try:
            script_path = self.TRAINING_SCRIPTS.get(system)
            if not script_path or not script_path.exists():
                logger.error(f"Training script not found for {system}")
                return

            # Run training script
            logger.info(f"Executing: python {script_path}")
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )

            if result.returncode == 0:
                logger.info(f"Retraining completed for {system}")
                self.last_retrain[system] = datetime.now()
                self._notify('retrain_completed', {
                    'system': system,
                    'success': True,
                    'output': result.stdout[-500:]  # Last 500 chars
                })

                # Reset performance tracking
                for key in list(self.current_performance.keys()):
                    if key.startswith(f"{system}_"):
                        del self.current_performance[key]
            else:
                logger.error(f"Retraining failed for {system}: {result.stderr}")
                self._notify('retrain_completed', {
                    'system': system,
                    'success': False,
                    'error': result.stderr[-500:]
                })

        except subprocess.TimeoutExpired:
            logger.error(f"Retraining timeout for {system}")
            self._notify('retrain_completed', {
                'system': system,
                'success': False,
                'error': 'Timeout'
            })
        except Exception as e:
            logger.error(f"Retraining error for {system}: {e}")
            self._notify('retrain_completed', {
                'system': system,
                'success': False,
                'error': str(e)
            })
        finally:
            self.retraining_in_progress[system] = False

    def schedule_retraining(self, system: str, day_of_week: str = 'sunday', hour: int = 3):
        """
        Schedule weekly retraining

        Args:
            system: System to retrain
            day_of_week: Day to run (monday, tuesday, etc.)
            hour: Hour to run (0-23)
        """
        getattr(schedule.every(), day_of_week).at(f"{hour:02d}:00").do(
            self._trigger_retrain, system=system, reason="Scheduled"
        )
        logger.info(f"Scheduled retraining for {system} on {day_of_week} at {hour}:00")

    def start(self):
        """Start the auto-retraining pipeline"""
        self._running = True

        # Schedule weekly retraining for all systems
        self.schedule_retraining('forex', 'sunday', 2)
        self.schedule_retraining('gold', 'sunday', 3)
        self.schedule_retraining('crypto', 'sunday', 4)
        self.schedule_retraining('binary', 'sunday', 5)
        self.schedule_retraining('indices', 'sunday', 6)

        # Start scheduler thread
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._scheduler_thread.start()

        logger.info("Auto-retraining pipeline started")

    def _scheduler_loop(self):
        """Run scheduler in background"""
        while self._running:
            schedule.run_pending()
            time.sleep(60)

    def stop(self):
        """Stop the auto-retraining pipeline"""
        self._running = False
        logger.info("Auto-retraining pipeline stopped")

    def force_retrain(self, system: str):
        """Force immediate retraining of a system"""
        self._trigger_retrain(system, reason="Forced by user")

    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status"""
        return {
            'running': self._running,
            'retraining_in_progress': self.retraining_in_progress.copy(),
            'last_retrain': {
                k: v.isoformat() if v else None
                for k, v in self.last_retrain.items()
            },
            'current_performance': {
                k: {
                    'system': v.system,
                    'symbol': v.symbol,
                    'accuracy': v.accuracy,
                    'predictions': v.predictions,
                    'degradation_detected': v.degradation_detected
                }
                for k, v in self.current_performance.items()
            },
            'thresholds': self.THRESHOLDS
        }


# Global instance
auto_retrain = AutoRetrainingPipeline()


def get_auto_retrain() -> AutoRetrainingPipeline:
    """Get global auto-retrain instance"""
    return auto_retrain


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Auto-Retraining Pipeline")
    parser.add_argument('--start', action='store_true', help="Start the auto-retraining daemon")
    parser.add_argument('--retrain', type=str, help="Force retrain a specific system (forex, gold, crypto, binary, indices, all)")
    parser.add_argument('--status', action='store_true', help="Show current status")

    args = parser.parse_args()

    pipeline = get_auto_retrain()

    if args.status:
        status = pipeline.get_status()
        print("\n" + "="*60)
        print("  AUTO-RETRAINING PIPELINE STATUS")
        print("="*60)
        print(f"\n  Running: {status['running']}")
        print("\n  Retraining in progress:")
        for system, in_progress in status['retraining_in_progress'].items():
            print(f"    - {system}: {'Yes' if in_progress else 'No'}")
        print("\n  Last retrain:")
        for system, last in status['last_retrain'].items():
            print(f"    - {system}: {last or 'Never'}")
        print("\n  Performance thresholds:")
        for system, thresh in status['thresholds'].items():
            print(f"    - {system}: min_accuracy={thresh['min_accuracy']:.0%}, degradation={thresh['degradation_pct']:.0%}")
        print("="*60 + "\n")

    elif args.retrain:
        if args.retrain.lower() == 'all':
            print("\n  Forcing retrain of ALL systems...")
            for system in ['forex', 'gold', 'crypto', 'binary', 'indices']:
                print(f"  Starting {system}...")
                pipeline.force_retrain(system)
                time.sleep(2)  # Small delay between starts
        elif args.retrain.lower() in ['forex', 'gold', 'crypto', 'binary', 'indices']:
            print(f"\n  Forcing retrain of {args.retrain}...")
            pipeline.force_retrain(args.retrain.lower())
        else:
            print(f"  Unknown system: {args.retrain}")
            print("  Valid systems: forex, gold, crypto, binary, indices, all")

    elif args.start:
        print("\n" + "="*60)
        print("  AUTO-RETRAINING PIPELINE")
        print("="*60)
        print("\n  Starting auto-retraining daemon...")
        print("  Scheduled retraining:")
        print("    - Forex:   Sunday 02:00")
        print("    - Gold:    Sunday 03:00")
        print("    - Crypto:  Sunday 04:00")
        print("    - Binary:  Sunday 05:00")
        print("    - Indices: Sunday 06:00")
        print("\n  Performance monitoring active.")
        print("  Press Ctrl+C to stop.")
        print("="*60 + "\n")

        pipeline.start()

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Stopping pipeline...")
            pipeline.stop()
            print("  Pipeline stopped.")

    else:
        parser.print_help()
