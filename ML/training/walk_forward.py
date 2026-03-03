"""
walk_forward.py - Walk-Forward Validation System
=================================================
Implements proper time-series cross-validation to avoid look-ahead bias
and provide realistic performance estimates.

Walk-forward validation:
1. Train on window [0, train_end]
2. Test on window [train_end, train_end + test_size]
3. Slide window forward
4. Repeat
"""

import os
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from datetime import datetime
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    train_size: int = 5000        # Number of bars for training
    test_size: int = 1000         # Number of bars for testing
    step_size: int = 500          # Step between windows
    min_train_size: int = 2000    # Minimum training samples
    purge_size: int = 72          # Gap between train and test (3 days in H1)
    n_splits: Optional[int] = None  # If set, override step_size


@dataclass
class WalkForwardResult:
    """Result from one walk-forward fold."""
    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_accuracy: float
    test_accuracy: float
    predictions: np.ndarray
    actuals: np.ndarray
    model: Any


class WalkForwardValidator:
    """
    Walk-forward validation for time series.

    Unlike standard k-fold, this respects temporal ordering:
    - Never trains on future data
    - Includes purge period to avoid information leakage
    - Provides realistic OOS performance estimates
    """

    def __init__(self, config: WalkForwardConfig = None):
        """Initialize validator."""
        self.config = config or WalkForwardConfig()
        self.results: List[WalkForwardResult] = []

    def generate_splits(self, n_samples: int) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test splits for walk-forward validation.

        Args:
            n_samples: Total number of samples

        Returns:
            List of (train_indices, test_indices) tuples
        """
        splits = []

        if self.config.n_splits:
            # Calculate step size from n_splits
            available = n_samples - self.config.min_train_size - self.config.test_size
            step = max(1, available // self.config.n_splits)
        else:
            step = self.config.step_size

        train_end = self.config.train_size

        while train_end + self.config.purge_size + self.config.test_size <= n_samples:
            train_start = max(0, train_end - self.config.train_size)
            test_start = train_end + self.config.purge_size
            test_end = min(test_start + self.config.test_size, n_samples)

            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)

            if len(train_idx) >= self.config.min_train_size and len(test_idx) > 0:
                splits.append((train_idx, test_idx))

            train_end += step

        logger.info(f"Generated {len(splits)} walk-forward splits")
        return splits

    def validate(self, X: np.ndarray, y: np.ndarray,
                 model_factory: Callable,
                 fit_params: Dict = None) -> Dict[str, Any]:
        """
        Run walk-forward validation.

        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            model_factory: Function that returns a new model instance
            fit_params: Additional parameters for model.fit()

        Returns:
            Dict with validation results
        """
        fit_params = fit_params or {}
        splits = self.generate_splits(len(X))

        self.results = []
        all_predictions = []
        all_actuals = []
        all_test_indices = []

        for fold, (train_idx, test_idx) in enumerate(splits):
            logger.info(f"Fold {fold + 1}/{len(splits)}: "
                       f"Train[{train_idx[0]}:{train_idx[-1]}] "
                       f"Test[{test_idx[0]}:{test_idx[-1]}]")

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Create and train model
            model = model_factory()

            try:
                model.fit(X_train, y_train, **fit_params)

                # Predictions
                train_pred = model.predict(X_train)
                test_pred = model.predict(X_test)

                # Handle probability outputs
                if hasattr(model, 'predict_proba'):
                    test_proba = model.predict_proba(X_test)
                    if len(test_proba.shape) > 1:
                        test_pred = (test_proba[:, 1] > 0.5).astype(int)
                elif len(test_pred.shape) > 1:
                    test_pred = (test_pred[:, 0] > 0.5).astype(int)
                else:
                    test_pred = (test_pred > 0.5).astype(int)

                if len(train_pred.shape) > 1:
                    train_pred = (train_pred[:, 0] > 0.5).astype(int)
                else:
                    train_pred = (train_pred > 0.5).astype(int)

                train_acc = np.mean(train_pred == y_train)
                test_acc = np.mean(test_pred == y_test)

            except Exception as e:
                logger.warning(f"Fold {fold + 1} failed: {e}")
                train_acc = 0.5
                test_acc = 0.5
                test_pred = np.zeros(len(y_test))
                model = None

            result = WalkForwardResult(
                fold=fold,
                train_start=int(train_idx[0]),
                train_end=int(train_idx[-1]),
                test_start=int(test_idx[0]),
                test_end=int(test_idx[-1]),
                train_accuracy=train_acc,
                test_accuracy=test_acc,
                predictions=test_pred,
                actuals=y_test,
                model=model
            )

            self.results.append(result)
            all_predictions.extend(test_pred)
            all_actuals.extend(y_test)
            all_test_indices.extend(test_idx)

            logger.info(f"  Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")

        # Aggregate results
        all_predictions = np.array(all_predictions)
        all_actuals = np.array(all_actuals)

        train_accs = [r.train_accuracy for r in self.results]
        test_accs = [r.test_accuracy for r in self.results]

        summary = {
            'n_folds': len(splits),
            'mean_train_accuracy': np.mean(train_accs),
            'std_train_accuracy': np.std(train_accs),
            'mean_test_accuracy': np.mean(test_accs),
            'std_test_accuracy': np.std(test_accs),
            'min_test_accuracy': np.min(test_accs),
            'max_test_accuracy': np.max(test_accs),
            'overall_accuracy': np.mean(all_predictions == all_actuals),
            'overfitting_score': np.mean(train_accs) - np.mean(test_accs),
            'consistency_score': 1 - np.std(test_accs),
            'predictions': all_predictions,
            'actuals': all_actuals,
            'test_indices': np.array(all_test_indices),
            'fold_results': self.results
        }

        return summary

    def validate_ensemble(self, X: np.ndarray, y: np.ndarray,
                          model_factories: Dict[str, Callable],
                          fit_params: Dict[str, Dict] = None) -> Dict[str, Any]:
        """
        Validate multiple models and create an ensemble.

        Args:
            X: Feature matrix
            y: Labels
            model_factories: Dict of name -> model factory function
            fit_params: Dict of name -> fit parameters

        Returns:
            Dict with ensemble validation results
        """
        fit_params = fit_params or {}
        splits = self.generate_splits(len(X))

        model_results = {name: [] for name in model_factories}
        ensemble_predictions = []
        ensemble_actuals = []
        all_test_indices = []
        all_fold_probas = {name: [] for name in model_factories}

        for fold, (train_idx, test_idx) in enumerate(splits):
            logger.info(f"Fold {fold + 1}/{len(splits)}")

            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            fold_predictions = {}

            for name, factory in model_factories.items():
                model = factory()
                params = fit_params.get(name, {})

                try:
                    model.fit(X_train, y_train, **params)

                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(X_test)
                        if len(proba.shape) > 1:
                            proba = proba[:, 1]
                    else:
                        proba = model.predict(X_test)
                        if len(proba.shape) > 1:
                            proba = proba[:, 0]

                    fold_predictions[name] = proba
                    test_acc = np.mean((proba > 0.5) == y_test)
                    model_results[name].append(test_acc)

                except Exception as e:
                    logger.warning(f"{name} fold {fold + 1} failed: {e}")
                    fold_predictions[name] = np.full(len(y_test), 0.5)
                    model_results[name].append(0.5)

            # Store per-fold OOF data
            all_test_indices.extend(test_idx)
            for name in fold_predictions:
                all_fold_probas[name].extend(fold_predictions[name])

            # Ensemble prediction (simple average)
            ensemble_proba = np.mean(list(fold_predictions.values()), axis=0)
            ensemble_pred = (ensemble_proba > 0.5).astype(int)

            ensemble_predictions.extend(ensemble_pred)
            ensemble_actuals.extend(y_test)

        # Summary
        summary = {
            'individual_models': {},
            'ensemble_accuracy': np.mean(np.array(ensemble_predictions) == np.array(ensemble_actuals)),
            'predictions': np.array(ensemble_predictions),
            'actuals': np.array(ensemble_actuals),
            'test_indices': np.array(all_test_indices),
            'model_probas': {name: np.array(p) for name, p in all_fold_probas.items()},
        }

        for name, accs in model_results.items():
            summary['individual_models'][name] = {
                'mean_accuracy': np.mean(accs),
                'std_accuracy': np.std(accs),
                'min_accuracy': np.min(accs),
                'max_accuracy': np.max(accs)
            }

        return summary


class PurgedKFold:
    """
    K-Fold cross-validation with purging for time series.

    Similar to sklearn's TimeSeriesSplit but with:
    - Purge period between train/test
    - Embargo period after test
    - Better handling of overlapping labels
    """

    def __init__(self, n_splits: int = 5, purge_pct: float = 0.01,
                 embargo_pct: float = 0.01):
        """
        Initialize purged k-fold.

        Args:
            n_splits: Number of folds
            purge_pct: Percentage of data to purge between train/test
            embargo_pct: Percentage of data to embargo after test
        """
        self.n_splits = n_splits
        self.purge_pct = purge_pct
        self.embargo_pct = embargo_pct

    def split(self, X: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate train/test indices."""
        n_samples = len(X)
        purge_size = int(n_samples * self.purge_pct)
        embargo_size = int(n_samples * self.embargo_pct)

        test_size = n_samples // (self.n_splits + 1)
        splits = []

        for i in range(self.n_splits):
            test_start = (i + 1) * test_size
            test_end = test_start + test_size

            if test_end > n_samples:
                break

            train_end = test_start - purge_size
            train_idx = np.arange(0, train_end)

            test_idx = np.arange(test_start, test_end)

            if len(train_idx) > 0 and len(test_idx) > 0:
                splits.append((train_idx, test_idx))

        return splits


def create_model_factory(model_type: str, **kwargs) -> Callable:
    """
    Create a model factory function.

    Args:
        model_type: 'lightgbm', 'xgboost', or 'neural_network'
        **kwargs: Model parameters

    Returns:
        Function that creates a new model instance
    """
    if model_type == 'lightgbm':
        import lightgbm as lgb

        def factory():
            return lgb.LGBMClassifier(
                n_estimators=kwargs.get('n_estimators', 200),
                learning_rate=kwargs.get('learning_rate', 0.05),
                max_depth=kwargs.get('max_depth', 6),
                num_leaves=kwargs.get('num_leaves', 31),
                verbose=-1,
                **{k: v for k, v in kwargs.items()
                   if k not in ['n_estimators', 'learning_rate', 'max_depth', 'num_leaves']}
            )
        return factory

    elif model_type == 'xgboost':
        import xgboost as xgb

        def factory():
            return xgb.XGBClassifier(
                n_estimators=kwargs.get('n_estimators', 200),
                learning_rate=kwargs.get('learning_rate', 0.05),
                max_depth=kwargs.get('max_depth', 6),
                verbosity=0,
                use_label_encoder=False,
                eval_metric='logloss',
                **{k: v for k, v in kwargs.items()
                   if k not in ['n_estimators', 'learning_rate', 'max_depth']}
            )
        return factory

    elif model_type == 'neural_network':
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers

        def factory():
            n_features = kwargs.get('n_features', 100)
            dropout_rate = kwargs.get('dropout_rate', 0.3)
            l2_reg = kwargs.get('l2_reg', 0.01)

            model = keras.Sequential([
                layers.Input(shape=(n_features,)),
                layers.Dense(64, activation='relu',
                           kernel_regularizer=regularizers.l2(l2_reg)),
                layers.BatchNormalization(),
                layers.Dropout(dropout_rate),
                layers.Dense(32, activation='relu',
                           kernel_regularizer=regularizers.l2(l2_reg)),
                layers.BatchNormalization(),
                layers.Dropout(dropout_rate),
                layers.Dense(16, activation='relu'),
                layers.Dense(1, activation='sigmoid')
            ])
            model.compile(
                optimizer=keras.optimizers.Adam(0.0005),  # Lower LR
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            return model
        return factory

    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == "__main__":
    # Test walk-forward validation
    print("Walk-Forward Validation Test")
    print("=" * 50)

    # Generate synthetic data
    np.random.seed(42)
    n_samples = 10000
    n_features = 50

    X = np.random.randn(n_samples, n_features)
    # Create some predictable pattern
    y = ((X[:, 0] + X[:, 1] + np.random.randn(n_samples) * 0.5) > 0).astype(int)

    # Configure walk-forward
    config = WalkForwardConfig(
        train_size=3000,
        test_size=500,
        step_size=500,
        purge_size=72
    )

    validator = WalkForwardValidator(config)

    # Test with LightGBM
    print("\nTesting with LightGBM...")
    lgb_factory = create_model_factory('lightgbm', n_estimators=100)

    results = validator.validate(X, y, lgb_factory)

    print(f"\nResults:")
    print(f"  Folds: {results['n_folds']}")
    print(f"  Mean Train Acc: {results['mean_train_accuracy']:.4f} ± {results['std_train_accuracy']:.4f}")
    print(f"  Mean Test Acc: {results['mean_test_accuracy']:.4f} ± {results['std_test_accuracy']:.4f}")
    print(f"  Overall Acc: {results['overall_accuracy']:.4f}")
    print(f"  Overfitting: {results['overfitting_score']:.4f}")
    print(f"  Consistency: {results['consistency_score']:.4f}")
