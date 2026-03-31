"""
Walk-Forward Binary Options Predictor
========================================
Loads artifacts from saved_models/binary_walkforward/{symbol}/:
- 4 base models (.joblib): binary_xgboost, binary_lightgbm, binary_random_forest, binary_gradient_boosting
- binary_scaler.joblib
- binary_stacking_meta.joblib
- binary_meta_model.joblib (optional)
- binary_metadata.json (selected_features, confidence_threshold, expiry_bars, payout_rate)

Prediction flow:
1. Generate ~142 features from OHLCV using ForexFeatureEngine
2. Select stable features (from metadata)
3. Scale with RobustScaler
4. 4 base models → stacking → direction + confidence
5. Meta-model quality filter (optional)
6. Return: direction (CALL/PUT/SKIP), confidence, quality_score

Pattern: forex_predictor_wf.py
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_NAMES = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']

PAYOUT_RATE = 0.80
BREAKEVEN_WR = 1.0 / (1.0 + PAYOUT_RATE)


class BinaryWalkForwardPredictor:
    """
    Production predictor for binary options using walk-forward trained models.
    """

    def __init__(self, symbol: str = 'EURUSD',
                 model_dir: Optional[Path] = None,
                 fred_api_key: Optional[str] = None):
        self.symbol = symbol

        if model_dir is None:
            model_dir = (Path(__file__).parent.parent.parent.parent /
                         "saved_models" / "binary_walkforward" / symbol)
        self.model_dir = Path(model_dir)

        from smart_ai.markets.forex.forex_feature_engine import ForexFeatureEngine
        self.feature_engine = ForexFeatureEngine(fred_api_key=fred_api_key)

        self.models = {}
        self.scaler = None
        self.stacking_meta = None
        self.meta_model = None
        self.metadata = {}
        self.selected_features = []
        self.ensemble_weights = None
        self.confidence_threshold = 0.58
        self.meta_threshold = 0.60
        self.expiry_bars = 4
        self.payout_rate = 0.80

        self._load()

    def _load(self):
        """Load all model artifacts from disk."""
        if not self.model_dir.exists():
            raise RuntimeError(
                f"Binary walk-forward model directory does not exist: {self.model_dir}\n"
                f"Run the walk-forward backtest first:\n"
                f"  cd ML && python -m backtesting.run_binary_walkforward_backtest --symbol {self.symbol}"
            )

        # Metadata
        meta_path = self.model_dir / "binary_metadata.json"
        if not meta_path.exists():
            raise RuntimeError(f"Metadata not found: {meta_path}")
        with open(meta_path, 'r') as f:
            self.metadata = json.load(f)

        self.selected_features = self.metadata['selected_features']
        self.ensemble_weights = np.array(self.metadata['ensemble_weights'])
        self.confidence_threshold = self.metadata.get('confidence_threshold', 0.58)
        self.meta_threshold = 0.50  # Lowered from 0.60 — was blocking too many signals
        self.expiry_bars = self.metadata.get('expiry_bars', 4)
        self.payout_rate = self.metadata.get('payout_rate', 0.80)

        # Base models
        for name in MODEL_NAMES:
            path = self.model_dir / f"binary_{name}.joblib"
            if not path.exists():
                raise RuntimeError(f"Missing model: {path}")
            self.models[name] = joblib.load(path)

        # Scaler
        self.scaler = joblib.load(self.model_dir / "binary_scaler.joblib")

        # Stacking meta-learner (optional but expected)
        stacking_path = self.model_dir / "binary_stacking_meta.joblib"
        if stacking_path.exists():
            self.stacking_meta = joblib.load(stacking_path)

        # Meta-model quality filter (optional)
        meta_model_path = self.model_dir / "binary_meta_model.joblib"
        if meta_model_path.exists():
            self.meta_model = joblib.load(meta_model_path)

        logger.info(
            f"BinaryWalkForwardPredictor loaded for {self.symbol} from {self.model_dir} "
            f"({len(self.selected_features)} features, expiry={self.expiry_bars}bars, "
            f"payout={self.payout_rate*100:.0f}%, "
            f"stacking={'yes' if self.stacking_meta else 'no'}, "
            f"meta={'yes' if self.meta_model else 'no'})"
        )

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make a prediction for the most recent bar.

        Args:
            df: OHLCV DataFrame with at least ~300 bars.

        Returns:
            dict with: direction (CALL/PUT/SKIP), confidence, call_probability,
                       put_probability, quality_score, model_predictions,
                       edge_over_breakeven, expected_return
        """
        # Generate features
        features, _ = self.feature_engine.generate_all_features(
            df, symbol=self.symbol, mode='live'
        )

        if features.empty:
            return self._skip_response("No features generated")

        # Fill missing selected features with 0
        missing = [f for f in self.selected_features if f not in features.columns]
        for f in missing:
            features[f] = 0.0

        X = features[self.selected_features].copy()
        X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        X_last = X.iloc[[-1]]
        X_scaled = self.scaler.transform(X_last.values)

        # Base model predictions
        probas = {}
        for name in MODEL_NAMES:
            probas[name] = self.models[name].predict_proba(X_scaled)

        # Stacking ensemble
        if self.stacking_meta is not None:
            stack_X = np.column_stack([probas[n][:, 1] for n in MODEL_NAMES])
            ensemble_p1 = self.stacking_meta.predict_proba(stack_X)[:, 1]
            ensemble_proba = np.column_stack([1 - ensemble_p1, ensemble_p1])
        else:
            # Weighted average fallback
            ensemble_proba = np.zeros((1, 2))
            for i, name in enumerate(MODEL_NAMES):
                ensemble_proba += self.ensemble_weights[i] * probas[name]

        call_prob = float(ensemble_proba[0, 1])
        put_prob = float(ensemble_proba[0, 0])
        confidence = float(max(call_prob, put_prob))

        # Direction
        if confidence < self.confidence_threshold:
            direction = "SKIP"
        elif call_prob > 0.5:
            direction = "CALL"
        else:
            direction = "PUT"

        # Meta-model filter
        meta_reject = False
        if self.meta_model is not None and direction != "SKIP":
            model_proba_cols = np.array([[probas[n][0, 1] for n in MODEL_NAMES]])
            model_dirs = (model_proba_cols > 0.5).astype(int)
            agreement = np.array([max(model_dirs.sum(), (1 - model_dirs).sum())])
            meta_X = np.column_stack([
                X_scaled, [[confidence]], model_proba_cols, agreement.reshape(1, -1)
            ])
            meta_proba = self.meta_model.predict_proba(meta_X)[0, 1]
            high_conf = confidence >= 0.58  # Lowered from 0.62 — allow more signals
            if meta_proba < self.meta_threshold and not high_conf:
                meta_reject = True
                direction = "SKIP"

        # Quality score (0-100)
        if confidence >= self.confidence_threshold:
            quality_score = int(50 + 50 * (confidence - self.confidence_threshold) /
                                (1.0 - self.confidence_threshold))
        else:
            quality_score = 0

        # Edge calculation
        edge = confidence - BREAKEVEN_WR
        expected_return = confidence * self.payout_rate - (1 - confidence)

        model_predictions = {name: float(probas[name][0, 1]) for name in MODEL_NAMES}

        return {
            'direction': direction,
            'confidence': confidence,
            'call_probability': call_prob,
            'put_probability': put_prob,
            'quality_score': quality_score,
            'meta_reject': meta_reject,
            'model_predictions': model_predictions,
            'edge_over_breakeven': edge,
            'expected_return': expected_return,
            'expiry_bars': self.expiry_bars,
            'payout_rate': self.payout_rate,
            'timestamp': datetime.now().isoformat(),
            'symbol': self.symbol,
        }

    @staticmethod
    def _skip_response(reason: str = "") -> Dict[str, Any]:
        """Return a neutral SKIP response."""
        return {
            'direction': "SKIP",
            'confidence': 0.0,
            'call_probability': 0.5,
            'put_probability': 0.5,
            'quality_score': 0,
            'meta_reject': False,
            'model_predictions': {},
            'edge_over_breakeven': 0.0,
            'expected_return': 0.0,
            'expiry_bars': 4,
            'payout_rate': 0.80,
            'timestamp': datetime.now().isoformat(),
            'skip_reason': reason,
        }
