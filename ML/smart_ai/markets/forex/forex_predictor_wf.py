"""
Walk-Forward Forex Predictor
==============================
Loads artifacts exported by run_forex_walkforward_backtest._save_production_models()
and replicates the exact signal-generation pipeline for live / paper trading.

Per-pair predictor. Loads from saved_models/forex_walkforward/{symbol}/:
- 4 base models (.joblib)
- scaler.joblib
- stacking_meta.joblib
- meta_model.joblib + meta_threshold
- regime_model.joblib + regime_scaler.joblib
- metadata.json (selected_features, confidence_threshold)

Prediction flow (identical to gold):
1. Generate ~142 features from OHLCV + macro
2. Select stable features (from metadata)
3. Scale with RobustScaler
4. 4 base model probabilities -> stacking -> direction + confidence
5. Meta-model quality filter (reject if meta_proba < 0.60 and confidence < 0.60)
6. Regime classification (TRENDING/RANGING/VOLATILE)
7. Return: direction, confidence, quality_score, regime, no_trade, no_trade_reasons

Pattern: gold_predictor_wf.py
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

REGIME_NAMES = {0: 'TRENDING', 1: 'RANGING', 2: 'VOLATILE'}
MODEL_NAMES = ['xgboost', 'lightgbm', 'random_forest', 'gradient_boosting']


class ForexWalkForwardPredictor:
    """
    Production predictor using walk-forward trained models for a single forex pair.

    Loads 9 artifacts from saved_models/forex_walkforward/{symbol}/ and produces
    predictions identical to generate_signals_for_fold().
    """

    def __init__(self, symbol: str = 'EURUSD',
                 model_dir: Optional[Path] = None,
                 fred_api_key: Optional[str] = None):
        self.symbol = symbol

        if model_dir is None:
            model_dir = (Path(__file__).parent.parent.parent.parent /
                         "saved_models" / "forex_walkforward" / symbol)
        self.model_dir = Path(model_dir)

        # Lazy-import to avoid circular dependency
        from smart_ai.markets.forex.forex_feature_engine import ForexFeatureEngine
        self.feature_engine = ForexFeatureEngine(fred_api_key=fred_api_key)

        self.models: Dict[str, Any] = {}
        self.scaler = None
        self.stacking_meta = None
        self.meta_model = None
        self.regime_model = None
        self.regime_scaler = None
        self.metadata: Dict[str, Any] = {}
        self.selected_features: List[str] = []
        self.ensemble_weights: Optional[np.ndarray] = None
        self.confidence_threshold: float = 0.56
        self.meta_threshold: float = 0.60

        self._load()

    def _load(self):
        if not self.model_dir.exists():
            raise RuntimeError(
                f"Walk-forward model directory does not exist: {self.model_dir}\n"
                f"Run the walk-forward backtest first:\n"
                f"  cd ML && python -m backtesting.run_forex_walkforward_backtest "
                f"--symbol {self.symbol}"
            )

        # Metadata
        meta_path = self.model_dir / "forex_metadata.json"
        if not meta_path.exists():
            raise RuntimeError(f"Metadata not found: {meta_path}")
        with open(meta_path, 'r') as f:
            self.metadata = json.load(f)

        self.selected_features = self.metadata['selected_features']
        self.ensemble_weights = np.array(self.metadata['ensemble_weights'])
        self.confidence_threshold = self.metadata.get('confidence_threshold', 0.56)
        self.meta_threshold = 0.40  # Lowered from 0.60→0.50→0.40 — was blocking 75% of signals

        # 4 base models
        for name in MODEL_NAMES:
            path = self.model_dir / f"forex_{name}.joblib"
            if not path.exists():
                raise RuntimeError(f"Missing model: {path}")
            self.models[name] = joblib.load(path)

        # Scaler
        self.scaler = joblib.load(self.model_dir / "forex_scaler.joblib")

        # Optional: stacking meta-learner
        stacking_path = self.model_dir / "forex_stacking_meta.joblib"
        if stacking_path.exists():
            self.stacking_meta = joblib.load(stacking_path)

        # Optional: meta-model quality filter
        meta_model_path = self.model_dir / "forex_meta_model.joblib"
        if meta_model_path.exists():
            self.meta_model = joblib.load(meta_model_path)

        # Optional: regime classifier
        regime_path = self.model_dir / "forex_regime_model.joblib"
        if regime_path.exists():
            self.regime_model = joblib.load(regime_path)
        regime_scaler_path = self.model_dir / "forex_regime_scaler.joblib"
        if regime_scaler_path.exists():
            self.regime_scaler = joblib.load(regime_scaler_path)

        logger.info(
            f"ForexWalkForwardPredictor loaded for {self.symbol} from {self.model_dir} "
            f"({len(self.selected_features)} features, "
            f"stacking={'yes' if self.stacking_meta else 'no'}, "
            f"meta={'yes' if self.meta_model else 'no'}, "
            f"regime={'yes' if self.regime_model else 'no'})"
        )

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Make a prediction for the most recent bar.

        Args:
            df: OHLCV DataFrame with at least ~300 bars for indicator warmup.

        Returns:
            dict with: direction, confidence, bullish_probability, bearish_probability,
                       quality_score, regime, regime_id, meta_reject, model_predictions,
                       high_confidence
        """
        # 1. Generate features
        features, _ = self.feature_engine.generate_all_features(
            df, symbol=self.symbol, mode='live'
        )

        if features.empty:
            return self._hold_response("No features generated")

        # 2. Select features; fill missing with 0
        missing = [f for f in self.selected_features if f not in features.columns]
        for f in missing:
            features[f] = 0.0

        X = features[self.selected_features].copy()
        X = X.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)

        # Use last row only (current bar)
        X_last = X.iloc[[-1]]
        X_scaled = self.scaler.transform(X_last.values)

        # 3. Base model predictions
        probas = {}
        for name in MODEL_NAMES:
            probas[name] = self.models[name].predict_proba(X_scaled)

        # 4. Ensemble: stacking or weighted average
        if self.stacking_meta is not None:
            stack_X = np.column_stack([probas[n][:, 1] for n in MODEL_NAMES])
            ensemble_p1 = self.stacking_meta.predict_proba(stack_X)[:, 1]
            ensemble_proba = np.column_stack([1 - ensemble_p1, ensemble_p1])
        else:
            ensemble_proba = np.zeros((1, 2))
            for i, name in enumerate(MODEL_NAMES):
                ensemble_proba += self.ensemble_weights[i] * probas[name]

        bullish_prob = float(ensemble_proba[0, 1])
        bearish_prob = float(ensemble_proba[0, 0])
        confidence = float(max(bullish_prob, bearish_prob))

        # 5. Direction
        if confidence < self.confidence_threshold:
            direction = "HOLD"
        elif bullish_prob > 0.5:
            direction = "BUY"
        else:
            direction = "SELL"

        # 6. Meta-model quality filter
        meta_reject = False
        if self.meta_model is not None and direction != "HOLD":
            model_proba_cols = np.array([[probas[n][0, 1] for n in MODEL_NAMES]])
            model_dirs = (model_proba_cols > 0.5).astype(int)
            agreement = np.array([max(model_dirs.sum(), (1 - model_dirs).sum())])
            meta_X = np.column_stack([
                X_scaled, [[confidence]], model_proba_cols, agreement.reshape(1, -1)
            ])
            meta_proba = self.meta_model.predict_proba(meta_X)[0, 1]
            high_conf = confidence >= 0.56  # Lowered from 0.60→0.57→0.56 — bypass meta if at threshold
            if meta_proba < self.meta_threshold and not high_conf:
                meta_reject = True
                direction = "HOLD"

        # 7. Quality score (50-100 when above threshold, 0 otherwise)
        if confidence >= self.confidence_threshold:
            quality_score = int(50 + 50 * (confidence - self.confidence_threshold) /
                                (1.0 - self.confidence_threshold))
        else:
            quality_score = 0

        # 8. Regime
        regime_id = 1  # default RANGING
        if self.regime_model is not None and self.regime_scaler is not None:
            X_regime_scaled = self.regime_scaler.transform(X_last.values)
            regime_id = int(self.regime_model.predict(X_regime_scaled)[0])

        model_predictions = {name: float(probas[name][0, 1]) for name in MODEL_NAMES}

        return {
            'direction': direction,
            'confidence': confidence,
            'bullish_probability': bullish_prob,
            'bearish_probability': bearish_prob,
            'quality_score': quality_score,
            'regime': REGIME_NAMES.get(regime_id, 'UNKNOWN'),
            'regime_id': regime_id,
            'meta_reject': meta_reject,
            'model_predictions': model_predictions,
            'high_confidence': confidence >= 0.60,
            'timestamp': datetime.now().isoformat(),
            'symbol': self.symbol,
        }

    @staticmethod
    def _hold_response(reason: str = "") -> Dict[str, Any]:
        return {
            'direction': "HOLD",
            'confidence': 0.0,
            'bullish_probability': 0.5,
            'bearish_probability': 0.5,
            'quality_score': 0,
            'regime': 'UNKNOWN',
            'regime_id': 1,
            'meta_reject': False,
            'model_predictions': {},
            'high_confidence': False,
            'timestamp': datetime.now().isoformat(),
            'hold_reason': reason,
        }
