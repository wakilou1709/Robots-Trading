"""
ProTrendEA ML - LSTM Model
Long Short-Term Memory network for sequential pattern recognition
"""

import numpy as np
from typing import Tuple, Dict, Optional
import os

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. LSTM model will be disabled.")

from .base_model import BaseModel


class LSTMModel(BaseModel):
    """
    LSTM model for capturing temporal dependencies in trading data.

    Architecture:
    - 2 LSTM layers with dropout
    - Dense layers for classification
    - Outputs 3 classes: SELL, HOLD, BUY
    """

    def __init__(self, weight: float = 0.30, config: Optional[Dict] = None):
        super().__init__("lstm", weight)

        self.config = config or {
            'sequence_length': 60,
            'hidden_units': [128, 64],
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100
        }

        self.n_features = None

    def _build_model(self, n_features: int) -> 'Sequential':
        """Build LSTM architecture"""
        if not TF_AVAILABLE:
            raise RuntimeError("TensorFlow is required for LSTM model")

        model = Sequential([
            # First LSTM layer
            LSTM(
                self.config['hidden_units'][0],
                return_sequences=True,
                input_shape=(self.config['sequence_length'], n_features)
            ),
            BatchNormalization(),
            Dropout(self.config['dropout']),

            # Second LSTM layer
            LSTM(
                self.config['hidden_units'][1],
                return_sequences=False
            ),
            BatchNormalization(),
            Dropout(self.config['dropout']),

            # Dense layers
            Dense(32, activation='relu'),
            Dropout(self.config['dropout'] / 2),

            # Output layer (3 classes: SELL=0, HOLD=1, BUY=2)
            Dense(3, activation='softmax')
        ])

        optimizer = Adam(learning_rate=self.config['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the LSTM model.

        Args:
            X_train: Training sequences of shape (n_samples, sequence_length, n_features)
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels

        Returns:
            Training metrics
        """
        if not TF_AVAILABLE:
            return {'error': 'TensorFlow not available'}

        # Validate input shape
        if len(X_train.shape) != 3:
            raise ValueError(f"Expected 3D input (samples, seq_len, features), got shape {X_train.shape}")

        self.n_features = X_train.shape[2]
        self.model = self._build_model(self.n_features)

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5
            )
        ]

        # Train
        validation_data = (X_val, y_val) if X_val is not None else None

        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=callbacks,
            verbose=1
        )

        self.is_trained = True

        # Return metrics
        metrics = {
            'train_loss': float(history.history['loss'][-1]),
            'train_accuracy': float(history.history['accuracy'][-1])
        }

        if X_val is not None:
            metrics['val_loss'] = float(history.history['val_loss'][-1])
            metrics['val_accuracy'] = float(history.history['val_accuracy'][-1])

        return metrics

    def predict(self, X: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Make prediction on sequence data.

        Args:
            X: Input sequence of shape (1, sequence_length, n_features)

        Returns:
            Tuple of (prediction, confidence, probabilities)
        """
        if not self.is_trained or self.model is None:
            # Return neutral prediction if not trained
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        if not TF_AVAILABLE:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        # Ensure correct shape
        if len(X.shape) == 2:
            X = X.reshape(1, X.shape[0], X.shape[1])

        # Predict
        probabilities = self.model.predict(X, verbose=0)[0]

        # Decode prediction
        prediction, confidence = self.decode_prediction(probabilities)

        # Track prediction
        self.add_prediction(prediction, X[0, -1, :] if len(X.shape) == 3 else X)

        return prediction, confidence, probabilities

    def save(self, path: str):
        """Save model to disk"""
        if self.model is not None and TF_AVAILABLE:
            model_path = os.path.join(path, 'lstm_model.h5')
            self.model.save(model_path)

            # Save config
            config_path = os.path.join(path, 'lstm_config.npy')
            np.save(config_path, {
                'config': self.config,
                'n_features': self.n_features,
                'weight': self.weight,
                'recent_accuracy': self.recent_accuracy
            })

            print(f"LSTM model saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk"""
        if not TF_AVAILABLE:
            print("Cannot load LSTM: TensorFlow not available")
            return False

        try:
            model_path = os.path.join(path, 'lstm_model.h5')
            config_path = os.path.join(path, 'lstm_config.npy')

            if os.path.exists(model_path):
                self.model = load_model(model_path)
                self.is_trained = True

                if os.path.exists(config_path):
                    saved_data = np.load(config_path, allow_pickle=True).item()
                    self.config = saved_data.get('config', self.config)
                    self.n_features = saved_data.get('n_features')
                    self.weight = saved_data.get('weight', self.weight)
                    self.recent_accuracy = saved_data.get('recent_accuracy', 0.5)

                print(f"LSTM model loaded from {path}")
                return True

        except Exception as e:
            print(f"Error loading LSTM model: {e}")

        return False

    def online_update(self, X: np.ndarray, y: np.ndarray, epochs: int = 5):
        """
        Perform online learning update.

        Args:
            X: New training sequences
            y: New labels
            epochs: Number of epochs for update
        """
        if not self.is_trained or self.model is None or not TF_AVAILABLE:
            return

        self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=min(32, len(X)),
            verbose=0
        )
