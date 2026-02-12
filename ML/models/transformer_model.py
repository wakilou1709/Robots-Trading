"""
ProTrendEA ML - Transformer Model
Attention-based model for market regime detection
"""

import numpy as np
from typing import Tuple, Dict, Optional
import os

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Transformer model will be disabled.")

from .base_model import BaseModel


if TORCH_AVAILABLE:
    class TransformerEncoder(nn.Module):
        """Simple Transformer Encoder for time series classification"""

        def __init__(self, n_features: int, d_model: int = 64, n_heads: int = 4,
                     n_layers: int = 2, dropout: float = 0.1, seq_length: int = 60):
            super().__init__()

            self.n_features = n_features
            self.d_model = d_model
            self.seq_length = seq_length

            # Input projection
            self.input_projection = nn.Linear(n_features, d_model)

            # Positional encoding
            self.pos_encoding = self._create_positional_encoding(seq_length, d_model)

            # Transformer encoder layers
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

            # Output layers
            self.fc = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 3)  # 3 classes: SELL, HOLD, BUY
            )

            self.softmax = nn.Softmax(dim=-1)

        def _create_positional_encoding(self, seq_length: int, d_model: int):
            """Create sinusoidal positional encoding"""
            position = torch.arange(seq_length).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))

            pe = torch.zeros(1, seq_length, d_model)
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)

            return nn.Parameter(pe, requires_grad=False)

        def forward(self, x):
            # x shape: (batch, seq_length, n_features)
            batch_size = x.size(0)

            # Project input
            x = self.input_projection(x)

            # Add positional encoding
            x = x + self.pos_encoding[:, :x.size(1), :]

            # Transformer encoding
            x = self.transformer(x)

            # Global average pooling
            x = x.mean(dim=1)

            # Classification
            logits = self.fc(x)
            probs = self.softmax(logits)

            return probs, logits


class TransformerModel(BaseModel):
    """
    Transformer model for market regime detection using attention mechanism.

    Advantages:
    - Captures long-range dependencies
    - Attention weights show which features/timesteps matter
    - State-of-the-art for time series
    """

    def __init__(self, weight: float = 0.25, config: Optional[Dict] = None):
        super().__init__("transformer", weight)

        self.config = config or {
            'd_model': 64,
            'n_heads': 4,
            'n_layers': 2,
            'dropout': 0.1,
            'learning_rate': 0.0001,
            'batch_size': 32,
            'epochs': 100,
            'patience': 15
        }

        self.device = None
        self.n_features = None
        self.seq_length = 60

    def _setup_device(self):
        """Setup computation device"""
        if TORCH_AVAILABLE:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            print(f"Transformer using device: {self.device}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Train the Transformer model.

        Args:
            X_train: Training sequences of shape (n_samples, seq_length, n_features)
            y_train: Training labels
            X_val: Validation sequences
            y_val: Validation labels

        Returns:
            Training metrics
        """
        if not TORCH_AVAILABLE:
            return {'error': 'PyTorch not available'}

        self._setup_device()

        # Validate input shape
        if len(X_train.shape) != 3:
            raise ValueError(f"Expected 3D input, got shape {X_train.shape}")

        self.seq_length = X_train.shape[1]
        self.n_features = X_train.shape[2]

        # Create model
        self.model = TransformerEncoder(
            n_features=self.n_features,
            d_model=self.config['d_model'],
            n_heads=self.config['n_heads'],
            n_layers=self.config['n_layers'],
            dropout=self.config['dropout'],
            seq_length=self.seq_length
        ).to(self.device)

        # Create data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True
        )

        if X_val is not None:
            val_dataset = TensorDataset(
                torch.FloatTensor(X_val),
                torch.LongTensor(y_val)
            )
            val_loader = DataLoader(val_dataset, batch_size=self.config['batch_size'])

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=0.01
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None

        for epoch in range(self.config['epochs']):
            # Train
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                probs, logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                train_correct += (probs.argmax(dim=1) == batch_y).sum().item()
                train_total += batch_y.size(0)

            train_accuracy = train_correct / train_total

            # Validation
            if X_val is not None:
                self.model.eval()
                val_loss = 0
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device)
                        batch_y = batch_y.to(self.device)

                        probs, logits = self.model(batch_X)
                        loss = criterion(logits, batch_y)

                        val_loss += loss.item()
                        val_correct += (probs.argmax(dim=1) == batch_y).sum().item()
                        val_total += batch_y.size(0)

                val_accuracy = val_correct / val_total
                scheduler.step(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1

                if patience_counter >= self.config['patience']:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch + 1}: train_acc={train_accuracy:.4f}, val_acc={val_accuracy:.4f}")

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.is_trained = True

        metrics = {
            'train_accuracy': train_accuracy,
            'final_train_loss': train_loss / len(train_loader)
        }

        if X_val is not None:
            metrics['val_accuracy'] = val_accuracy
            metrics['best_val_loss'] = best_val_loss

        return metrics

    def predict(self, X: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Make prediction on sequence data.

        Args:
            X: Input sequence of shape (1, seq_length, n_features)

        Returns:
            Tuple of (prediction, confidence, probabilities)
        """
        if not self.is_trained or self.model is None:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        if not TORCH_AVAILABLE:
            return 'HOLD', 0.33, np.array([0.33, 0.34, 0.33])

        # Ensure correct shape
        if len(X.shape) == 2:
            X = X.reshape(1, X.shape[0], X.shape[1])

        # Convert to tensor
        X_tensor = torch.FloatTensor(X).to(self.device)

        # Predict
        self.model.eval()
        with torch.no_grad():
            probs, _ = self.model(X_tensor)
            probabilities = probs.cpu().numpy()[0]

        # Decode prediction
        prediction, confidence = self.decode_prediction(probabilities)

        # Track prediction
        self.add_prediction(prediction, X[0, -1, :] if len(X.shape) == 3 else X)

        return prediction, confidence, probabilities

    def save(self, path: str):
        """Save model to disk"""
        if self.model is not None and TORCH_AVAILABLE:
            model_path = os.path.join(path, 'transformer_model.pt')
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'config': self.config,
                'n_features': self.n_features,
                'seq_length': self.seq_length,
                'weight': self.weight,
                'recent_accuracy': self.recent_accuracy
            }, model_path)

            print(f"Transformer model saved to {path}")

    def load(self, path: str) -> bool:
        """Load model from disk"""
        if not TORCH_AVAILABLE:
            print("Cannot load Transformer: PyTorch not available")
            return False

        try:
            model_path = os.path.join(path, 'transformer_model.pt')

            if os.path.exists(model_path):
                self._setup_device()

                checkpoint = torch.load(model_path, map_location=self.device)

                self.config = checkpoint.get('config', self.config)
                self.n_features = checkpoint.get('n_features')
                self.seq_length = checkpoint.get('seq_length', 60)
                self.weight = checkpoint.get('weight', self.weight)
                self.recent_accuracy = checkpoint.get('recent_accuracy', 0.5)

                # Rebuild model
                self.model = TransformerEncoder(
                    n_features=self.n_features,
                    d_model=self.config['d_model'],
                    n_heads=self.config['n_heads'],
                    n_layers=self.config['n_layers'],
                    dropout=self.config['dropout'],
                    seq_length=self.seq_length
                ).to(self.device)

                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.model.eval()
                self.is_trained = True

                print(f"Transformer model loaded from {path}")
                return True

        except Exception as e:
            print(f"Error loading Transformer model: {e}")

        return False

    def online_update(self, X: np.ndarray, y: np.ndarray, epochs: int = 5):
        """
        Perform online learning update.

        Args:
            X: New training sequences
            y: New labels
            epochs: Number of epochs
        """
        if not self.is_trained or self.model is None or not TORCH_AVAILABLE:
            return

        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.LongTensor(y)
        )
        loader = DataLoader(dataset, batch_size=min(32, len(X)), shuffle=True)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'] * 0.1  # Lower LR for fine-tuning
        )

        self.model.train()
        for _ in range(epochs):
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                _, logits = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

        self.model.eval()
