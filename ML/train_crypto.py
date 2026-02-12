"""
ProTrendEA - Entrainement des Modeles ML pour Crypto
Entraine les 4 modeles (LSTM, Transformer, XGBoost, RandomForest) sur donnees crypto
"""

import os
import sys
import json
import logging
import pickle
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import yaml

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from training.crypto_data_collector import CryptoDataCollector
from training.professional_labeling import ProfessionalLabeler
from features.feature_engine import FeatureEngine

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CryptoModelTrainer:
    """
    Entraine les modeles ML sur les donnees crypto de Binance.
    Adapte les parametres pour la volatilite plus elevee des cryptos.
    """

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialise le trainer.

        Args:
            config_path: Chemin vers la configuration Binance
        """
        self.config = self._load_config(config_path)
        self.feature_engine = FeatureEngine()
        self.models_dir = os.path.join(
            os.path.dirname(__file__),
            self.config.get('ml_models', {}).get('models_directory', 'saved_models/crypto')
        )
        os.makedirs(self.models_dir, exist_ok=True)

        # Parametres adaptes pour crypto (volatilite plus elevee)
        self.crypto_params = {
            'atr_multiplier_sl': 1.5,   # Stop loss plus large pour crypto
            'atr_multiplier_tp': 3.0,   # Take profit plus large
            'min_profit_threshold': 0.005,  # 0.5% min pour un trade profitable
            'lookback_bars': 20,        # Barres pour evaluer le resultat
        }

    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Charge la configuration"""
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                'config', 'binance_config.yaml'
            )

        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)

        return {
            'ml_models': {
                'models_directory': 'saved_models/crypto',
                'lstm': {'enabled': True, 'sequence_length': 60},
                'transformer': {'enabled': True},
                'xgboost': {'enabled': True},
                'random_forest': {'enabled': True},
            }
        }

    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare les donnees pour l'entrainement.

        Args:
            df: DataFrame avec indicateurs calcules

        Returns:
            Tuple (X features, y labels)
        """
        logger.info("Preparation des donnees d'entrainement...")

        # Colonnes de features
        feature_cols = [
            'ema_fast', 'ema_medium', 'ema_slow', 'ema_fast_prev', 'ema_medium_prev',
            'adx_value', 'adx_plus_di', 'adx_minus_di',
            'rsi_value', 'rsi_prev',
            'macd_main', 'macd_signal', 'macd_histogram', 'macd_hist_prev',
            'bb_upper', 'bb_middle', 'bb_lower',
            'atr_value', 'price_close', 'price_high', 'price_low'
        ]

        # Verifie que toutes les colonnes existent
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            logger.warning(f"Colonnes manquantes: {missing_cols}")
            feature_cols = [c for c in feature_cols if c in df.columns]

        # Cree les labels avec la methode adaptee crypto
        labels = self._create_crypto_labels(df)

        # Prepare X
        X = df[feature_cols].values.astype(np.float32)

        # Aligne labels avec X (labels commence un peu plus tard)
        min_len = min(len(X), len(labels))
        X = X[-min_len:]
        y = labels[-min_len:]

        # Supprime les NaN
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_mask]
        y = y[valid_mask]

        logger.info(f"Donnees preparees: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"Distribution labels: BUY={np.sum(y==1)}, HOLD={np.sum(y==0)}, SELL={np.sum(y==-1)}")

        return X, y

    def _create_crypto_labels(self, df: pd.DataFrame) -> np.ndarray:
        """
        Cree les labels pour le trading crypto.
        Adapte pour la volatilite elevee des cryptos.

        Args:
            df: DataFrame avec prix et indicateurs

        Returns:
            Array de labels (-1=SELL, 0=HOLD, 1=BUY)
        """
        closes = df['price_close'].values if 'price_close' in df.columns else df['close'].values
        atr = df['atr_value'].values if 'atr_value' in df.columns else np.ones(len(closes))

        labels = np.zeros(len(closes))
        lookback = self.crypto_params['lookback_bars']

        for i in range(len(closes) - lookback):
            current_price = closes[i]
            future_prices = closes[i+1:i+lookback+1]

            # Maximum et minimum futurs
            max_future = np.max(future_prices)
            min_future = np.min(future_prices)

            # Calcul du mouvement relatif
            up_move = (max_future - current_price) / current_price
            down_move = (current_price - min_future) / current_price

            # Seuil adapte a la volatilite (ATR-based)
            threshold = max(
                self.crypto_params['min_profit_threshold'],
                atr[i] / current_price * 2  # 2x ATR comme seuil
            )

            # Determine le label
            if up_move > threshold and up_move > down_move * 1.5:
                labels[i] = 1  # BUY
            elif down_move > threshold and down_move > up_move * 1.5:
                labels[i] = -1  # SELL
            else:
                labels[i] = 0  # HOLD

        return labels

    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Entraine le modele XGBoost"""
        try:
            import xgboost as xgb
        except ImportError:
            logger.error("XGBoost non installe")
            return {}

        logger.info("Entrainement XGBoost...")

        # Convertit labels (-1,0,1) en (0,1,2) pour xgboost multiclass
        y_train_xgb = y_train.copy()
        y_train_xgb[y_train_xgb == -1] = 2
        y_val_xgb = y_val.copy()
        y_val_xgb[y_val_xgb == -1] = 2

        xgb_config = self.config.get('ml_models', {}).get('xgboost', {})

        model = xgb.XGBClassifier(
            n_estimators=xgb_config.get('n_estimators', 200),
            max_depth=xgb_config.get('max_depth', 6),
            learning_rate=xgb_config.get('learning_rate', 0.1),
            objective='multi:softprob',
            num_class=3,
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42
        )

        model.fit(
            X_train, y_train_xgb,
            eval_set=[(X_val, y_val_xgb)],
            verbose=False
        )

        # Evaluation
        train_acc = model.score(X_train, y_train_xgb)
        val_acc = model.score(X_val, y_val_xgb)

        logger.info(f"XGBoost - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Sauvegarde
        model_path = os.path.join(self.models_dir, 'xgboost')
        os.makedirs(model_path, exist_ok=True)

        model.save_model(os.path.join(model_path, 'xgboost_model.json'))

        # Sauvegarde meta
        meta = {
            'train_accuracy': float(train_acc),
            'val_accuracy': float(val_acc),
            'n_features': X_train.shape[1],
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto'
        }
        with open(os.path.join(model_path, 'xgboost_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)

        return {'model': model, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray,
                            X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Entraine le modele Random Forest"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler

        logger.info("Entrainement Random Forest...")

        rf_config = self.config.get('ml_models', {}).get('random_forest', {})

        # Normalisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        model = RandomForestClassifier(
            n_estimators=rf_config.get('n_estimators', 150),
            max_depth=rf_config.get('max_depth', 10),
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train_scaled, y_train)

        # Evaluation
        train_acc = model.score(X_train_scaled, y_train)
        val_acc = model.score(X_val_scaled, y_val)

        logger.info(f"Random Forest - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Sauvegarde
        model_path = os.path.join(self.models_dir, 'random_forest')
        os.makedirs(model_path, exist_ok=True)

        with open(os.path.join(model_path, 'random_forest_model.pkl'), 'wb') as f:
            pickle.dump(model, f)

        with open(os.path.join(model_path, 'rf_scaler.pkl'), 'wb') as f:
            pickle.dump(scaler, f)

        meta = {
            'train_accuracy': float(train_acc),
            'val_accuracy': float(val_acc),
            'n_features': X_train.shape[1],
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto'
        }
        with open(os.path.join(model_path, 'rf_meta.pkl'), 'wb') as f:
            pickle.dump(meta, f)

        return {'model': model, 'scaler': scaler, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_lstm(self, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Entraine le modele LSTM"""
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            logger.error("TensorFlow non installe")
            return {}

        logger.info("Entrainement LSTM...")

        lstm_config = self.config.get('ml_models', {}).get('lstm', {})
        sequence_length = lstm_config.get('sequence_length', 60)

        # Normalisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Cree sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train, sequence_length)
        X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val, sequence_length)

        if len(X_train_seq) == 0:
            logger.error("Pas assez de donnees pour LSTM")
            return {}

        # Convertit labels pour classification
        y_train_cat = tf.keras.utils.to_categorical(y_train_seq + 1, 3)  # (-1,0,1) -> (0,1,2)
        y_val_cat = tf.keras.utils.to_categorical(y_val_seq + 1, 3)

        # Modele
        model = Sequential([
            LSTM(lstm_config.get('hidden_size', 128), return_sequences=True,
                 input_shape=(sequence_length, X_train.shape[1])),
            BatchNormalization(),
            Dropout(lstm_config.get('dropout', 0.2)),
            LSTM(64, return_sequences=False),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(3, activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        callbacks = [
            EarlyStopping(patience=10, restore_best_weights=True),
            ReduceLROnPlateau(factor=0.5, patience=5)
        ]

        history = model.fit(
            X_train_seq, y_train_cat,
            validation_data=(X_val_seq, y_val_cat),
            epochs=50,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )

        # Evaluation
        train_loss, train_acc = model.evaluate(X_train_seq, y_train_cat, verbose=0)
        val_loss, val_acc = model.evaluate(X_val_seq, y_val_cat, verbose=0)

        logger.info(f"LSTM - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        # Sauvegarde
        model_path = os.path.join(self.models_dir, 'lstm')
        os.makedirs(model_path, exist_ok=True)

        model.save(os.path.join(model_path, 'lstm_model.h5'))

        # Sauvegarde config et scaler
        config_data = {
            'sequence_length': sequence_length,
            'n_features': X_train.shape[1],
            'scaler_mean': scaler.mean_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
            'trained_at': datetime.now().isoformat(),
            'type': 'crypto'
        }
        np.save(os.path.join(model_path, 'lstm_config.npy'), config_data)

        return {'model': model, 'scaler': scaler, 'train_acc': train_acc, 'val_acc': val_acc}

    def train_transformer(self, X_train: np.ndarray, y_train: np.ndarray,
                          X_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Entraine le modele Transformer"""
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            logger.error("PyTorch non installe")
            return {}

        logger.info("Entrainement Transformer...")

        transformer_config = self.config.get('ml_models', {}).get('transformer', {})
        sequence_length = 60

        # Normalisation
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        # Cree sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_scaled, y_train, sequence_length)
        X_val_seq, y_val_seq = self._create_sequences(X_val_scaled, y_val, sequence_length)

        if len(X_train_seq) == 0:
            logger.error("Pas assez de donnees pour Transformer")
            return {}

        # Convertit en tensors
        X_train_t = torch.FloatTensor(X_train_seq)
        y_train_t = torch.LongTensor(y_train_seq + 1)  # (-1,0,1) -> (0,1,2)
        X_val_t = torch.FloatTensor(X_val_seq)
        y_val_t = torch.LongTensor(y_val_seq + 1)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        val_dataset = TensorDataset(X_val_t, y_val_t)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32)

        # Modele Transformer simple
        class SimpleTransformer(nn.Module):
            def __init__(self, input_dim, d_model, nhead, num_layers, num_classes):
                super().__init__()
                self.input_proj = nn.Linear(input_dim, d_model)
                encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                self.fc = nn.Linear(d_model, num_classes)

            def forward(self, x):
                x = self.input_proj(x)
                x = self.transformer(x)
                x = x.mean(dim=1)  # Global average pooling
                return self.fc(x)

        model = SimpleTransformer(
            input_dim=X_train.shape[1],
            d_model=transformer_config.get('d_model', 64),
            nhead=transformer_config.get('nhead', 4),
            num_layers=transformer_config.get('num_layers', 2),
            num_classes=3
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)

        best_val_acc = 0
        patience_counter = 0

        for epoch in range(50):
            # Train
            model.train()
            train_loss = 0
            correct = 0
            total = 0

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()

            train_acc = correct / total

            # Validation
            model.eval()
            val_loss = 0
            correct = 0
            total = 0

            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    outputs = model(X_batch)
                    loss = criterion(outputs, y_batch)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    total += y_batch.size(0)
                    correct += predicted.eq(y_batch).sum().item()

            val_acc = correct / total
            scheduler.step(val_loss)

            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}: Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= 10:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break

        # Restaure le meilleur modele
        model.load_state_dict(best_model_state)

        logger.info(f"Transformer - Best Val Acc: {best_val_acc:.4f}")

        # Sauvegarde
        model_path = os.path.join(self.models_dir, 'transformer')
        os.makedirs(model_path, exist_ok=True)

        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {
                'input_dim': X_train.shape[1],
                'd_model': transformer_config.get('d_model', 64),
                'nhead': transformer_config.get('nhead', 4),
                'num_layers': transformer_config.get('num_layers', 2),
                'sequence_length': sequence_length,
                'type': 'crypto'
            },
            'scaler_mean': scaler.mean_.tolist(),
            'scaler_scale': scaler.scale_.tolist(),
        }, os.path.join(model_path, 'transformer_model.pt'))

        return {'model': model, 'scaler': scaler, 'val_acc': best_val_acc}

    def _create_sequences(self, X: np.ndarray, y: np.ndarray,
                          sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
        """Cree des sequences pour LSTM/Transformer"""
        X_seq, y_seq = [], []

        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:i+sequence_length])
            y_seq.append(y[i+sequence_length-1])

        return np.array(X_seq), np.array(y_seq)

    def train_all_models(self, df: pd.DataFrame) -> Dict:
        """
        Entraine tous les modeles configures.

        Args:
            df: DataFrame avec donnees et indicateurs

        Returns:
            Dictionnaire avec resultats d'entrainement
        """
        # Prepare donnees
        X, y = self.prepare_training_data(df)

        # Split train/val
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        logger.info(f"Split: {len(X_train)} train, {len(X_val)} validation")

        results = {}
        ml_config = self.config.get('ml_models', {})

        # XGBoost
        if ml_config.get('xgboost', {}).get('enabled', True):
            results['xgboost'] = self.train_xgboost(X_train, y_train, X_val, y_val)

        # Random Forest
        if ml_config.get('random_forest', {}).get('enabled', True):
            results['random_forest'] = self.train_random_forest(X_train, y_train, X_val, y_val)

        # LSTM
        if ml_config.get('lstm', {}).get('enabled', True):
            results['lstm'] = self.train_lstm(X_train, y_train, X_val, y_val)

        # Transformer
        if ml_config.get('transformer', {}).get('enabled', True):
            results['transformer'] = self.train_transformer(X_train, y_train, X_val, y_val)

        return results


def main():
    """Point d'entree principal"""
    print("""
    ============================================================
    |     ProTrendEA - Entrainement Modeles Crypto             |
    |                                                          |
    |  Entraine les modeles ML sur les donnees Binance         |
    ============================================================
    """)

    # Collecte les donnees
    logger.info("Etape 1: Collecte des donnees...")
    collector = CryptoDataCollector()

    # Utilise l'intervalle 15m pour l'entrainement principal
    df = collector.get_combined_training_data(interval='15m')

    if df.empty:
        logger.error("Aucune donnee collectee! Verifiez votre connexion.")
        return

    logger.info(f"Donnees collectees: {len(df)} lignes")

    # Sauvegarde les donnees
    output_dir = os.path.join(os.path.dirname(__file__), 'data', 'crypto')
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, 'combined_15m_data.csv'), index=False)

    # Entraine les modeles
    logger.info("\nEtape 2: Entrainement des modeles...")
    trainer = CryptoModelTrainer()
    results = trainer.train_all_models(df)

    # Affiche resume
    print("\n" + "="*60)
    print("RESUME DE L'ENTRAINEMENT")
    print("="*60)

    for model_name, result in results.items():
        if result:
            val_acc = result.get('val_acc', 0)
            print(f"  {model_name:15s}: Val Accuracy = {val_acc:.4f}")

    print("="*60)
    print(f"Modeles sauvegardes dans: {trainer.models_dir}")


if __name__ == '__main__':
    main()
