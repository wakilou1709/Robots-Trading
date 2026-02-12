"""
ProTrendEA ML - Model Training Script
Train all ML models on historical data
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import logging

# Add ML directory to path
ml_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ml_dir)

from training.data_collector import DataCollector
from features.feature_engine import FeatureEngine
from ensemble_model import EnsemblePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_training_data(data: dict, sequence_length: int = 60,
                          train_ratio: float = 0.7,
                          val_ratio: float = 0.15):
    """
    Prepare data for model training.

    Args:
        data: Dictionary of DataFrames per symbol
        sequence_length: Sequence length for LSTM
        train_ratio: Training data ratio
        val_ratio: Validation data ratio

    Returns:
        Tuple of (X_train, y_train, X_val, y_val, X_test, y_test)
    """
    feature_engine = FeatureEngine()
    feature_columns = feature_engine.RAW_FEATURES

    all_sequences = []
    all_labels = []

    for symbol, df in data.items():
        logger.info(f"Processing {symbol}: {len(df)} rows")

        # Extract features
        features = []
        labels = []

        for i in range(len(df)):
            row = df.iloc[i]
            raw_features = {col: row[col] for col in feature_columns if col in df.columns}

            # Fill missing with defaults
            for col in feature_columns:
                if col not in raw_features:
                    raw_features[col] = 0.0

            feature_vector = feature_engine.create_features(raw_features)
            features.append(feature_vector)
            labels.append(int(row['label']))

        # Create sequences
        for i in range(sequence_length, len(features)):
            sequence = np.array(features[i-sequence_length:i])
            all_sequences.append(sequence)
            all_labels.append(labels[i-1])

    X = np.array(all_sequences)
    y = np.array(all_labels)

    logger.info(f"Total samples: {len(X)}")
    logger.info(f"Label distribution: SELL={np.sum(y==0)}, HOLD={np.sum(y==1)}, BUY={np.sum(y==2)}")

    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    # Split
    n_train = int(len(X) * train_ratio)
    n_val = int(len(X) * val_ratio)

    X_train = X[:n_train]
    y_train = y[:n_train]
    X_val = X[n_train:n_train+n_val]
    y_val = y[n_train:n_train+n_val]
    X_test = X[n_train+n_val:]
    y_test = y[n_train+n_val:]

    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def main():
    """Main training function"""
    print("""
    ========================================================
    |         ProTrendEA - ML Model Training               |
    |                                                      |
    |  Ce script entraine les modeles ML sur les donnees   |
    |  historiques de MT5.                                 |
    ========================================================
    """)

    # Paths
    data_path = os.path.join(ml_dir, 'data')
    models_path = os.path.join(ml_dir, 'saved_models')

    os.makedirs(data_path, exist_ok=True)
    os.makedirs(models_path, exist_ok=True)

    # Step 1: Collect data
    print("\n[1/4] Collecte des donnees historiques...")

    collector = DataCollector()

    # Check if valid data already exists
    data = {}
    if os.path.exists(data_path) and os.listdir(data_path):
        print("    Donnees existantes trouvees, verification...")
        data = collector.load_data(data_path)
        total_rows = sum(len(df) for df in data.values())
        if total_rows < 100:
            print(f"    Donnees insuffisantes ({total_rows} lignes), recollecte...")
            data = {}

    if not data:
        print("    Connexion a MT5 et collecte des donnees (5 ans)...")
        print("    Cela peut prendre plusieurs minutes...")
        if collector.connect():
            data = collector.collect_all_symbols(timeframe='H1', years_back=5)
            collector.save_data(data, data_path)
            collector.disconnect()
        else:
            print("    [WARNING] Impossible de se connecter a MT5.")
            print("    Generation de donnees de test...")

            # Generate dummy data for testing
            dummy_df = collector._generate_dummy_data(20000)
            dummy_df = collector.calculate_indicators(dummy_df)
            dummy_df = collector.create_labels(dummy_df)
            dummy_df['symbol'] = 'TEST'
            data = {'TEST': dummy_df}

    if not data:
        print("    [ERREUR] Aucune donnee disponible. Arret.")
        return

    print(f"    [OK] {sum(len(df) for df in data.values())} barres chargees")

    # Step 2: Prepare training data
    print("\n[2/4] Preparation des donnees d'entrainement...")

    X_train, y_train, X_val, y_val, X_test, y_test = prepare_training_data(data)

    print(f"    [OK] Donnees preparees: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test")

    # Step 3: Train models
    print("\n[3/4] Entrainement des modeles...")

    config_path = os.path.join(ml_dir, 'config', 'model_config.yaml')
    ensemble = EnsemblePredictor(config_path if os.path.exists(config_path) else None)

    metrics = ensemble.train_all(X_train, y_train, X_val, y_val)

    for model_name, model_metrics in metrics.items():
        print(f"    {model_name}: {model_metrics}")

    # Step 4: Save models
    print("\n[4/4] Sauvegarde des modeles...")

    ensemble.save_models(models_path)

    print(f"    [OK] Modeles sauvegardes dans {models_path}")

    # Evaluate on test set
    print("\n[Bonus] Evaluation sur donnees de test...")

    correct = 0
    total = 0

    for i in range(min(100, len(X_test))):
        # Simulate prediction
        features = X_test[i, -1, :]  # Last timestep features
        raw_features = dict(zip(FeatureEngine.RAW_FEATURES, features[:len(FeatureEngine.RAW_FEATURES)]))

        pred, conf, _ = ensemble.predict(raw_features, 'TEST')

        actual = ['SELL', 'HOLD', 'BUY'][y_test[i]]

        if pred == actual:
            correct += 1
        total += 1

    if total > 0:
        accuracy = correct / total
        print(f"    Accuracy sur test: {accuracy:.2%}")

    print("""
    ========================================================
    |              Entrainement termine!                   |
    |                                                      |
    |  Prochaines etapes:                                  |
    |  1. Lancez le serveur: python run_server.py          |
    |  2. Configurez MT5 pour utiliser le robot            |
    ========================================================
    """)


if __name__ == '__main__':
    main()
