"""
Script pour ré-entraîner et sauvegarder le modèle XGBoost
Approche simplifiée basée sur train_professional.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Add ML directory to path
ml_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ml_dir)

print("=" * 60)
print("   RÉPARATION DU MODÈLE XGBOOST")
print("=" * 60)

# Check XGBoost availability
try:
    import xgboost as xgb
    print("[OK] XGBoost disponible")
except ImportError:
    print("[ERREUR] XGBoost non installé!")
    print("Installez avec: pip install xgboost")
    sys.exit(1)

from training.data_collector import DataCollector
from training.professional_labeling import ProfessionalLabeler
from features.feature_engine import FeatureEngine

# Paths
data_path = os.path.join(ml_dir, 'data')
models_path = os.path.join(ml_dir, 'saved_models', 'xgboost')
os.makedirs(models_path, exist_ok=True)

print(f"\n[1/4] Chargement des données...")
collector = DataCollector()
data = collector.load_data(data_path)

if not data:
    print("[ERREUR] Pas de données trouvées!")
    sys.exit(1)

total_rows = sum(len(df) for df in data.values())
print(f"   {total_rows} lignes chargées pour {len(data)} symboles")

print(f"\n[2/4] Préparation des features et labels...")
labeler = ProfessionalLabeler(min_rr_ratio=2.0, swing_lookback=20, fvg_threshold=0.5)
feature_engine = FeatureEngine()

# Get feature names
SMC_FEATURES = [
    'market_structure', 'ms_bullish', 'ms_bearish',
    'bullish_ob', 'bearish_ob', 'ob_strength',
    'bullish_ob_zone', 'bearish_ob_zone',
    'bullish_fvg', 'bearish_fvg', 'fvg_size',
    'liquidity_above', 'liquidity_below',
    'session_quality', 'trend_quality',
    'volatility_ratio', 'volatility_ok',
    'momentum_consistency', 'setup_quality'
]

base_features = feature_engine.RAW_FEATURES
all_feature_names = base_features + [f for f in SMC_FEATURES if f not in base_features]

all_features = []
all_labels = []

for symbol, df in data.items():
    print(f"   Processing {symbol}...")

    # Ensure columns
    if 'close' not in df.columns:
        df['close'] = df['price_close'] if 'price_close' in df.columns else df.iloc[:, 0]
    if 'high' not in df.columns:
        df['high'] = df['price_high'] if 'price_high' in df.columns else df['close']
    if 'low' not in df.columns:
        df['low'] = df['price_low'] if 'price_low' in df.columns else df['close']
    if 'open' not in df.columns:
        df['open'] = df['price_open'] if 'price_open' in df.columns else df['close']

    try:
        # Apply labeling
        labeled_df = labeler.create_professional_labels(df, forward_periods=10)

        # Skip if no label column
        if 'label' not in labeled_df.columns:
            print(f"      [SKIP] Pas de labels pour {symbol}")
            continue

        # Extract feature matrix manually (same approach as train_professional.py)
        feature_matrix = []
        labels = []

        for i in range(len(labeled_df)):
            row = labeled_df.iloc[i]

            # Get all features
            feature_vector = []
            for col in all_feature_names:
                if col in labeled_df.columns:
                    val = row[col]
                    # Handle NaN
                    if pd.isna(val):
                        val = 0.0
                    feature_vector.append(float(val))
                else:
                    feature_vector.append(0.0)

            feature_matrix.append(feature_vector)
            labels.append(int(row['label']))

        # Convert to arrays
        X_symbol = np.array(feature_matrix)
        y_symbol = np.array(labels)

        # Remove NaN
        X_symbol = np.nan_to_num(X_symbol, nan=0.0, posinf=0.0, neginf=0.0)

        all_features.append(X_symbol)
        all_labels.append(y_symbol)

        print(f"      {len(X_symbol)} samples, {X_symbol.shape[1]} features")

    except Exception as e:
        print(f"      [AVERTISSEMENT] Erreur pour {symbol}: {e}")
        import traceback
        traceback.print_exc()

if not all_features:
    print("[ERREUR] Pas assez de données après traitement!")
    sys.exit(1)

# Combine all data
X = np.vstack(all_features)
y = np.hstack(all_labels)

print(f"\n   Total: {len(X)} samples, {X.shape[1]} features")
print(f"   Distribution: SELL={sum(y==0)}, HOLD={sum(y==1)}, BUY={sum(y==2)}")

# Split data
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Train: {len(X_train)}, Validation: {len(X_val)}")

print(f"\n[3/4] Entraînement XGBoost...")

# Create DMatrix
dtrain = xgb.DMatrix(X_train, label=y_train)
dval = xgb.DMatrix(X_val, label=y_val)

# Parameters
params = {
    'max_depth': 6,
    'learning_rate': 0.01,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'objective': 'multi:softprob',
    'num_class': 3,
    'eval_metric': 'mlogloss',
    'verbosity': 1
}

# Train
print("   Training...")
model = xgb.train(
    params,
    dtrain,
    num_boost_round=500,
    evals=[(dtrain, 'train'), (dval, 'val')],
    early_stopping_rounds=50,
    verbose_eval=50
)

# Calculate accuracy
val_pred = model.predict(dval)
val_accuracy = np.mean(np.argmax(val_pred, axis=1) == y_val)
train_pred = model.predict(dtrain)
train_accuracy = np.mean(np.argmax(train_pred, axis=1) == y_train)

print(f"\n   Train accuracy: {train_accuracy*100:.2f}%")
print(f"   Validation accuracy: {val_accuracy*100:.2f}%")
print(f"   Best iteration: {model.best_iteration}")

print(f"\n[4/4] Sauvegarde du modèle...")

# Save model
model_path = os.path.join(models_path, 'xgboost_model.json')
model.save_model(model_path)
print(f"   [OK] Modèle sauvé: {model_path}")

# Save metadata
import json
meta_path = os.path.join(models_path, 'xgboost_meta.json')
metadata = {
    'config': params,
    'weight': 0.30,
    'recent_accuracy': float(val_accuracy),
    'train_accuracy': float(train_accuracy),
    'best_iteration': model.best_iteration,
    'n_features': X.shape[1],
    'feature_importance': model.get_score(importance_type='gain')
}
with open(meta_path, 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"   [OK] Métadonnées sauvées: {meta_path}")

print("\n" + "=" * 60)
print(f"   XGBOOST RÉPARÉ AVEC SUCCÈS!")
print(f"   Validation Accuracy: {val_accuracy*100:.2f}%")
print("=" * 60)
