import json
from pathlib import Path

import joblib
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
TEST_SIZE = 0.20
THRESHOLD = 0.40

DATA_PATH = "data/creditcard_clean.csv"
MODEL_DIR = Path("models")

MODEL_PATH = MODEL_DIR / "fraud_random_forest_smote.joblib"
SCALER_PATH = MODEL_DIR / "fraud_scaler.joblib"
CONFIG_PATH = MODEL_DIR / "fraud_config.json"


# ============================================================
# LOAD DATA
# ============================================================

print("=== FINAL MODEL TRAINING ===")

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

print("Dataset shape:", df.shape)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# SCALE TIME AND AMOUNT
# ============================================================

scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

print("Scaling completed.")


# ============================================================
# APPLY SMOTE ONLY TO TRAINING DATA
# ============================================================

print("\n=== SMOTE ===")

print("Before SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=RANDOM_STATE)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train,
)

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())


# ============================================================
# TRAIN FINAL RANDOM FOREST
# ============================================================

print("\n=== RANDOM FOREST ===")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(
    X_train_smote,
    y_train_smote,
)

print("Model training completed.")


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)


# ============================================================
# SAVE CONFIGURATION
# ============================================================

config = {
    "threshold": THRESHOLD,
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "model": "RandomForestClassifier",
    "n_estimators": 100,
    "sampling": "SMOTE",
    "scaled_columns": ["Time", "Amount"],
    "feature_columns": list(X.columns),
}

with open(CONFIG_PATH, "w", encoding="utf-8") as file:
    json.dump(config, file, indent=4)


# ============================================================
# VERIFY FILES
# ============================================================

print("\n=== SAVED ARTIFACTS ===")

print("Model:", MODEL_PATH)
print("Scaler:", SCALER_PATH)
print("Config:", CONFIG_PATH)

print("\nFinal threshold:", THRESHOLD)
print("\nFinal model training completed successfully.")
