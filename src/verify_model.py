import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


DATA_PATH = "data/creditcard_clean.csv"

MODEL_PATH = Path("models/fraud_random_forest_smote.joblib")
SCALER_PATH = Path("models/fraud_scaler.joblib")
CONFIG_PATH = Path("models/fraud_config.json")


# ============================================================
# LOAD SAVED ARTIFACTS
# ============================================================

print("=== SAVED MODEL VERIFICATION ===")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

print("Model loaded successfully.")
print("Scaler loaded successfully.")
print("Configuration loaded successfully.")


# ============================================================
# DISPLAY CONFIGURATION
# ============================================================

print("\n=== CONFIGURATION ===")

print("Threshold:", config["threshold"])
print("Model:", config["model"])
print("Estimators:", config["n_estimators"])
print("Sampling:", config["sampling"])
print("Scaled columns:", config["scaled_columns"])

feature_columns = config["feature_columns"]

print("Number of features:", len(feature_columns))


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Class"])
y = df["Class"]

print("\nDataset shape:", df.shape)


# ============================================================
# VERIFY FEATURE ORDER
# ============================================================

print("\n=== FEATURE VERIFICATION ===")

if list(X.columns) == feature_columns:
    print("Feature order: OK")
else:
    print("Feature order: MISMATCH")
    raise ValueError("Feature columns do not match saved configuration.")


# ============================================================
# CREATE TEST SET
# ============================================================

from sklearn.model_selection import train_test_split

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)


# ============================================================
# SCALE TEST DATA
# ============================================================

X_test = X_test.copy()

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# ============================================================
# PREDICTIONS
# ============================================================

y_prob = model.predict_proba(X_test)[:, 1]

threshold = config["threshold"]

y_pred = (y_prob >= threshold).astype(int)


# ============================================================
# EVALUATION
# ============================================================

print("\n=== TEST RESULTS ===")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        digits=4,
    )
)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC:")
print(f"{roc_auc_score(y_test, y_prob):.4f}")

print("\nPR-AUC:")
print(f"{average_precision_score(y_test, y_prob):.4f}")


# ============================================================
# FINAL STATUS
# ============================================================

print("\n=== VERIFICATION COMPLETE ===")
print("Saved model is working correctly.")
