import pandas as pd

from predict import FraudDetector


DATA_PATH = "data/creditcard_clean.csv"


print("=== INFERENCE TEST ===")

df = pd.read_csv(DATA_PATH)

detector = FraudDetector()


# ============================================================
# SELECT REAL TRANSACTIONS
# ============================================================

legitimate = df[df["Class"] == 0].iloc[0]
fraudulent = df[df["Class"] == 1].iloc[0]


# Remove target column before prediction.
legitimate_features = legitimate.drop("Class")
fraudulent_features = fraudulent.drop("Class")


# ============================================================
# LEGITIMATE TRANSACTION
# ============================================================

print("\n=== LEGITIMATE TRANSACTION ===")

legitimate_result = detector.predict(
    legitimate_features
)[0]

print("Actual Class: 0")
print("Prediction:", legitimate_result["prediction"])
print("Label:", legitimate_result["label"])
print(
    "Fraud Probability:",
    f"{legitimate_result['fraud_probability']:.4f}"
)


# ============================================================
# FRAUDULENT TRANSACTION
# ============================================================

print("\n=== FRAUDULENT TRANSACTION ===")

fraudulent_result = detector.predict(
    fraudulent_features
)[0]

print("Actual Class: 1")
print("Prediction:", fraudulent_result["prediction"])
print("Label:", fraudulent_result["label"])
print(
    "Fraud Probability:",
    f"{fraudulent_result['fraud_probability']:.4f}"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n=== INFERENCE TEST COMPLETE ===")

print(
    "Legitimate transaction correctly classified:",
    legitimate_result["prediction"] == 0
)

print(
    "Fraudulent transaction correctly classified:",
    fraudulent_result["prediction"] == 1
)
