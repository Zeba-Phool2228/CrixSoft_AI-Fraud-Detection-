import pandas as pd

from predict import FraudDetector


DATA_PATH = "data/creditcard_clean.csv"

SAMPLE_SIZE = 100


print("=== BATCH INFERENCE TEST ===")

df = pd.read_csv(DATA_PATH)

detector = FraudDetector()


# ============================================================
# SELECT TRANSACTIONS
# ============================================================

legitimate = (
    df[df["Class"] == 0]
    .sample(
        n=SAMPLE_SIZE,
        random_state=42,
    )
)

fraudulent = (
    df[df["Class"] == 1]
    .sample(
        n=SAMPLE_SIZE,
        random_state=42,
    )
)


test_data = pd.concat(
    [
        legitimate,
        fraudulent,
    ]
).reset_index(drop=True)


X_test = test_data.drop(columns=["Class"])
y_test = test_data["Class"]


# ============================================================
# RUN INFERENCE
# ============================================================

results = detector.predict(X_test)

predictions = [
    result["prediction"]
    for result in results
]

probabilities = [
    result["fraud_probability"]
    for result in results
]


# ============================================================
# EVALUATION
# ============================================================

result_df = pd.DataFrame(
    {
        "Actual": y_test.values,
        "Prediction": predictions,
        "Fraud_Probability": probabilities,
    }
)


correct = (
    result_df["Actual"]
    == result_df["Prediction"]
)

accuracy = correct.mean()


print("\n=== BATCH RESULTS ===")

print("Total transactions:", len(result_df))
print("Correct predictions:", correct.sum())
print("Incorrect predictions:", (~correct).sum())
print("Accuracy:", f"{accuracy:.4f}")


# ============================================================
# CLASS-WISE RESULTS
# ============================================================

print("\n=== LEGITIMATE TRANSACTIONS ===")

legitimate_results = result_df[
    result_df["Actual"] == 0
]

legitimate_correct = (
    legitimate_results["Prediction"] == 0
).sum()

print("Total:", len(legitimate_results))
print("Correct:", legitimate_correct)
print(
    "Accuracy:",
    f"{legitimate_correct / len(legitimate_results):.4f}"
)


print("\n=== FRAUDULENT TRANSACTIONS ===")

fraud_results = result_df[
    result_df["Actual"] == 1
]

fraud_correct = (
    fraud_results["Prediction"] == 1
).sum()

print("Total:", len(fraud_results))
print("Correct:", fraud_correct)
print(
    "Recall:",
    f"{fraud_correct / len(fraud_results):.4f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n=== CONFUSION MATRIX ===")

confusion = pd.crosstab(
    result_df["Actual"],
    result_df["Prediction"],
)

print(confusion)


# ============================================================
# PROBABILITY SUMMARY
# ============================================================

print("\n=== PROBABILITY SUMMARY ===")

print(
    "Average legitimate fraud probability:",
    f"{legitimate_results['Fraud_Probability'].mean():.4f}"
)

print(
    "Average fraudulent fraud probability:",
    f"{fraud_results['Fraud_Probability'].mean():.4f}"
)


print("\n=== BATCH INFERENCE TEST COMPLETE ===")
