import json
from pathlib import Path

import joblib
import pandas as pd


MODEL_PATH = Path("models/fraud_random_forest_smote.joblib")
SCALER_PATH = Path("models/fraud_scaler.joblib")
CONFIG_PATH = Path("models/fraud_config.json")


class FraudDetector:

    def __init__(
        self,
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH,
        config_path=CONFIG_PATH,
    ):

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = json.load(file)

        self.threshold = self.config["threshold"]
        self.feature_columns = self.config["feature_columns"]
        self.scaled_columns = self.config["scaled_columns"]

    def predict(self, transaction):

        if isinstance(transaction, dict):
            transaction = pd.DataFrame([transaction])

        elif isinstance(transaction, pd.Series):
            transaction = transaction.to_frame().T

        elif not isinstance(transaction, pd.DataFrame):
            raise TypeError(
                "Transaction must be a dictionary, pandas Series, "
                "or pandas DataFrame."
            )

        missing_columns = [
            column
            for column in self.feature_columns
            if column not in transaction.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required features: {missing_columns}"
            )

        transaction = transaction[
            self.feature_columns
        ].copy()

        transaction[self.scaled_columns] = (
            self.scaler.transform(
                transaction[self.scaled_columns]
            )
        )

        probability = self.model.predict_proba(
            transaction
        )[:, 1]

        prediction = (
            probability >= self.threshold
        ).astype(int)

        results = []

        for fraud_probability, predicted_class in zip(
            probability,
            prediction,
        ):

            results.append(
                {
                    "fraud_probability": float(
                        fraud_probability
                    ),
                    "prediction": int(
                        predicted_class
                    ),
                    "label": (
                        "Fraudulent Transaction"
                        if predicted_class == 1
                        else "Legitimate Transaction"
                    ),
                }
            )

        return results


if __name__ == "__main__":

    print("=== FRAUD DETECTION PIPELINE ===")

    detector = FraudDetector()

    print("Model loaded successfully.")
    print("Threshold:", detector.threshold)
    print("Features:", len(detector.feature_columns))

    print("\nInference pipeline is ready.")
