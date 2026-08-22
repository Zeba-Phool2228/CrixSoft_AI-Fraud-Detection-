from flask import Flask, jsonify, request
from flask_cors import CORS

from predict import FraudDetector
import database


app = Flask(__name__)
CORS(app)

detector = FraudDetector()
database.init_db()


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "success",
            "message": "AI Fraud Detection API is running.",
            "model_loaded": True,
            "threshold": detector.threshold,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict_transaction():
    try:
        transaction = request.get_json()

        if not transaction:
            return jsonify(
                {
                    "status": "error",
                    "message": "Transaction data is required.",
                }
            ), 400

        result = detector.predict(transaction)[0]

        saved_record = database.save_prediction(
            amount=float(transaction.get("Amount", 0)),
            time_offset=float(transaction.get("Time", 0)),
            prediction=result["prediction"],
            label=result["label"],
            fraud_probability=result["fraud_probability"],
        )

        return jsonify(
            {
                "status": "success",
                "prediction": result["prediction"],
                "label": result["label"],
                "fraud_probability": result["fraud_probability"],
                "record": saved_record,
            }
        )

    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": str(error),
            }
        ), 400


@app.route("/api/history", methods=["GET"])
def get_history():
    try:
        records = database.get_all_predictions()
        return jsonify(
            {
                "status": "success",
                "records": records,
            }
        )
    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": str(error),
            }
        ), 500


if __name__ == "__main__":
    print("=== AI FRAUD DETECTION API ===")
    print("Starting Flask server...")
    print("Health endpoint: http://127.0.0.1:5000/api/health")
    print("Prediction endpoint: http://127.0.0.1:5000/api/predict")
    print("History endpoint: http://127.0.0.1:5000/api/history")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
    )