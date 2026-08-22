import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from imblearn.over_sampling import SMOTE


RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/creditcard_clean.csv")

X = df.drop(columns=["Class"])
y = df["Class"]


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


# ============================================================
# PREPARE SMOTE DATA
# ============================================================

smote = SMOTE(random_state=RANDOM_STATE)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train,
)


# ============================================================
# DEFINE MODELS
# ============================================================

models = {
    "Logistic Regression": (
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        X_train,
        y_train,
    ),

    "Random Forest": (
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        X_train,
        y_train,
    ),

    "Random Forest + SMOTE": (
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        X_train_smote,
        y_train_smote,
    ),
}


# ============================================================
# MODEL COMPARISON
# ============================================================

print("=== MODEL COMPARISON ===")

results = []

for name, (model, train_X, train_y) in models.items():

    print(f"\nTraining: {name}")

    model.fit(train_X, train_y)

    y_prob = model.predict_proba(X_test)[:, 1]

    # Use threshold 0.40 for the SMOTE model.
    # For the other models, use their standard 0.50 threshold.
    threshold = 0.40 if name == "Random Forest + SMOTE" else 0.50

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob,
    )

    pr_auc = average_precision_score(
        y_test,
        y_prob,
    )

    false_positives = (
        ((y_test == 0) & (y_pred == 1))
        .sum()
    )

    false_negatives = (
        ((y_test == 1) & (y_pred == 0))
        .sum()
    )

    results.append(
        {
            "Model": name,
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "FP": false_positives,
            "FN": false_negatives,
        }
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

results_df = pd.DataFrame(results)

print("\n=== FINAL COMPARISON ===")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Threshold": "{:.2f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format,
            "PR-AUC": "{:.4f}".format,
        },
    )
)


# ============================================================
# BEST MODEL BY F1
# ============================================================

best_model = results_df.loc[
    results_df["F1"].idxmax()
]

print("\n=== BEST MODEL BY F1 ===")

print("Model:", best_model["Model"])
print("Threshold:", best_model["Threshold"])
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1:", round(best_model["F1"], 4))
print("ROC-AUC:", round(best_model["ROC-AUC"], 4))
print("PR-AUC:", round(best_model["PR-AUC"], 4))
print("False Positives:", best_model["FP"])
print("False Negatives:", best_model["FN"])
