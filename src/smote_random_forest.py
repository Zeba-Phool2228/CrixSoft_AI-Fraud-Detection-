import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42
TEST_SIZE = 0.20

df = pd.read_csv("data/creditcard_clean.csv")

X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("=== BEFORE SMOTE ===")
print(y_train.value_counts())

# Scale Time and Amount using training data only.
scaler = StandardScaler()

X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Apply SMOTE ONLY to training data.
smote = SMOTE(
    random_state=RANDOM_STATE
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("\n=== AFTER SMOTE ===")
print(y_train_smote.value_counts())

print("\nOriginal training samples:", len(X_train))
print("SMOTE training samples:", len(X_train_smote))

print("\n=== RANDOM FOREST + SMOTE ===")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X_train_smote, y_train_smote)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, digits=4))

print("=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

print("\n=== ROC-AUC ===")
print(f"{roc_auc_score(y_test, y_prob):.4f}")

print("\n=== PR-AUC (Average Precision) ===")
print(f"{average_precision_score(y_test, y_prob):.4f}")
