import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

INPUT_PATH = "data/creditcard_clean.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20

df = pd.read_csv(INPUT_PATH)

print("=== DATA PREPARATION ===")
print("Dataset shape:", df.shape)

X = df.drop(columns=["Class"])
y = df["Class"]

print("\nOriginal class distribution:")
print(y.value_counts())

print("\nOriginal class percentages:")
print(y.value_counts(normalize=True) * 100)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\n=== SPLIT RESULTS ===")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nTraining fraud percentage:", y_train.mean() * 100)
print("Testing fraud percentage:", y_test.mean() * 100)

print("\n=== SCALING ===")

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[["Time", "Amount"]] = scaler.fit_transform(
    X_train[["Time", "Amount"]]
)

X_test_scaled[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

print("Time and Amount scaling completed.")
print("Scaler fitted ONLY on training data.")

print("\nPreparation completed successfully.")
