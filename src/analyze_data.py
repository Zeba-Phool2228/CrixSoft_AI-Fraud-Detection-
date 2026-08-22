import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print("=== DATASET INFO ===")
print("Shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nClass distribution:")
print(df["Class"].value_counts())

print("\nClass percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

print("\nAmount statistics:")
print(df["Amount"].describe())
