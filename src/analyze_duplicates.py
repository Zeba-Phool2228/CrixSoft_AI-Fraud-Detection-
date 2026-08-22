import pandas as pd

df = pd.read_csv("data/creditcard.csv")

print("=== DUPLICATE ANALYSIS ===")

duplicate_mask = df.duplicated(keep=False)
duplicates = df[duplicate_mask]

print("Rows belonging to duplicate groups:", len(duplicates))
print("Duplicate groups:", df.duplicated().sum())

print("\nClass distribution among duplicate rows:")
print(duplicates["Class"].value_counts())

print("\nClass distribution among unique rows:")
unique_rows = df[~duplicate_mask]
print(unique_rows["Class"].value_counts())

print("\nDuplicate transaction groups with conflicting labels:")

feature_columns = [col for col in df.columns if col != "Class"]

label_counts = (
    duplicates
    .groupby(feature_columns, dropna=False)["Class"]
    .nunique()
)

conflicting_groups = (label_counts > 1).sum()

print("Conflicting duplicate groups:", conflicting_groups)
