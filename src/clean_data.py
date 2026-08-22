import pandas as pd

INPUT_PATH = "data/creditcard.csv"
OUTPUT_PATH = "data/creditcard_clean.csv"

df = pd.read_csv(INPUT_PATH)

print("Original shape:", df.shape)

df_clean = df.drop_duplicates().reset_index(drop=True)

print("Clean shape:", df_clean.shape)
print("Removed rows:", len(df) - len(df_clean))

print("\nClass distribution after duplicate removal:")
print(df_clean["Class"].value_counts())

print("\nClass percentages:")
print(df_clean["Class"].value_counts(normalize=True) * 100)

df_clean.to_csv(OUTPUT_PATH, index=False)

print("\nClean dataset saved to:", OUTPUT_PATH)
