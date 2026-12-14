print("PAYGUARD AI - DATA EXPLORATION")

import pandas as pd

# Load transaction dataset
df = pd.read_csv("data/raw/creditcard.csv")

print("\nDataset loaded successfully!")
print("\nFirst 5 transactions:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nFraud distribution:")
print(df["Class"].value_counts())

print("\nDATA EXPLORATION COMPLETE")