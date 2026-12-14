
import pandas as pd
from sklearn.model_selection import train_test_split

print("PAYGUARD AI - DATA PREPROCESSING")

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset information
print("\nOriginal dataset:", X.shape)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining fraud distribution:")
print(y_train.value_counts())

print("\nTesting fraud distribution:")
print(y_test.value_counts())

print("\nDATA PREPROCESSING COMPLETE")
