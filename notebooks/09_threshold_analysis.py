
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

print("PAYGUARD AI - THRESHOLD ANALYSIS")

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# First split: 60% training, 40% remaining
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# Second split: 20% validation, 20% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("\nDataset split:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# Train Random Forest on training data
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)

# Get fraud probabilities on validation data
val_prob = model.predict_proba(X_val)[:, 1]

# Evaluate different thresholds on validation data
thresholds = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]

results = []

print("\nVALIDATION THRESHOLD RESULTS")

for threshold in thresholds:

    val_pred = (val_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, val_pred, zero_division=0
    )

    recall = recall_score(
        y_val, val_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, val_pred, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

comparison = pd.DataFrame(results)

print(comparison.round(4).to_string(index=False))

# Select threshold with highest validation F1
best_index = comparison["F1 Score"].idxmax()
best_threshold = comparison.loc[best_index, "Threshold"]

print("\nBest validation threshold:", best_threshold)

# Evaluate the selected threshold ONCE on test data
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL TEST RESULTS")
print("Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Recall:", recall_score(y_test, test_pred, zero_division=0))
print("F1 Score:", f1_score(y_test, test_pred, zero_division=0))
print("PR-AUC:", average_precision_score(y_test, test_prob))

# Save model and selected threshold
joblib.dump(model, "models/payguard_random_forest.pkl")
joblib.dump(best_threshold, "models/best_threshold.pkl")

comparison.to_csv(
    "reports/threshold_analysis.csv",
    index=False
)

print("\nThreshold analysis completed!")
print("Model and threshold saved successfully!")
