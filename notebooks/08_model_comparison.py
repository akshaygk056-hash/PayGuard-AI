
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

print("PAYGUARD AI - MODEL COMPARISON")

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Recreate the same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load saved models
logistic_model = joblib.load("models/logistic_regression.pkl")
scaler = joblib.load("models/scaler.pkl")
random_forest = joblib.load("models/random_forest.pkl")
xgboost_model = joblib.load("models/xgboost.pkl")

# Scale data for Logistic Regression
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": (logistic_model, X_test_scaled),
    "Random Forest": (random_forest, X_test),
    "XGBoost": (xgboost_model, X_test)
}

results = []

for name, (model, test_data) in models.items():

    y_pred = model.predict(test_data)
    y_prob = model.predict_proba(test_data)[:, 1]

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    pr_auc = average_precision_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc
    })

    print(f"\n{name}")
    print("Confusion Matrix:")
    print(cm)

# Create comparison table
comparison = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

# Save results
comparison.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nComparison saved to reports/model_comparison.csv")
print("\nMODEL COMPARISON COMPLETE!")
