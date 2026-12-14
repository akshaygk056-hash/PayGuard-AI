
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

print("PAYGUARD AI - FINAL MODEL EVALUATION")

# 1. Load original dataset
df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# 2. Recreate the exact 60/20/20 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("\nTest dataset size:", len(X_test))
print("Actual fraud cases:", int(y_test.sum()))

# 3. Load the already trained model and threshold
model = joblib.load("models/payguard_random_forest.pkl")
threshold = float(joblib.load("models/best_threshold.pkl"))

# 4. Predict on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_probabilities >= threshold
).astype(int)

# 5. Calculate evaluation metrics
precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, test_probabilities
)

cm = confusion_matrix(y_test, test_predictions)

print("\nFINAL TEST METRICS")
print("--------------------------")
print(f"Selected threshold: {threshold:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")
report = classification_report(
    y_test,
    test_predictions,
    target_names=["Legitimate", "Fraud"],
    zero_division=0
)
print(report)

# 6. Save numerical metrics
metrics = pd.DataFrame({
    "Metric": [
        "Threshold",
        "Precision",
        "Recall",
        "F1-score",
        "PR-AUC"
    ],
    "Value": [
        threshold,
        precision,
        recall,
        f1,
        pr_auc
    ]
})

metrics.to_csv(
    "reports/final_evaluation_metrics.csv",
    index=False
)

# 7. Save classification report
with open(
    "reports/classification_report.txt",
    "w"
) as file:
    file.write(report)

# 8. Save confusion matrix image
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
)

display.plot(values_format="d")
plt.title("PayGuard AI - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nEvaluation completed successfully!")
print("Reports saved in the reports folder.")
