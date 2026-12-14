import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report, average_precision_score

print("PAYGUARD AI - FULL DATASET EVALUATION")

df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop(columns=["Class"])
y_true = df["Class"]

model = joblib.load("models/payguard_random_forest.pkl")
threshold = joblib.load("models/best_threshold.pkl")

y_prob = model.predict_proba(X)[:, 1]
y_pred = (y_prob >= threshold).astype(int)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_true, y_pred, zero_division=0))

print("\nPR-AUC")
print(average_precision_score(y_true, y_prob))

print("\nEVALUATION COMPLETE")