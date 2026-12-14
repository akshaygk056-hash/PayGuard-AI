
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

print("PAYGUARD AI - SHAP EXPLAINABILITY")

# Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Recreate the 60/20/20 training split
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

# Load our trained Random Forest
model = joblib.load("models/payguard_random_forest.pkl")

# Use a small sample to reduce memory usage
X_sample = X_test.sample(
    n=200,
    random_state=42
)

print("\nCalculating SHAP values...")

# Explain tree model predictions
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

# Handle SHAP output format
if isinstance(shap_values, list):
    fraud_shap_values = shap_values[1]
elif shap_values.ndim == 3:
    fraud_shap_values = shap_values[:, :, 1]
else:
    fraud_shap_values = shap_values

# Global feature importance plot
plt.figure()
shap.summary_plot(
    fraud_shap_values,
    X_sample,
    show=False,
    max_display=15
)

plt.tight_layout()
plt.savefig(
    "reports/shap_feature_importance.png",
    bbox_inches="tight"
)
plt.close()

print("\nSHAP feature importance saved!")

# Explain one individual transaction

# Explain one individual transaction
print("\nGenerating individual explanation...")

base_value = explainer.expected_value

if hasattr(base_value, "__len__"):
    base_value = base_value[1]

individual_explanation = shap.Explanation(
    values=fraud_shap_values[0],
    base_values=float(base_value),
    data=X_sample.iloc[0].values,
    feature_names=X_sample.columns.tolist()
)

plt.figure()

shap.plots.waterfall(
    individual_explanation,
    max_display=15,
    show=False
)

plt.savefig(
    "reports/shap_individual_explanation.png",
    bbox_inches="tight"
)

plt.close()

print("\nIndividual SHAP explanation saved!")
print("\nSHAP EXPLAINABILITY COMPLETE!")
