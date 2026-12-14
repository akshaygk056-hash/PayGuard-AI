
import joblib
import pandas as pd

# Load trained model and selected threshold
MODEL_PATH = "models/payguard_random_forest.pkl"
THRESHOLD_PATH = "models/best_threshold.pkl"

model = joblib.load(MODEL_PATH)
best_threshold = joblib.load(THRESHOLD_PATH)


def predict_transaction(transaction_data):

    # Convert input into DataFrame
    transaction_df = pd.DataFrame(
        [transaction_data]
    )

    # Predict fraud probability
    fraud_probability = model.predict_proba(
        transaction_df
    )[0][1]

    # Apply selected threshold
    prediction = int(
        fraud_probability >= best_threshold
    )

    # Assign risk category
    if fraud_probability < 0.10:
        risk_level = "LOW"
    elif fraud_probability < 0.30:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "fraud_probability": round(
            float(fraud_probability) * 100, 2
        ),
        "prediction": prediction,
        "risk_level": risk_level,
        "threshold": float(best_threshold)
    }
