# 🛡️ PayGuard AI
### Explainable AI-Powered Payment Fraud and Risk Detection System

PayGuard AI is a machine learning research prototype that analyses financial transactions, estimates fraud probability, assigns risk levels, and explains model predictions using SHAP.

## 🚀 Project Overview

Financial transaction fraud detection is challenging because fraudulent transactions are rare compared with legitimate transactions.

PayGuard AI explores how machine learning and explainable AI can help identify potentially suspicious transactions and support risk investigation.

## ✨ Key Features

- **Fraud Detection:** Machine learning models for transaction classification.
- **Risk Assessment:** LOW, MEDIUM and HIGH risk categorisation.
- **Explainable AI:** SHAP-based explanations for individual predictions.
- **Interactive Dashboard:** Streamlit-based user interface.
- **Batch Analysis:** Upload CSV files and analyse multiple transactions.
- **Analytics:** Visual summaries of risk levels and predictions.
- **Report Export:** Download transaction analysis results.

## 🧠 Machine Learning Models

The following algorithms were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Random Forest was selected as the final model based on the evaluated results.

## 📊 Final Model Evaluation

The selected Random Forest model was evaluated on a held-out test split.

| Metric | Result |
|---|---:|
| Precision | 85.42% |
| Recall | 82.83% |
| F1-score | 84.10% |
| PR-AUC | 85.56% |
| Decision threshold | 0.50 |

Test-set confusion matrix:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,849 | 14 |
| Actual Fraud | 17 | 82 |

These results apply to the evaluated dataset split and should not be interpreted as guaranteed real-world payment fraud performance.

## 📁 Project Structure

```text
payguard-AI/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── payguard_random_forest.pkl
│   └── best_threshold.pkl
│
├── notebooks/
│   ├── 01_data_exploration.py
│   ├── 02_fraud_analysis.py
│   ├── 03_data_preprocessing.py
│   ├── 04_baseline_model.py
│   ├── 06_random_forest.py
│   ├── 07_xgboost.py
│   ├── 08_model_comparison.py
│   ├── 09_threshold_analysis.py
│   ├── 10_shap_explainability.py
│   └── 11_model_evaluation.py
│
├── reports/
├── src/
│   └── risk_engine.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib and Seaborn
- Streamlit
- Joblib

## ⚙️ Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd payguard-AI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the required dataset in `data/raw/` and ensure the trained model files are present in `models/`.

Run the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## 📂 Dataset

This project uses the European Credit Card Fraud Detection dataset, which contains anonymised transaction features.

- The dataset contains 284,807 transactions.
- It includes 492 labelled fraudulent transactions.
- Features V1–V28 are anonymised PCA-transformed variables.
- The target column is `Class`.

The dataset is not actual Razorpay transaction data.

## 🔍 Explainable AI

SHAP (SHapley Additive exPlanations) is used to investigate how individual input features influence model predictions.

This helps make model behaviour more interpretable. However, anonymised PCA features do not reveal the real-world meaning of a particular transaction attribute.

## ⚠️ Limitations

- This is an academic research prototype.
- It is not integrated with Razorpay or any live payment gateway.
- The dataset is anonymised and does not represent actual Razorpay customer transactions.
- Risk categories are provisional probability bands, not calibrated business policies.
- Model performance on new real-world data may differ from the reported test results.

## 🎯 Future Improvements

- Evaluate using chronological and out-of-time validation.
- Explore real-world payment risk features.
- Improve model calibration and threshold selection.
- Add investigation workflows and richer explanations.
- Explore secure payment gateway integration.

## 👨‍💻 Project Status

Research prototype — developed for exploring machine learning-based fraud detection and explainable risk analysis. 