# PayGuard AI
### Explainable AI-Powered Payment Fraud and Risk Detection System

PayGuard AI is a machine learning-based fraud detection research prototype designed to identify potentially fraudulent financial transactions, estimate fraud probability, classify transaction risk and explain model predictions using SHAP.

The project demonstrates how machine learning and explainable AI can support payment risk monitoring.

**Project Status:** Research Prototype  
**Selected Model:** Random Forest  
**Dashboard:** Streamlit  
**Explainability:** SHAP

---

## 1. Problem Statement

Digital payment systems face the challenge of identifying fraudulent transactions among a large volume of legitimate transactions.

Traditional rule-based systems may struggle to identify complex transaction patterns.

PayGuard AI explores a machine learning-based approach to detect suspicious transactions and provide explainable risk predictions.

## 2. Project Overview

The system uses an anonymised European Credit Card Fraud Detection dataset to train and evaluate machine learning models.

It provides:

- Fraud probability estimation.
- Transaction risk classification.
- Batch transaction analysis.
- Model performance evaluation.
- Individual prediction explanations using SHAP.
- Interactive fraud analytics dashboard.

**Important:** This project uses a public anonymised credit card dataset. It is not trained on Razorpay transaction logs and is not connected to live Razorpay payment systems.

## 3. Key Features

- Machine learning-based fraud detection.
- Random Forest-based risk prediction.
- Fraud probability estimation.
- LOW, MEDIUM and HIGH risk classification.
- SHAP-based model explainability.
- CSV-based batch transaction analysis.
- Interactive Streamlit dashboard.
- Downloadable prediction results.
- Risk analytics and high-risk transaction monitoring.

## 4. Machine Learning Models

Three machine learning algorithms were implemented and evaluated:

1. Logistic Regression – Baseline model.
2. Random Forest – Ensemble learning model.
3. XGBoost – Gradient boosting model.

Random Forest was selected based on the model comparison results and subsequently evaluated using a separate train-validation-test workflow.

## 5. Final Model Evaluation

**Selected Model:** Random Forest

**Test Dataset Size:** 56,962 transactions

**Selected Classification Threshold:** 0.50

| Evaluation Metric | Result |
|---|---:|
| Precision | 85.42% |
| Recall | 82.83% |
| F1-Score | 84.10% |
| PR-AUC | 85.56% |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,849 | 14 |
| Actual Fraud | 17 | 82 |

The model correctly identified 82 of the 99 actual fraud cases in the test set.

These results are based on a stratified random holdout split, not a chronological evaluation. Further temporal validation is required before real-world deployment.

## 6. Dashboard Screenshots

### Overview Dashboard

![PayGuard AI Overview](screenshots/overview.png)

### Transaction Analysis and Explainability

![Transaction Analysis](screenshots/transaction-analysis.png)

### Risk Analytics Dashboard

![Risk Analytics](screenshots/risk-analytics.png)

## 7. Project Architecture

The system follows this workflow:

**Transaction Dataset → Data Preprocessing → Model Training → Fraud Probability Prediction → Risk Classification → SHAP Explainability → Streamlit Dashboard**

### Architecture Components

1. **Data Input:** Anonymised transaction dataset.
2. **Preprocessing:** Data preparation and stratified dataset splitting.
3. **Model Training:** Logistic Regression, Random Forest and XGBoost.
4. **Risk Prediction:** Trained Random Forest model estimates fraud probability.
5. **Risk Classification:** Predictions are categorised into LOW, MEDIUM and HIGH risk bands.
6. **Explainability:** SHAP provides feature contribution explanations.
7. **Dashboard:** Streamlit presents predictions, metrics and analytics.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## 9. Project Structure

```text
PayGuard-AI/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── best_threshold.pkl
│   └── payguard_random_forest.pkl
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
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── final_evaluation_metrics.csv
│   └── model_comparison.csv
│
├── screenshots/
│   ├── overview.png
│   ├── transaction-analysis.png
│   └── risk-analytics.png
│
├── src/
│   └── risk_engine.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/akshaygk056-hash/PayGuard-AI.git
cd PayGuard-AI
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the Dataset

Download the European Credit Card Fraud Detection dataset from Kaggle.

Place the downloaded `creditcard.csv` file inside:

```text
data/raw/creditcard.csv
```

The dataset is not included in this GitHub repository.

### Step 5: Run the Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open the local URL displayed in your terminal.

## 11. Dataset Information

**Dataset:** European Credit Card Fraud Detection

**Source:** Kaggle

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Total features: 30 input features and 1 target label.

The dataset contains anonymised PCA-transformed features V1–V28, along with Time and Amount.

The original dataset is excluded from this repository because of its size.

## 12. Explainable AI

PayGuard AI integrates SHAP (SHapley Additive exPlanations) to interpret model predictions.

SHAP is used to:

- Analyse feature contributions.
- Explain individual transaction predictions.
- Understand how input features influence fraud probability.

Since the dataset features V1–V28 are anonymised, their semantic real-world meanings cannot be directly interpreted.

## 13. Limitations

- Uses a public anonymised credit card dataset rather than Razorpay payment data.
- Does not process live payment transactions.
- Risk bands are provisional and not calibrated business policies.
- Dataset features V1–V28 do not have directly interpretable business meanings.
- Evaluation uses a stratified random split rather than chronological validation.
- Further testing is required before production deployment.

## 14. Future Improvements

- Evaluate using time-based validation.
- Explore additional fraud detection algorithms.
- Improve model calibration and risk thresholds.
- Integrate payment-specific transaction features.
- Investigate real-time transaction monitoring.
- Explore deployment-ready APIs and scalable infrastructure.

## 15. Project Author

**Akshay G K**

GitHub: https://github.com/akshaygk056-hash

---

*PayGuard AI is an academic and research prototype exploring explainable machine learning for financial fraud detection.*