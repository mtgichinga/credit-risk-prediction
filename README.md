# Credit Risk Prediction Using Machine Learning

## Project Overview

This project uses machine learning to predict loan default risk based on borrower financial and demographic information. The goal is to help lenders identify high-risk borrowers and support better credit risk decision-making.

The dataset contains over 255,000 loan records with features such as income, loan amount, credit score, interest rate, employment history, debt-to-income ratio, education level, marital status, and loan purpose.

## Business Problem

Loan defaults create financial risk for lenders. A predictive model can help identify borrowers who are more likely to default, allowing lenders to apply additional review, request more documentation, or adjust loan terms before approval.

## Tools Used

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- Jupyter Notebook

## Methods

- Data cleaning and exploration
- Feature-target separation
- Train-test split with stratification
- One-hot encoding for categorical variables
- Feature scaling for numerical variables
- Logistic Regression modeling
- Random Forest modeling
- Classification threshold tuning
- Model evaluation using precision, recall, F1-score, confusion matrix, and ROC-AUC
- Feature importance analysis

## Model Performance

The final Random Forest model achieved:

- Accuracy: 82%
- ROC-AUC Score: 0.74
- Default Precision: 0.31
- Default Recall: 0.41
- Default F1-score: 0.35

The classification threshold was adjusted from 0.50 to 0.20 to improve the model's ability to identify actual default cases.

## Key Findings

The dataset was imbalanced, with significantly more non-default cases than default cases. The original model had high accuracy but very low recall for the default class.

After threshold tuning, the model improved default recall to 41%, making it more useful for credit risk screening.

The most important features in predicting default risk were:

- Age
- Interest Rate
- Income
- Loan Amount
- Months Employed
- Credit Score
- Debt-to-Income Ratio
- Loan Term

## Business Recommendations

The model can be used as an early risk screening tool to flag borrowers who may need additional review. It should not be used as the only basis for loan approval or rejection.

Borrowers predicted as high risk should receive additional review, income verification, or closer credit history analysis.

Future improvements could include hyperparameter tuning, testing XGBoost, adding SHAP explainability, and evaluating model fairness.

## Project Files

- `credit_risk_prediction.ipynb`: Main Jupyter Notebook
- `Loan_default.csv`: Dataset
- `README.md`: Project documentation