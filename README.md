# Telco Customer Churn Prediction

End-to-end machine learning project that predicts whether a telecom customer will churn (leave the company).

**Module 3 ML Project: PSEB / TechDestination Bootcamp**

## Problem
Customer churn is costly. The goal is to identify customers likely to leave so the company can act early (discounts, contract offers, support).

- **Task:** Binary classification (Churn = Yes / No)
- **Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 features
- **Challenge:** Imbalanced target (about 27% churn), so F1 and ROC-AUC are used along with accuracy

## Pipeline
1. **Data cleaning:** fixed `TotalCharges` (text to numeric), dropped `customerID`
2. **EDA:** churn vs tenure, charges, contract, internet service, payment method
3. **Missing values:** median imputation (numeric), most-frequent imputation (categorical)
4. **Encoding and scaling:** One-Hot Encoding + StandardScaler inside a `ColumnTransformer`
5. **Cross-validation:** 5-fold Stratified CV on Logistic Regression, Random Forest, Gradient Boosting
6. **Tuning:** `GridSearchCV` on the best-performing model
7. **Final evaluation:** held-out test set (accuracy, F1, ROC-AUC, confusion matrix, ROC curve)
8. **Interpretation:** feature importance from model coefficients

All preprocessing lives inside a scikit-learn `Pipeline`, so there is no data leakage during cross-validation.

## Results
Fill in after running the notebook on the real dataset.

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Logistic Regression | - | - | - |
| Random Forest | - | - | - |
| Gradient Boosting | - | - | - |

**Final tuned model (test set):** Accuracy - | F1 - | ROC-AUC -

## How to Run
```bash
git clone https://github.com/<your-username>/telco-churn-prediction.git
cd telco-churn-prediction
pip install -r requirements.txt
```
1. Download the CSV from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
2. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the project folder
3. Open `Telco_Churn_ML_Project.ipynb` and run all cells (Jupyter, VS Code, or Google Colab)

## Project Structure
```
telco-churn-prediction/
├── Telco_Churn_ML_Project.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```
The dataset is not included. Please download it from Kaggle.

## Tech Stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn

## Author
**Ahmar**: AI Engineer
