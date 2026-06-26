# BANK_IQ

BANK_IQ is a machine learning project that provides advanced analytics and predictive modeling for credit risk and loan management. The project is divided into three main analytical components: Risk Segmentation, Loan Amount Estimation, and Loan Default Prediction.

## 📂 Project Structure

The repository contains three core Jupyter Notebooks, each focusing on a specific phase of the loan evaluation lifecycle:

### 1. Risk Segmentation (`01_Risk_Segmentation.ipynb`)
- **Objective**: Segment customers into distinct risk profiles to better understand the customer base.
- **Approach**: Uses **K-Means Clustering** to group customers based on their financial and personal attributes. Evaluates optimal clusters using the Elbow Method.
- **Outputs**: 
  - `kmeans.pkl`: The trained K-Means clustering model.
  - `risk_mapping.pkl`: A mapping of the identified risk clusters.

### 2. Loan Amount Estimation (`02_Loan_Amount_Estimation.ipynb`)
- **Objective**: Predict the optimal loan amount that can be granted to an applicant based on their features.
- **Approach**: Evaluates multiple regression algorithms to find the most accurate continuous predictor.
- **Models Evaluated**: Random Forest, XGBoost, Linear Regression, Ridge Regression, and Decision Tree.
- **Outputs**:
  - `loan_regressor.pkl`: The final trained regression model for predicting loan amounts.
  - `regression_model_comparison.csv`: A performance comparison of the evaluated regression models (MAE, RMSE, R2 Score).

### 3. Loan Default Prediction (`03_Loan_Default_Prediction.ipynb`)
- **Objective**: Classify whether a loan applicant is likely to default on their loan.
- **Approach**: Compares various classification models to accurately predict the risk of default.
- **Models Evaluated**: XGBoost, Random Forest, SVM, Decision Tree, and Logistic Regression.
- **Outputs**:
  - `default_classifier.pkl`: The best-performing classification model.
  - `classification_model_comparison.csv`: A performance comparison of the evaluated classification models (Accuracy, Precision, Recall, F1 Score, ROC AUC).

## 📊 Dataset

- **Dataset Used**: `credit_risk_dataset.csv`
- The dataset includes demographic, financial, and credit history data such as: `person_age`, `person_income`, `person_home_ownership`, `person_emp_length`, `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, and historical default records.

## 🚀 Getting Started

### Prerequisites

Make sure you have Python installed along with the required machine learning and data manipulation libraries. If you are using the provided virtual environment (`ven`), activate it first.

If you are setting it up from scratch, you can install the typical dependencies via:
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter joblib
```

### Running the Notebooks

1. Clone or download this repository.
2. Launch Jupyter Notebook or Jupyter Lab in your terminal:
   ```bash
   jupyter notebook
   ```
3. Open the notebooks in sequence and run the cells to reproduce the analysis, feature engineering, and model training steps:
   - `01_Risk_Segmentation.ipynb`
   - `02_Loan_Amount_Estimation.ipynb`
   - `03_Loan_Default_Prediction.ipynb`

## 📈 Model Evaluation Summaries

- **Classification (Default Prediction)**: Based on the `classification_model_comparison.csv`, tree-based ensemble models like XGBoost and Random Forest yield the highest Accuracy (~93.6%) and ROC AUC (~0.948).
- **Regression (Amount Estimation)**: Based on the `regression_model_comparison.csv`, Random Forest and XGBoost showed the best performance for loan amount estimation.
