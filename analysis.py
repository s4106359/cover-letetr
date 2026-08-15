"""
Section 3 analysis: Decision Tree vs. Neural Network (MLP)
Applied separately to:
  1. IBM HR Analytics Employee Attrition & Performance
  2. Telco Customer Churn

Download the CSVs yourself first (Kaggle requires a free account):
  - HR:    https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
           file: WA_Fn-UseC_-HR-Employee-Attrition.csv
  - Telco: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
           file: WA_Fn-UseC_-Telco-Customer-Churn.csv

Place both CSVs in the same folder as this script (or update the paths below),
then run: python analysis.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)


def evaluate_model(name, y_test, y_pred, y_proba):
    """Print a standard set of evaluation metrics for a binary classifier."""
    print(f"\n--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.3f}")
    print(f"F1-score : {f1_score(y_test, y_pred):.3f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))


def run_pipeline(df, target_col, drop_cols, dataset_name):
    print(f"\n{'='*60}\n{dataset_name}\n{'='*60}")

    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Encode target (Yes/No -> 1/0)
    le_target = LabelEncoder()
    y = le_target.fit_transform(df[target_col])
    X = df.drop(columns=[target_col])

    # Encode categorical features
    X = pd.get_dummies(X, drop_first=True)

    # Train/test split (stratified, since these datasets are imbalanced)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Scale features (helps the neural network converge; harmless for the tree)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Model 1: Decision Tree ---
    dt = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)
    dt_proba = dt.predict_proba(X_test)[:, 1]
    evaluate_model("Decision Tree", y_test, dt_pred, dt_proba)

    # --- Model 2: Neural Network (MLP) ---
    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=500,
        random_state=42,
    )
    mlp.fit(X_train_scaled, y_train)
    mlp_pred = mlp.predict(X_test_scaled)
    mlp_proba = mlp.predict_proba(X_test_scaled)[:, 1]
    evaluate_model("Neural Network (MLP)", y_test, mlp_pred, mlp_proba)

    # --- Feature importance from the Decision Tree (interpretable insight) ---
    importances = pd.Series(dt.feature_importances_, index=X.columns)
    print("\nTop 10 features driving the Decision Tree's predictions:")
    print(importances.sort_values(ascending=False).head(10))


if __name__ == "__main__":
    # --- Dataset 1: HR Attrition ---
    hr = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    run_pipeline(
        hr,
        target_col="Attrition",
        drop_cols=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"],
        dataset_name="IBM HR Analytics Employee Attrition",
    )

    # --- Dataset 2: Telco Churn ---
    telco = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    # TotalCharges sometimes has blank strings for new customers -> convert & drop NaNs
    telco["TotalCharges"] = pd.to_numeric(telco["TotalCharges"], errors="coerce")
    telco = telco.dropna(subset=["TotalCharges"])
    run_pipeline(
        telco,
        target_col="Churn",
        drop_cols=["customerID"],
        dataset_name="Telco Customer Churn",
    )
