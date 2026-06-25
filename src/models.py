import pandas as pd
import os
import numpy as np
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features, split_data
from src.features import calculate_all_iv, select_features
import joblib
import matplotlib.pyplot as plt

def train_logistic(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'logistic_model.pkl'))
    return model, scaler

def train_xgboost(X_train, y_train):
    max_depths = 6
    learning_rates = 0.01
    n_estimators = 500
    scale_pos_weight = 2.3

    model = xgb.XGBClassifier(
        max_depth=max_depths,
        learning_rate=learning_rates,
        n_estimators=n_estimators,
        scale_pos_weight=scale_pos_weight
    )
    model.fit(X_train, y_train)

    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'xgboost_model.pkl'))
    return model

def evaluate_model(model, X, y, model_name, scaler=None):
    if scaler:
        X = scaler.transform(X)

    y_pred_proba = model.predict_proba(X)[:, 1]
    auc_score = roc_auc_score(y, y_pred_proba)
    gini_score = 2 * auc_score - 1
    fpr, tpr, _ = roc_curve(y, y_pred_proba)
    ks_stat = max(tpr - fpr)

    print(f"{model_name} Evaluation:")
    print(f"AUC: {auc_score:.4f}")
    print(f"Gini: {gini_score:.4f}")
    print(f"KS: {ks_stat:.4f}")

    return {
    'Model': model_name,
    'AUC': round(auc_score, 4),
    'Gini': round(gini_score, 4),
    'KS': round(ks_stat, 4)
    }

def plot_roc_curve(models_dict, X_test, y_test, scaler=None):
    plt.figure(figsize=(8, 6))
    
    for model_name, model in models_dict.items():
        X = scaler.transform(X_test) if model_name == 'Logistic Regression' else X_test
        y_pred_proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.4f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend()
    
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports', 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    plt.savefig(os.path.join(figures_dir, 'roc_curve.png'))
    plt.show()
    print("ROC curve saved in reports/figures/")

if __name__ == "__main__":
    df = load_data()
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)

    iv_table = calculate_all_iv(df, 'Credit_risk')
    selected_features = select_features(iv_table, threshold=0.02)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df[selected_features + ['Credit_risk']])
    
    logistic_model, scaler = train_logistic(X_train, y_train)
    xgboost_model = train_xgboost(X_train, y_train)

    logistic_metrics = evaluate_model(logistic_model, X_val, y_val, "Logistic Regression", scaler)
    xgboost_metrics = evaluate_model(xgboost_model, X_val, y_val, "XGBoost")

    results = pd.DataFrame([logistic_metrics, xgboost_metrics])
    print("\n--- Model Comparison ---")
    print(results.to_string(index=False))