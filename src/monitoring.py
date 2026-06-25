import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features, split_data
from src.features import calculate_all_iv, select_features 
from src.models import train_logistic, train_xgboost, evaluate_model
from src.scorecard import build_scorecard, pd_to_score, plot_score_distribution
from src.stress_test import apply_stress, run_stress_test, scenarios

def calculate_psi(expected, actual, bins=10):
    bin_edges = np.percentile(expected, np.linspace(0, 100, bins + 1))
    bin_edges = np.unique(bin_edges)

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)
    expected_percents = expected_counts / (len(expected)+1e-10)
    actual_percents = actual_counts / (len(actual)+1e-10)

    psi = np.sum((actual_percents - expected_percents) * np.log((actual_percents + 1e-10) / (expected_percents + 1e-10)))

    return psi

def psi_label(psi_value):
    if psi_value < 0.1:
        return 'Stable'
    elif psi_value < 0.2:
        return 'Monitor'
    else:
        return 'Recalibration'

def run_psi_monitoring(X_train, X_test, features):
    psi_results = []
    for col in features:
        psi_value = calculate_psi(X_train[col], X_test[col])
        label = psi_label(psi_value)
        psi_results.append({'Feature': col, 'PSI': round(psi_value, 4), 'Label': label})
    psi_table = pd.DataFrame(psi_results)
    psi_table = psi_table.sort_values('PSI', ascending=False).reset_index(drop=True)
    print(psi_table.to_string(index=False))
    return psi_table

if __name__ == "__main__":
    df = load_data()
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)

    iv_table = calculate_all_iv(df, 'Credit_risk')
    selected_features = select_features(iv_table, threshold=0.02)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df[selected_features + ['Credit_risk']])

    psi_table = run_psi_monitoring(X_train[selected_features], X_test[selected_features], selected_features)