import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features, split_data
from src.features import calculate_all_iv, select_features
from src.models import train_logistic, train_xgboost, evaluate_model
from src.scorecard import build_scorecard, pd_to_score, plot_score_distribution

scenarios = {
    'baseline': {'gdp': 0.015, 'unemployment': 0},
    'adverse': {'gdp': -0.015, 'unemployment': 0.02},
    'severe': {'gdp': -0.03, 'unemployment': 0.04}
}

def apply_stress(base_pd, scenario):
    stressed_pd = base_pd * (1 - scenario['gdp'] * 0.5)
    stressed_pd = np.clip(stressed_pd, 0.01, 0.99)
    return stressed_pd

def run_stress_test(base_pd, scenarios):
    results = []
    for name, scenario in scenarios.items():
        stressed_pd = apply_stress(base_pd, scenario)
        mean_stressed_pd = stressed_pd.mean()
        variation = (mean_stressed_pd - base_pd.mean()) / base_pd.mean() * 100
        results.append({
            'Scenario': name,
            'Mean_PD': round(mean_stressed_pd, 4),
            'Variation_%': round(variation, 2)
        })
    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    return table

if __name__ == "__main__":
    df = load_data()
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)

    iv_table = calculate_all_iv(df, 'Credit_risk')
    selected_features = select_features(iv_table, threshold=0.02)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df[selected_features + ['Credit_risk']])

    bin_dict, X_train_woe = build_scorecard(X_train, y_train, selected_features)

    model, scaler = train_logistic(X_train_woe[selected_features], y_train)

    X_test_woe = X_test.copy()
    for col in selected_features:
        if bin_dict[col] is not None:
            X_test_woe[col] = pd.cut(X_test[col], bins=bin_dict[col], include_lowest=True).cat.codes.fillna(-1)

    X_test_scaled = scaler.transform(X_test_woe[selected_features])
    base_pd = model.predict_proba(X_test_scaled)[:, 1]

    stress_results = run_stress_test(base_pd, scenarios)

    scores = pd_to_score(base_pd)

    plot_score_distribution(scores, y_test)