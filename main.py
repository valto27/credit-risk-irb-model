import pandas as pd
import numpy as np
import os
import sys
import logging
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features, split_data
from src.features import calculate_all_iv, select_features
from src.models import train_logistic, evaluate_model
from src.scorecard import build_scorecard, pd_to_score, plot_score_distribution
from src.stress_test import run_stress_test, scenarios
from src.monitoring import run_psi_monitoring

os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/pipeline.log'),
        logging.StreamHandler()
    ]
)

df = load_data()
df = encode_target(df)
df = encode_categoricals(df)
df = winsorize_features(df)
logging.info("Data loaded and preprocessed.")

iv_table = calculate_all_iv(df, 'Credit_risk')
selected_features = select_features(iv_table, threshold=0.02)
logging.info(f"Selected {len(selected_features)} features.")

X_train, X_val, X_test, y_train, y_val, y_test = split_data(df[selected_features + ['Credit_risk']])
logging.info("Data split complete.")

bin_dict, X_train_woe = build_scorecard(X_train, y_train, selected_features)
logging.info("Scorecard built.")

model, scaler = train_logistic(X_train_woe[selected_features], y_train)
logging.info("Model trained.")

X_test_woe = X_test.copy()
for col in selected_features:
    if bin_dict[col] is not None:
        X_test_woe[col] = pd.cut(X_test[col], bins=bin_dict[col], include_lowest=True).cat.codes.fillna(-1)
X_test_scaled = scaler.transform(X_test_woe[selected_features])
base_pd = model.predict_proba(X_test_scaled)[:, 1]
logging.info("Predictions computed.")

stress_results = run_stress_test(base_pd, scenarios)
logging.info("Stress test complete.")

psi_table = run_psi_monitoring(X_train[selected_features], X_test[selected_features], selected_features)
logging.info("PSI monitoring complete.")

logging.info("Pipeline finished successfully.")