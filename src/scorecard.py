import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.calibration import CalibratedClassifierCV
import matplotlib.pyplot as plt
import joblib
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features, split_data
from src.features import calculate_all_iv, select_features
from src.models import train_logistic, train_xgboost, evaluate_model

def build_scorecard(X_train, y_train, features):
    bin_dict = {}
    X_train_woe = X_train.copy()
    
    for col in features:
        try:
            bins = pd.qcut(X_train[col], q=5, duplicates='drop', retbins=True)[1]
            bin_dict[col] = bins
            X_train_woe[col] = pd.cut(X_train[col], bins=bins, include_lowest=True).cat.codes
        except Exception:
            bin_dict[col] = None
    
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(bin_dict, os.path.join(models_dir, 'binning_process.pkl'))
    return bin_dict, X_train_woe

def pd_to_score(pd, pdo=20, base_score=600, base_odds=50):
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    score = offset - factor * np.log(pd / (1 - pd))
    score = np.clip(score, 300, 850)
    return score.round(0)

def plot_score_distribution(scores, y_test):
    plt.figure(figsize=(10,6))
    plt.hist(scores[y_test == 0], bins=30, alpha=0.5, label='Non-Default', color='blue')
    plt.hist(scores[y_test == 1], bins=30, alpha=0.5, label='Default', color='red')
    plt.title('Score Distribution by Target Class')
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    plt.legend()
    figures_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports', 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    plt.savefig(os.path.join(figures_dir, 'score_distribution.png'), bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    df = load_data()
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)

    iv_table = calculate_all_iv(df, 'Credit_risk')
    selected_features = select_features(iv_table, threshold=0.02)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df[selected_features + ['Credit_risk']])

    binning_process, X_train_woe = build_scorecard(X_train, y_train, selected_features)
    X_test_woe = X_test.copy()
    for col in selected_features:
        if binning_process[col] is not None:
            X_test_woe[col] = pd.cut(X_test[col], bins=binning_process[col], include_lowest=True).cat.codes.fillna(-1)

    model, scaler = train_logistic(X_train_woe, y_train)
    calibrated_model = model

    y_pred_proba = calibrated_model.predict_proba(X_test_woe)[:, 1]
    scores = pd_to_score(y_pred_proba)

    print(f"Score minimo: {scores.min():.0f}")
    print(f"Score massimo: {scores.max():.0f}")
    print(f"Score medio: {scores.mean():.0f}")
    print(f"Score mediano: {np.median(scores):.0f}")

    plot_score_distribution(scores, y_test)