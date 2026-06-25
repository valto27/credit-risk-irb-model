import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder





base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_data_path = os.path.join(base_dir, 'data', 'raw')
processed_data_path = os.path.join(base_dir, 'data', 'processed')

def load_data():
    df_credit = pd.read_csv(os.path.join(raw_data_path, 'german.data'), sep=' ', header=None)
    df_credit.columns = ['Status_of_existing_checking_account', 'Duration_in_month', 'Credit_history', 
                     'Purpose', 'Credit_amount', 'Savings_account/bonds', 'Present_employment_since',
                     'Installment_rate_in_percentage_of_disposable_income', 'Personal_status_and_sex',
                     'Other_debtors_/_guarantors', 'Present_residence_since', 'property', 'Age_in_years', 
                     'Other_installment_plans', 'Housing', 'Number_of_existing_credits_at_this_bank', 'Job',
                     'Number_of_people_being_liable_to_provide_maintenance_for', 'Telephone', 'Foreign_worker',
                     'Credit_risk']
    return df_credit

def encode_target(df):
    df['Credit_risk'] = df['Credit_risk'].map({1: 0, 2: 1})
    return df

def encode_categoricals(df):
    categorical_cols = df.select_dtypes(include=['str']).columns
    le = LabelEncoder()
    for col in categorical_cols:
        df[col] = le.fit_transform(df[col])
    return df

def winsorize_features(df):
    columns_to_winsorize = ['Credit_amount', 'Duration_in_month', 'Age_in_years']
    for col in columns_to_winsorize:
        lower_bound = df[col].quantile(0.05)
        upper_bound = df[col].quantile(0.95)
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
    df.to_csv(os.path.join(processed_data_path, 'credit_data_winsorized.csv'), index=False)
    return df

def split_data(df):
    X = df.drop('Credit_risk', axis=1)
    y = df['Credit_risk']

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def save_processed(df):
    df.to_csv(os.path.join(processed_data_path, 'credit_data_processed.csv'), index=False)
    print(f"Saved processed data: {df.shape[0]} rows, {df.shape[1]} columns")
    
if __name__ == "__main__":
    df = load_data()
    print(f"Loaded: {df.shape}")
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)
    save_processed(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")