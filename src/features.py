import pandas as pd
import os
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_prep import load_data, encode_target, encode_categoricals, winsorize_features
from src.data_prep import load_data



def calculate_woe_iv(df, feature, target):
    grouped = df.groupby(feature)[target].agg(['count', 'sum'])
    grouped['non_event'] = grouped['count'] - grouped['sum']

    total_events = grouped['sum'].sum()
    total_non_events = grouped['non_event'].sum()

    grouped['event_rate'] = grouped['sum'] / total_events
    grouped['non_event_rate'] = grouped['non_event'] / total_non_events


    WoE = np.log((grouped['event_rate']+1e-10) / (grouped['non_event_rate']+1e-10))
    IV = ((grouped['event_rate'] - grouped['non_event_rate']) * WoE).sum()

    data = pd.DataFrame({
        'Bin': grouped.index,
        'WoE': WoE.values,

    })
    data['IV'] = IV

    return data

def calculate_all_iv(df, target):
    iv_values = {}
    for col in df.columns:
        if col != target:
            iv_data = calculate_woe_iv(df, col, target)
            iv_values[col] = iv_data['IV'].iloc[0]
    
    iv_table = pd.DataFrame.from_dict(iv_values, orient='index', columns=['IV']).sort_values(by='IV', ascending=False)
    iv_table.index.name = 'Feature'
    return iv_table.reset_index()

def select_features(iv_table, threshold=0.02):
    conditions = [
        iv_table['IV'] < 0.02,
        iv_table['IV'] < 0.1,
        iv_table['IV'] < 0.3,
        iv_table['IV'] >= 0.3
    ]
    labels = ['Useless', 'Weak', 'Medium', 'Strong']
    
    iv_table['Predictive_Power'] = np.select(conditions, labels, default='Unknown')
    
    selected = iv_table[iv_table['IV'] >= threshold]
    discarded = iv_table[iv_table['IV'] < threshold]
    
    print(f"Selected features: {len(selected)}")
    print(f"Discarded features: {len(discarded)}")
    print(iv_table.to_string())
    
    return selected['Feature'].tolist()

if __name__ == "__main__":
    df = load_data()
    df = encode_target(df)
    df = encode_categoricals(df)
    df = winsorize_features(df)
    iv = calculate_all_iv(df, 'Credit_risk')
    selected_features = select_features(iv, threshold=0.02)