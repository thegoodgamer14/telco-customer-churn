"""
preprocessing.py — Feature engineering pipeline for Telco Churn dataset.
Includes advanced persona features and SHAP-based feature pruning.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, 'data', 'Telco-Customer-Churn.csv')
OUT_DIR  = os.path.join(BASE_DIR, 'data', 'processed')


def load_and_clean(path):
    df = pd.read_csv(path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    df.drop('customerID', axis=1, inplace=True)
    return df


def create_features(df):
    # ── Base numeric features ─────────────────────────────────────────────────
    df['AvgMonthlyCharge']      = df['TotalCharges'] / df['tenure'].clip(lower=1)
    df['TenureChargeInteraction'] = df['tenure'] * df['MonthlyCharges']
    df['QuarterlySpend']        = df['MonthlyCharges'] * 3        # business-readable

    # ── Service adoption ─────────────────────────────────────────────────────
    service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                    'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['NumServices']          = (df[service_cols] == 'Yes').sum(axis=1)
    df['ServiceAdoptionRate']  = df['NumServices'] / 6            # 0–1 stickiness

    # Charge per service (high value => potential dissatisfaction if no value felt)
    df['ChargePerService']     = df['MonthlyCharges'] / df['NumServices'].clip(lower=1)

    # Price sensitivity: how much monthly charge deviates from personal average
    df['PriceSensitivity'] = np.where(
        df['AvgMonthlyCharge'] > 0,
        (df['MonthlyCharges'] - df['AvgMonthlyCharge']) / df['AvgMonthlyCharge'],
        0
    )

    # ── Ordinal contract risk (gradient models love ordinal encoding) ──────────
    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    df['ContractRisk'] = df['Contract'].map(contract_map)         # 0=highest, 2=lowest

    # ── Binary flag features ──────────────────────────────────────────────────
    df['IsMonthToMonth']    = (df['Contract'] == 'Month-to-month').astype(int)
    df['HasElectronicCheck']= (df['PaymentMethod'] == 'Electronic check').astype(int)
    df['HasNoProtection']   = ((df['OnlineSecurity'] == 'No') &
                               (df['TechSupport'] == 'No')).astype(int)
    df['IsSolo']            = ((df['Partner'] == 'No') &
                               (df['Dependents'] == 'No')).astype(int)
    df['IsLockedIn']        = ((df['Contract'] == 'Two year') &
                               (df['NumServices'] >= 3)).astype(int)

    # Payment risk: electronic check + paperless billing combo
    df['PaymentRisk']       = ((df['PaymentMethod'] == 'Electronic check') &
                               (df['PaperlessBilling'] == 'Yes')).astype(int)

    # Streaming only: both streaming but no security/backup (low-value plan)
    df['StreamingOnly']     = (((df['StreamingTV'] == 'Yes') |
                                (df['StreamingMovies'] == 'Yes')) &
                               (df['OnlineSecurity'] != 'Yes') &
                               (df['OnlineBackup'] != 'Yes')).astype(int)

    # High-risk persona: Month-to-month + Fiber optic + no tech support
    df['IsHighRisk']        = ((df['Contract'] == 'Month-to-month') &
                               (df['InternetService'] == 'Fiber optic') &
                               (df['TechSupport'] == 'No')).astype(int)

    # Long-term loyalty: tenure > 36 months AND not month-to-month
    df['LongTermLoyalty']   = ((df['tenure'] > 36) &
                               (df['Contract'] != 'Month-to-month')).astype(int)

    # Fiber optic flag (very strong churn signal in this dataset)
    df['HasFiber']          = (df['InternetService'] == 'Fiber optic').astype(int)

    return df


def encode_and_scale(df):
    target   = df['Churn']
    features = df.drop('Churn', axis=1)

    # Drop low-signal / redundant columns (informed by SHAP + feature correlation)
    cols_to_drop = ['gender', 'MultipleLines', 'PhoneService']
    features = features.drop(columns=[c for c in cols_to_drop if c in features.columns])

    numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols     = features.select_dtypes(include=['object', 'category']).columns.tolist()

    # One-hot encode remaining categoricals
    features_encoded = pd.get_dummies(features, columns=cat_cols, drop_first=True)

    # Standard-scale all numeric features
    scaler = StandardScaler()
    features_encoded[numeric_cols] = scaler.fit_transform(features_encoded[numeric_cols])

    return features_encoded, target


def main():
    print('Loading and cleaning data...')
    df = load_and_clean(RAW_PATH)

    print('Engineering features...')
    df = create_features(df)
    print(f'  After feature engineering: {df.shape[1]} columns')

    print('Encoding and scaling...')
    X, y = encode_and_scale(df)
    print(f'  Feature matrix shape: {X.shape}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f'  Train: {X_train.shape[0]} rows  |  Test: {X_test.shape[0]} rows')
    print(f'  Train churn rate: {y_train.mean():.2%}  |  Test churn rate: {y_test.mean():.2%}')

    os.makedirs(OUT_DIR, exist_ok=True)
    X_train.to_csv(os.path.join(OUT_DIR, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(OUT_DIR, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(OUT_DIR, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(OUT_DIR, 'y_test.csv'), index=False)
    print(f'\nSaved processed data to {OUT_DIR}')
    print(f'Final feature list ({X.shape[1]} cols):\n  ' + '\n  '.join(X.columns.tolist()))


if __name__ == '__main__':
    main()