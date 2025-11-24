#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Find the most predictable target among P1..P37 (excluding 'revenue' as target).
# Ranks by best R^2 on a holdout split; also reports MAPE, MAE, RMSE.
# Two models compared per target: RidgeCV (linear) and RandomForest (nonlinear).
# Outputs: target_candidate_leaderboard.csv

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

TRAIN_PATH = Path('train_revenue_prediction_rf.csv')
OUT_CSV = Path('target_candidate_leaderboard.csv')

def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    eps = 1e-8
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)))

def main():
    df = pd.read_csv(TRAIN_PATH)
    df['Open Date'] = pd.to_datetime(df['Open Date'])
    df['Year'] = df['Open Date'].dt.year
    df['Month'] = df['Open Date'].dt.month
    df['Day'] = df['Open Date'].dt.day

    candidates = [c for c in df.columns if c.startswith('P') and c[1:].isdigit() and 1 <= int(c[1:]) <= 37]
    rows = []

    for target in candidates:
        y = df[target]
        X = df.drop(columns=[target, 'Id', 'Open Date', 'revenue'], errors='ignore')

        numeric_features = selector(dtype_include=np.number)(X)
        categorical_features = [c for c in X.columns if c not in numeric_features]

        pre = ColumnTransformer(transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                              ('scaler', StandardScaler())]), numeric_features),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                              ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
        ], remainder='drop')

        X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=42)

        models = {
            'RidgeCV': RidgeCV(alphas=np.logspace(-3, 3, 13)),
            'RandomForest': RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
        }

        best_name = None
        best_r2 = -1e9
        scores = {}

        for name, model in models.items():
            pipe = Pipeline([('pre', pre), ('model', model)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_valid)
            r2 = r2_score(y_valid, pred)
            mae = mean_absolute_error(y_valid, pred)
            rmse = mean_squared_error(y_valid, pred)
            mape = safe_mape(y_valid, pred)
            scores[name] = (r2, mae, rmse, mape)
            if r2 > best_r2:
                best_r2 = r2
                best_name = name

        rows.append({
            'target': target,
            'best_model': best_name,
            'best_r2': scores[best_name][0],
            'best_mae': scores[best_name][1],
            'best_rmse': scores[best_name][2],
            'best_mape': scores[best_name][3],
            'ridge_r2': scores['RidgeCV'][0],
            'rf_r2': scores['RandomForest'][0]
        })

    results = pd.DataFrame(rows).sort_values('best_r2', ascending=False).reset_index(drop=True)
    results.to_csv(OUT_CSV, index=False)
    print("\n=== Top 10 targets by best R^2 ===")
    print(results.head(10).to_string(index=False))
    print(f"\nSaved: {OUT_CSV.resolve()}")

if __name__ == '__main__':
    main()
