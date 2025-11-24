import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)

testData = pd.read_csv('test_revenue_prediction_rf.csv')
trainData = pd.read_csv('train_revenue_prediction_rf.csv')

testData['Open Date'] = pd.to_datetime(testData['Open Date'])
testData['Year'] = testData['Open Date'].dt.year
testData['Month'] = testData['Open Date'].dt.month
testData['Day'] = testData['Open Date'].dt.day

cols_to_drop = ['Id', 'Open Date', 'City', 'City Group', 'Type']
trainData_model = trainData.drop(columns=cols_to_drop, errors='ignore')

X_full = trainData_model.drop(columns=['revenue'], errors='ignore')
y_full = trainData['revenue']

# Split doar ca să vedem metrici intermediare (ca în exemplu)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_full, y_full, test_size=0.2, random_state=42
)

# =============================
# 5) Random Forest baseline
# =============================
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_valid)


fi = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='feature', y='importance', data=fi)
plt.xticks(rotation=75)
plt.title('Feature Importance (RF baseline)')
plt.tight_layout()
plt.show()

features_to_use = fi.loc[fi['importance'] > 0.01, 'feature'].tolist()
if len(features_to_use) == 0:
    # fallback: dacă niciun feature nu trece pragul, păstrăm top 10
    features_to_use = fi['feature'].head(10).tolist()

print('\nFeatures selectate (>0.01):', features_to_use)

# =============================
# 7) Re-antrenare pe features selectate (ca la trainer) + scaling pentru Huber
# =============================
X_sel = X_full[features_to_use]
X_tr, X_va, y_tr, y_va = train_test_split(X_sel, y_full, test_size=0.2, random_state=42)

# Arbori mai stabili (mai mulți estimatori + n_jobs)
rf_new = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
etr    = ExtraTreesRegressor(n_estimators=400, random_state=42, n_jobs=-1)

# Huber are nevoie de scaling
scaler = StandardScaler()
X_tr_h = scaler.fit_transform(X_tr)
X_va_h = scaler.transform(X_va)

hr = HuberRegressor(max_iter=2000, epsilon=1.35)

rf_new.fit(X_tr, y_tr)
etr.fit(X_tr, y_tr)
hr.fit(X_tr_h, y_tr)

y_pred_new = rf_new.predict(X_va)
y_pred_etr = etr.predict(X_va)
y_pred_hr  = hr.predict(X_va_h)

def metrics(y_true, y_hat):
    print('R2 Score: ', r2_score(y_true, y_hat))
    print('MSE:      ', mean_squared_error(y_true, y_hat))
    print('RMSE:     ', root_mean_squared_error(y_true, y_hat))
    print('MAE:      ', mean_absolute_error(y_true, y_hat))
    print('MAPE:     ', mean_absolute_percentage_error(y_true, y_hat))

print('\n=== RF pe features selectate (validation) ===');  metrics(y_va, y_pred_new)
print('\n=== ETR pe features selectate (validation) ==='); metrics(y_va, y_pred_etr)
print('\n=== Huber pe features selectate (validation) ==='); metrics(y_va, y_pred_hr)

# =============================
# 8) PREDICȚII PE TEST (aliniem coloanele și aplicăm scaling pentru Huber)
# =============================
test_model = testData.drop(columns=cols_to_drop, errors='ignore')
for col in features_to_use:
    if col not in test_model.columns:
        test_model[col] = 0
X_test_sel  = test_model[features_to_use]
X_test_hsel = scaler.transform(X_test_sel)  # folosește același scaler

testData['PredictedRevenue_RF']  = rf_new.predict(X_test_sel)
testData['PredictedRevenue_ETR'] = etr.predict(X_test_sel)
testData['PredictedRevenue_HR']  = hr.predict(X_test_hsel)

# Alege automat cel mai bun la MAPE pe validare
import numpy as np
mape_rf  = mean_absolute_percentage_error(y_va, y_pred_new)
mape_etr = mean_absolute_percentage_error(y_va, y_pred_etr)
mape_hr  = mean_absolute_percentage_error(y_va, y_pred_hr)

best_name, best_col, best_mape = min(
    [('RF','PredictedRevenue_RF', mape_rf),
     ('ETR','PredictedRevenue_ETR', mape_etr),
     ('Huber','PredictedRevenue_HR', mape_hr)],
    key=lambda t: t[2]
)

print(f"\n>>> Cel mai bun pe validare după MAPE: {best_name} (MAPE={best_mape:.6f})")

# =============================
# 9) Grafice pe TEST (poți comuta 'best_col')
# =============================
cityPred = testData.groupby('City Group', as_index=False)[best_col].mean()
sns.barplot(x='City Group', y=best_col, data=cityPred)
plt.title(f'Predicted Revenue by City Group (TEST) – {best_name}')
plt.ylabel('Average Predicted Revenue'); plt.xlabel('City Group')
plt.tight_layout(); plt.show()

cityPred2 = testData.groupby('City', as_index=False)[best_col].mean().sort_values(best_col, ascending=False)
sns.barplot(x='City', y=best_col, data=cityPred2)
plt.xticks(rotation=75)
plt.title(f'Predicted Revenue by City (TEST) – {best_name}')
plt.tight_layout(); plt.show()

# =============================
# 10) Salvăm predicțiile
# =============================
out_cols = [c for c in ['Id','PredictedRevenue_RF','PredictedRevenue_ETR','PredictedRevenue_HR'] if c in testData.columns]
testData[out_cols].to_csv('test_predictions_rf.csv', index=False)