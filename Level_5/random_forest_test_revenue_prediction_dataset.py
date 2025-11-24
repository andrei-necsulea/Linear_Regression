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

print("\n")
print(testData.head())
print("\n")

print(testData.shape)
print("\n")

print(testData.describe())
print("\n")

print(testData.info())
print("\n")

testData['Open Date'] = pd.to_datetime(testData['Open Date'])
testData['Year'] = testData['Open Date'].dt.year
testData['Month'] = testData['Open Date'].dt.month
testData['Day'] = testData['Open Date'].dt.day

print(testData.head())
print("\n")

print(testData['City Group'].unique())
print("\n")

cols_to_drop = ['Id', 'Open Date', 'City', 'City Group', 'Type']
trainData_model = trainData.drop(columns=cols_to_drop, errors='ignore')

X_full = trainData.drop(columns=['revenue'], errors='ignore')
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

def metrics(y_true, y_hat):
    print('R2 Score: ', r2_score(y_true, y_hat))
    print('MSE:      ', mean_squared_error(y_true, y_hat))
    print('RMSE:     ', root_mean_squared_error(y_true, y_hat))
    print('MAE:      ', mean_absolute_error(y_true, y_hat))
    print('MAPE:     ', mean_absolute_percentage_error(y_true, y_hat))

print('\n=== Baseline RF (validation) ===')
metrics(y_valid, y_pred)

# =============================
# 6) Feature importance + selecție > 0.01 (stil trainer)
# =============================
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
# 7) Re-antrenare pe features selectate (ca la trainer)
# =============================
X_sel = X_full[features_to_use]
X_tr, X_va, y_tr, y_va = train_test_split(X_sel, y_full, test_size=0.2, random_state=42)

scaler = StandardScaler()
scaler.fit(X_tr)

X_tr = scaler.transform(X_train)
X_va = scaler.transform(X_va)

rf_new = RandomForestRegressor(random_state=42)
etr = ExtraTreesRegressor(random_state=42)
hr = HuberRegressor(max_iter=1000, epsilon=1.35)

rf_new.fit(X_tr, y_tr)
etr.fit(X_tr, y_tr)
hr.fit(X_tr, y_tr)

y_pred_new = rf_new.predict(X_va)
y_pred_etr = etr.predict(X_va)
y_pred_hr = hr.predict(X_va)

print('\n=== RF pe features selectate (validation) ===')
metrics(y_va, y_pred_new)
print('\n=== ETR pe features selectate (validation) ===')
metrics(y_va, y_pred_etr)
print('\n=== HR pe features selectate (validation) ===')
metrics(y_va, y_pred_hr)

# =============================
# 8) PREDICȚII PE TEST (fără revenue real) – ceea ce ai cerut
#    - aliniem coloanele testului la features_to_use
# =============================
# Construim matrica de test în același mod (drop categorice brute)
test_model = testData.drop(columns=cols_to_drop, errors='ignore')

# Adăugăm coloane lipsă (dacă e cazul) ca să se potrivească exact cu features_to_use
for col in features_to_use:
    if col not in test_model.columns:
        test_model[col] = 0

X_test_sel = test_model[features_to_use]

# Predicții
testData['PredictedRevenue'] = rf_new.predict(X_test_sel)
testData['PredictedRevenueETR'] = etr.predict(X_test_sel)

# =============================
# 9) GRAFIC pe baza PREDICȚIILOR (TEST)
# =============================
cityPred = testData.groupby('City Group', as_index=False)['PredictedRevenue'].mean()
cityPredETR = testData.groupby('City Group', as_index=False)['PredictedRevenueETR'].mean()

sns.barplot(x='City Group', y='PredictedRevenue', data=cityPred)
plt.title('Predicted Revenue by City Group (TEST)')
plt.ylabel('Average Predicted Revenue')
plt.xlabel('City Group')
plt.tight_layout()
plt.show()

# (opțional) grafic pe City – în stilul trainerului
cityPred2 = testData.groupby('City', as_index=False)['PredictedRevenue'].mean().sort_values('PredictedRevenue', ascending=False)
sns.barplot(x='City', y='PredictedRevenue', data=cityPred2)
plt.xticks(rotation=75)
plt.title('Predicted Revenue by City (TEST)')
plt.tight_layout()
plt.show()

# =============================
# 10) Salvăm predicțiile
# =============================
out_cols = [c for c in ['Id', 'PredictedRevenue', 'PredictedRevenueETR'] if c in testData.columns]
testData[out_cols].to_csv('test_predictions_rf.csv', index=False)