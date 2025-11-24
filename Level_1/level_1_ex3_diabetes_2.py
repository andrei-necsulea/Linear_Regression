from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
import numpy as np
import math

dataset = load_diabetes()
X = dataset.data            # 10 standardized features
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_test  = lr.predict(X_test)
y_pred_train = lr.predict(X_train)

# --- metrics (test & train)
r2   = r2_score(y_test, y_pred_test)                 # equivalent with lr.score(X_test, y_test)
mae  = mean_absolute_error(y_test, y_pred_test)
rmse = math.sqrt(mean_squared_error(y_test, y_pred_test))

r2_tr   = r2_score(y_train, y_pred_train)
mae_tr  = mean_absolute_error(y_train, y_pred_train)
rmse_tr = math.sqrt(mean_squared_error(y_train, y_pred_train))

# --- print model params
print("\nCoefficients per feature:")
for name, coef in zip(dataset.feature_names, lr.coef_):
    print(f"{name:>10} : {coef:.4f}")
print(f"Intercept (b): {lr.intercept_:.4f}")

print("\nScores")
print(f"R² (test)  : {r2:.4f}   |  R² (train): {r2_tr:.4f}")
print(f"MAE (test) : {mae:.4f}  |  MAE(train): {mae_tr:.4f}")
print(f"RMSE(test) : {rmse:.4f} |  RMSE(trn): {rmse_tr:.4f}")

# --- plot: Actual vs Predicted on TEST
plt.figure(figsize=(10, 7))


plt.scatter(y_test, y_pred_test, alpha=0.5, label='Predicted vs Actual')

ymin, ymax = float(np.min(y_test)), float(np.max(y_test))

plt.plot([ymin, ymax], [ymin, ymax], 'r-', linewidth=2, label='Ideal (y = x)')


plt.xlabel('Actual (y_test)')
plt.ylabel('Predicted (y_pred)')
plt.title('Linear Regression — Test set: Actual vs Predicted')
plt.legend()
plt.grid(alpha=0.3)
plt.axis('equal')  # optional: keep slope 1 as the real diagonal
plt.tight_layout()

plt.show()