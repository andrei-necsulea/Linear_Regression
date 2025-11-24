# Ex2 – Feature engineering: Polynomial on MedInc
import math

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# 1) Data
data = fetch_california_housing()

X_all = data.data
y = data.target

# use only MedInc (column 0)
X_medinc = X_all[:, [0]]

X_train, X_test, y_train, y_test = train_test_split(
    X_medinc, y, test_size=0.2, random_state=42
)

# 2) Models
lin = LinearRegression().fit(X_train, y_train)

poly2 = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("lr", LinearRegression())
]).fit(X_train, y_train)

# 3) Predictions
pred_lin  = lin.predict(X_test)
pred_poly = poly2.predict(X_test)

# 4) Metrics helper
def metrics(y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return r2, mae, rmse

r2_l, mae_l, rmse_l = metrics(y_test, pred_lin)
r2_p, mae_p, rmse_p = metrics(y_test, pred_poly)

print("=== Linear (MedInc) ===")
print(f"R2   : {r2_l:.4f}\nMAE  : {mae_l:.4f}\nRMSE : {rmse_l:.4f}\n")

print("=== Polynomial deg=2 (MedInc + MedInc^2) ===")
print(f"R2   : {r2_p:.4f}\nMAE  : {mae_p:.4f}\nRMSE : {rmse_p:.4f}\n")

# 5) Residuals
res_lin  = y_test - pred_lin
res_poly = y_test - pred_poly

# 6) Plots: residuals vs predicted & vs MedInc
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
(ax11, ax12), (ax21, ax22) = axes

# Residuals vs predicted
ax11.scatter(pred_lin,  res_lin,  alpha=0.6, label="Linear")
ax11.axhline(0, color="red", lw=2)
ax11.set_title("Residuals vs Predicted (Linear)")
ax11.set_xlabel("Predicted"); ax11.set_ylabel("Residuals"); ax11.grid(alpha=0.3)

ax12.scatter(pred_poly, res_poly, alpha=0.6, label="Poly deg=2", color="orange")
ax12.axhline(0, color="red", lw=2)
ax12.set_title("Residuals vs Predicted (Poly deg=2)")
ax12.set_xlabel("Predicted"); ax12.set_ylabel("Residuals"); ax12.grid(alpha=0.3)

# Residuals vs MedInc (feature)
ax21.scatter(X_test[:, 0], res_lin,  alpha=0.6, label="Linear")
ax21.axhline(0, color="red", lw=2)
ax21.set_title("Residuals vs MedInc (Linear)")
ax21.set_xlabel("MedInc"); ax21.set_ylabel("Residuals"); ax21.grid(alpha=0.3)

ax22.scatter(X_test[:, 0], res_poly, alpha=0.6, label="Poly deg=2", color="orange")
ax22.axhline(0, color="red", lw=2)
ax22.set_title("Residuals vs MedInc (Poly deg=2)")
ax22.set_xlabel("MedInc"); ax22.set_ylabel("Residuals"); ax22.grid(alpha=0.3)

plt.tight_layout()
plt.show()
