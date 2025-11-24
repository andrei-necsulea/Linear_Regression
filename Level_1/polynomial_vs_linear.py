from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt

# 1) Generate data (quadratic relationship + noise)
rng = np.random.default_rng(42)
x = np.linspace(-5, 5, 200).reshape(-1, 1)
noise = rng.normal(0, 2, size=x.shape)
y = (x**2 + x + 4) + noise  # true relationship is quadratic

# 2) Polynomial Regression (degree = 2)
model = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),  # expand features to [x, x^2]
    ("scaler", StandardScaler()),       # optional but useful for stability
    ("reg", Ridge(alpha=0.1))           # Ridge for regularization (use LinearRegression() if you prefer no penalty)
])
model.fit(x, y.ravel())

y_pred = model.predict(x)
print("R2 (Polynomial degree=2):", r2_score(y, y_pred))
print("MAE (Polynomial degree=2):", mean_absolute_error(y, y_pred))

# 3) Compare with simple Linear Regression (which underfits a quadratic)
lin = LinearRegression().fit(x, y)
y_lin = lin.predict(x)
print("R2 (Simple linear):", r2_score(y, y_lin))

# 4) Plot comparison
plt.figure(figsize=(7,5))
plt.scatter(x, y, s=15, alpha=0.5, label="Data")
plt.plot(x, y_lin, label="LinearRegression (underfitting)")
plt.plot(x, y_pred, linewidth=2, label="Polynomial (degree 2)")
plt.legend()
plt.title("Quadratic relationship: linear vs polynomial regression")
plt.show()