from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np

# 1) Artifficial data
rng = np.random.default_rng(42)
x = np.linspace(0, 10, 200).reshape(-1, 1)     # 200 points between 0 and 10
zg = rng.normal(0, 2, size=x.shape)            # more visible noise (σ=2)
y = 3*x + 4 + zg

# 2) Model
lr = LinearRegression()
lr.fit(x, y)
y_pred = lr.predict(x)

# 3) Numerical Results
coef = float(lr.coef_.ravel()[0])
inter = float(lr.intercept_.ravel()[0])

print(f"Coefficient ≈ {coef:.4f} (true 3)")
print(f"Intercept (term b) ≈ {inter:.4f} (true 4)")

r2 = 1 - np.sum((y - y_pred)**2) / np.sum((y - y.mean())**2)
mae = np.mean(np.abs(y - y_pred))

print(f"R²   = {r2:.4f}")
print(f"MAE  = {mae:.4f}")

# 4) Plot
plt.figure(figsize=(8,6))

plt.scatter(x, y, alpha=0.5, label="Noise Data")
plt.plot(x, y_pred, color="red", linewidth=2, label="Regression Line")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Linear Regression : y = 3x + 4 + noise")
plt.legend()
plt.grid(alpha=0.3)

plt.show()