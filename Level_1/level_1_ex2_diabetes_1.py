from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
import math
import numpy as np

dataset = load_diabetes()

X = dataset.data
y = dataset.target

X = X[:, [2]]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_test = lr.predict(X_test)
y_pred_train = lr.predict(X_train)

r2 = lr.score(X_test, y_test)
mae = mean_absolute_error(y_test, y_pred_test)
rmse = math.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"Coefficient (slope) : {lr.coef_[0]:.4f}")
print(f"Intercept (b)       : {lr.intercept_:.4f}")

print("\n\n")

print(f"R² (test)           : {r2:.4f}")
print(f"MAE (test)          : {mae:.4f}")
print(f"RMSE (test)         : {rmse:.4f}")

print("\n\n")

mae_tr  = mean_absolute_error(y_train, y_pred_train)
rmse_tr = math.sqrt(mean_squared_error(y_train, y_pred_train))

print(f"MAE (train)         : {mae_tr:.4f}")
print(f"RMSE (train)        : {rmse_tr:.4f}")

order = np.argsort(X_test.ravel())
X_sorted = X_test[order]
y_line = y_pred_test[order]

plt.figure(figsize=(12, 8))

plt.scatter(X_test, y_test, color='blue', alpha=0.4, label = 'Test data')
plt.plot(X_sorted, y_line, color='red', label = 'Prediction')

plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.title('Linear Regression Test Data on BMI')

plt.show()