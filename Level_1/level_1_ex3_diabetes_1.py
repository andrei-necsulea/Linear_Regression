from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
import math

dataset = load_diabetes()

X = dataset.data
y = dataset.target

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

r2_tr = lr.score(X_train, y_train)
mae_tr  = mean_absolute_error(y_train, y_pred_train)
rmse_tr = math.sqrt(mean_squared_error(y_train, y_pred_train))

print(f"R² (train)          : {r2_tr:.4f}")
print(f"MAE (train)         : {mae_tr:.4f}")
print(f"RMSE (train)        : {rmse_tr:.4f}")

plt.figure(figsize=(12, 8))

plt.scatter(y_test, y_pred_test, color='blue', alpha=0.4, label = 'Actual')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], color='red', label = 'Ideal')

plt.legend(loc='best')
plt.grid(alpha=0.3)
plt.title('Linear Regression Test Data')

plt.show()