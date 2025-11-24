from math import sqrt
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_squared_error, mean_absolute_error

dataset = load_diabetes()

#Training and testing on all dataset

X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred_test = lr.predict(X_test)
y_pred_train = lr.predict(X_train)

r2_test = lr.score(X_test, y_test)
mae_test = mean_absolute_error(y_test, y_pred_test)
rmse_test = sqrt(mean_squared_error(y_test, y_pred_test))

r2_train = lr.score(X_train, y_train)
mae_train = mean_absolute_error(y_train, y_pred_train)
rmse_train = sqrt(mean_squared_error(y_train, y_pred_train))

#Training and testing on BMI only

X_BMI = X[:, [2]]

X_BMI_train, X_BMI_test, y_BMI_train, y_BMI_test = train_test_split(X_BMI, y, test_size=0.2, random_state=42)

lr_BMI = LinearRegression()
lr_BMI.fit(X_BMI_train, y_BMI_train)

y_pred_test_BMI = lr_BMI.predict(X_BMI_test)
y_pred_train_BMI = lr_BMI.predict(X_BMI_train)

r2_test_BMI = lr_BMI.score(X_BMI_test, y_BMI_test)
mae_test_BMI = mean_absolute_error(y_BMI_test, y_pred_test_BMI)
rmse_test_BMI = sqrt(mean_squared_error(y_BMI_test, y_pred_test_BMI))

r2_train_BMI = lr_BMI.score(X_BMI_train, y_BMI_train)
mae_train_BMI = mean_absolute_error(y_BMI_train, y_pred_train_BMI)
rmse_train_BMI = sqrt(mean_squared_error(y_BMI_train, y_pred_train_BMI))

print("\n")

print('Coefficients 4all: \n', lr.coef_)

print("\n")

print('Intercept 4all: \n', lr.intercept_)

print("\n")

print('Coefficients for BMI: \n', lr_BMI.coef_)

print("\n")

print('Intercept for BMI: \n', lr_BMI.intercept_)

print("\n")

print(f"R² (test) : {r2_test:.4f} | R² (BMI test) : {r2_test_BMI:.4f}")
print(f"MAE (test) : {mae_test:.4f} | MAE (BMI test) : {mae_test_BMI:.4f}")
print(f"RMSE (test) : {rmse_test:.4f} | RMSE (BMI test) : {rmse_test_BMI:.4f}")

print("\n")

print(f"R² (train) : {r2_train:.4f} | R² (BMI train) : {r2_train_BMI:.4f}")
print(f"MAE (train) : {mae_train:.4f} | MAE (BMI train) : {mae_train_BMI:.4f}")
print(f"RMSE (train) : {rmse_train:.4f} | RMSE (BMI train) : {rmse_train_BMI:.4f}")

print("\n")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

ax1.scatter(y_test, y_pred_test , color = 'blue', label = 'Training data', marker = 'o', alpha = 0.4)
ax1.plot(y_test, y_test, color = 'red', label = 'Ideal')
ax1.title.set_text('Linear Regression Test Data on entire dataset')
ax1.legend(loc='best')

ax2.scatter(y_BMI_test, y_pred_test_BMI , color = 'blue', label = 'Training data', marker = 'o', alpha = 0.4)
ax2.plot(y_BMI_test, y_BMI_test, color = 'red', label = 'Ideal')
ax2.title.set_text('Linear Regression Test Data on BMI only')
ax2.legend(loc='best')

fig.suptitle('Linear Regression Comparison')

plt.show()