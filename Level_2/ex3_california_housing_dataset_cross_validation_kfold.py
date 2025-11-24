from math import sqrt, fabs
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import cross_val_score

dataset = fetch_california_housing()

X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

#Cross-validation, k_folds = 10
cross_validation_r2 = cross_val_score(lr, X_train, y_train, cv=10, scoring='r2')
cross_validation_mse = cross_val_score(lr, X_train, y_train, cv=10, scoring='neg_root_mean_squared_error')
cross_validation_mae = cross_val_score(lr, X_train, y_train, cv=10, scoring='neg_mean_absolute_error')

y_pred_test = lr.predict(X_test)
y_pred_train = lr.predict(X_train)

#For test
r2_test = lr.score(X_test, y_test)
rmse_test = sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)

#For train
r2_train = lr.score(X_train, y_train)
rmse_train = sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)

print("\n")

print('Coefficients : \n', lr.coef_)

print("\n")

print('Intercept : \n', lr.intercept_)

print("\n")

print(f"R² (test) : {r2_test:.4f}")
print(f"MAE (test) : {mae_test:.4f}")
print(f"RMSE (test) : {rmse_test:.4f}")

print("\n")

print(f"R² (train) : {r2_train:.4f}")
print(f"MAE (train) : {mae_train:.4f}")
print(f"RMSE (train) : {rmse_train:.4f}")

print("\n")

print("Cross-validation : \n", cross_validation_r2)
print("\nCross-validation mean on r2 : ", cross_validation_r2.mean().round(2))
print("Cross-validation mean on mse : ", fabs(cross_validation_mse.mean().round(2)))
print("Cross-validation mean on mae : ", fabs(cross_validation_mae.mean().round(2)))

print(f"\nDifference is {round((((fabs(cross_validation_r2.mean().round(2)-fabs(cross_validation_mse.mean().round(2)))/2)+fabs((fabs(cross_validation_mse.mean().round(2))-fabs(cross_validation_mae.mean().round(2))))/2)/2) , 3)} which is too small, so the model is quite efficient.")