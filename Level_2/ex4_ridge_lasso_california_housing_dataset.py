from math import sqrt
import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error,mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing

dataset = fetch_california_housing()

X = dataset.data
y = dataset.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

#____________________________________________________________________
#Ridge model
ridge_pipe = Pipeline([('scaler', StandardScaler()),
                       ('ridge', RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]))])
ridge_pipe.fit(X_train, y_train)

y_pred_ridge_test = ridge_pipe.predict(X_test)
y_pred_ridge_train = ridge_pipe.predict(X_train)

#Lasso model
lasso_pipe = Pipeline([('scaler', StandardScaler()),
                       ('lasso', LassoCV(alphas=[0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]))])
lasso_pipe.fit(X_train, y_train)

y_pred_lasso_test = lasso_pipe.predict(X_test)
y_pred_lasso_train = lasso_pipe.predict(X_train)
#________________________________________________________________

y_pred_test = lr.predict(X_test)
y_pred_train = lr.predict(X_train)

#Linear
#For test
r2_test = lr.score(X_test, y_test)
rmse_test = sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)

#For train
r2_train = lr.score(X_train, y_train)
rmse_train = sqrt(mean_squared_error(y_train, y_pred_train))
mae_train = mean_absolute_error(y_train, y_pred_train)


#Ridge
#For test
r2_ridge_test = ridge_pipe.score(X_test, y_test)
rmse_ridge_test = sqrt(mean_squared_error(y_test, y_pred_ridge_test))
mae_ridge_test = mean_absolute_error(y_test, y_pred_ridge_test)


#For train
r2_ridge_train = ridge_pipe.score(X_train, y_train)
rmse_ridge_train = sqrt(mean_squared_error(y_train, y_pred_ridge_train))
mae_ridge_train = mean_absolute_error(y_train, y_pred_ridge_train)

#Lasso
#For test
r2_lasso_test = lasso_pipe.score(X_test, y_test)
rmse_lasso_test = sqrt(mean_squared_error(y_test, y_pred_lasso_test))
mae_lasso_test = mean_absolute_error(y_test, y_pred_lasso_test)

#For train
r2_lasso_train = lasso_pipe.score(X_train, y_train)
rmse_lasso_train = sqrt(mean_squared_error(y_train, y_pred_lasso_train))
mae_lasso_train = mean_absolute_error(y_train, y_pred_lasso_train)

print("\nLinear Regression\n")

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

print("_______________________________________")

print("\nRidge Regression\n")

print('Coefficients : \n', ridge_pipe.named_steps["ridge"].coef_)

print("\n")

print('Intercept : \n', ridge_pipe.named_steps["ridge"].intercept_)

print("\n")

print(f"R² (test) : {r2_ridge_test:.4f}")
print(f"MAE (test) : {mae_ridge_test:.4f}")
print(f"RMSE (test) : {rmse_ridge_test:.4f}")

print("\n")

print(f"R² (train) : {r2_ridge_train:.4f}")
print(f"MAE (train) : {mae_ridge_train:.4f}")
print(f"RMSE (train) : {rmse_ridge_train:.4f}")

print("_______________________________________")

print("\nLasso Regression\n")

print('Coefficients : \n', lasso_pipe.named_steps["lasso"].coef_)

print("\n")

print('Intercept : \n', lasso_pipe.named_steps["lasso"].intercept_)

print("\n")

print(f"R² (test) : {r2_lasso_test:.4f}")
print(f"MAE (test) : {mae_lasso_test:.4f}")
print(f"RMSE (test) : {rmse_lasso_test:.4f}")

print("\n")

print(f"R² (train) : {r2_lasso_train:.4f}")
print(f"MAE (train) : {mae_lasso_train:.4f}")
print(f"RMSE (train) : {rmse_lasso_train:.4f}")

print("_______________________________________")

names = dataset.feature_names   # ['MedInc', 'HouseAge', 'AveRooms', ...]
x = np.arange(len(names))

fig = plt.figure(figsize = (14,8))

gs = fig.add_gridspec(ncols = 3, nrows = 2, height_ratios=[1, 1.2])

ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[0,2])
ax4 = fig.add_subplot(gs[1,:])

coef_list = [lr.coef_, ridge_pipe.named_steps["ridge"].coef_, lasso_pipe.named_steps["lasso"].coef_]
color_list = ['blue', 'red', 'green']
labels_list = ['Linear Regression', 'Ridge Regression', 'Lasso Regression']

ax1.scatter(x, lr.coef_, color='blue', label='Linear Regression')
ax2.scatter(x, ridge_pipe.named_steps["ridge"].coef_, color='red', label='Ridge Regression')
ax3.scatter(x, lasso_pipe.named_steps["lasso"].coef_, color='green', label='Lasso Regression', alpha=0.4)


for elem, color_elem, label_elem in zip(coef_list, color_list, labels_list):
    if color_elem == 'green':
        ax4.plot(x, elem, color=color_elem, label=label_elem, alpha=0.4, linewidth=3, marker='o', linestyle='--')
    else:
        ax4.plot(x, elem, color=color_elem, label=label_elem, marker='o', alpha=0.4, linewidth=3)

fig.suptitle('Linear vs. Ridge vs. Lasso Coefficients')

ax4.legend()
plt.show()