import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

df = pd.read_csv('employee_data.csv')

print("\n")
print(df.head())
print("\n")

print("\n")
print(df.info())
print("\n")

print("\n")
print(df['Position'].unique())
print("\n")

###Encoding###

df = pd.get_dummies(df, columns=['Position', 'Gender'], drop_first=False)

print("\n")
print(df.head())
print("\n")

print("\n")
print(df.info())
print("\n")

X = df.drop('Salary', axis=1)
y = df['Salary']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error, root_mean_squared_error, mean_absolute_error

def metrics(y_test, y_pred):
  mse = mean_squared_error(y_test, y_pred)
  rmse = np.sqrt(mse)
  r2 = r2_score(y_test, y_pred)
  mape = mean_absolute_percentage_error(y_test, y_pred)
  print('MSE: ', mse)
  print('RMSE: ', rmse)
  print('R2: ', r2)
  print('MAPE: ', mape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.svm import SVR

svr = SVR()
svr.fit(X_train, y_train)
y_pred_svr = svr.predict(X_test)
print("SVR metrics : \n")
metrics(y_test, y_pred_svr)
print("\n")

from sklearn.neighbors import KNeighborsRegressor

knn = KNeighborsRegressor()
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
print("KNN metrics : \n")
metrics(y_test, y_pred_knn)
print("\n")

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("Linear Regression metrics : \n")
metrics(y_test, y_pred_lr)
print("\n")

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor()
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
print("Random Forest metrics : \n")
metrics(y_test, y_pred_rf)
print("\n")

from sklearn.model_selection import GridSearchCV

gscv = GridSearchCV(SVR(), param_grid={'C': np.logspace(0, 2, 20)})
gscv.fit(X_train, y_train)
y_pred_gscv = gscv.predict(X_test)
print("GridSearchCV metrics : \n")
metrics(y_test, y_pred_gscv)
print("\n")

from sklearn.linear_model import PoissonRegressor

pr = PoissonRegressor()
pr.fit(X_train, y_train)
y_pred_pr = pr.predict(X_test)
print("Poisson regression metrics : \n")
metrics(y_test, y_pred_pr)
print("\n")

from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor()
gbr.fit(X_train, y_train)
y_pred_gbr = gbr.predict(X_test)
print("Gradient Boosting metrics : \n")
metrics(y_test, y_pred_gbr)
print("\n")


from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV

ridge = Ridge()
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)
print("Ridge metrics : \n")
metrics(y_test, y_pred_ridge)
print("\n")

lasso = Lasso()
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)
print("Lasso metrics : \n")
metrics(y_test, y_pred_lasso)
print("\n")

en = ElasticNet()
en.fit(X_train, y_train)
y_pred_en = en.predict(X_test)
print("Elastic net metrics : \n")
metrics(y_test, y_pred_en)
print("\n")

encv = ElasticNetCV()
encv.fit(X_train, y_train)
y_pred_en_cv = encv.predict(X_test)
print("Elastic Net CV metrics : \n")
metrics(y_test, y_pred_en_cv)
print("\n")

ridgecv = RidgeCV()
ridgecv.fit(X_train, y_train)
y_pred_ridge_cv = ridgecv.predict(X_test)
print("RidgeCV metrics : \n")
metrics(y_test, y_pred_ridge_cv)
print("\n")

lassocv = LassoCV()
lassocv.fit(X_train, y_train)
y_pred_lasso_cv = lassocv.predict(X_test)
print("LassoCV metrics : \n")
metrics(y_test, y_pred_lasso_cv)
print("\n")