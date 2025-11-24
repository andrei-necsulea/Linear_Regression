import pandas as pd
import numpy as np

df = pd.read_csv("50_Startups.xls")

print("\n")
print(df.head())
print("\n")

print('Nr. of Uniques for every col are : ')
print(df.nunique())

print("\n")
print("Unique of State is : ")
print(df['State'].unique())

###Encoding###

df = pd.get_dummies(df, columns=["State"], drop_first=False)
print("\n")
print(df.head())
print("\n")

df.info()
print("\n")

X = df.drop(columns=["Profit"])
y = df['Profit']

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

from sklearn.neighbors import KNeighborsRegressor

knn = KNeighborsRegressor()

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

metrics(y_test, y_pred)
print("\n")

print("Profit mean : ", df['Profit'].mean())
print("\n")
print("Standard Deviation of mean : ", df['Profit'].std())
print("\n")
print("Describe of mean : \n", df['Profit'].describe())
print("\n")

mae_list = []
mse_list = []
rmse_list = []
r2_list = []
mape_list = []

for k in range(1, 20):
  knn = KNeighborsRegressor(n_neighbors = k, weights = 'distance', p =1)
  knn.fit(X_train, y_train)
  y_pred = knn.predict(X_test)

  mae_list.append(mean_absolute_error(y_test, y_pred))
  mse_list.append(mean_squared_error(y_test, y_pred))
  rmse_list.append(root_mean_squared_error(y_test, y_pred))
  r2_list.append(r2_score(y_test, y_pred))
  mape_list.append(mean_absolute_percentage_error(y_test, y_pred))

for i, k in enumerate(range(1, 20)):
  print('K: ', k+1)
  print('MAE: ', mae_list[i])
  print('MSE: ', mse_list[i])
  print('RMSE: ', rmse_list[i])
  print('R2: ', r2_list[i])
  print('MAPE: ', mape_list[i])

knn = KNeighborsRegressor()
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("\n")
metrics(y_test, y_pred)
print("\n")

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

metrics(y_test, y_pred)
print("\n")