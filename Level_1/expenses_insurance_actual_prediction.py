import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('insurance.csv')

print(df.head())

print(df.shape)

print(df.info())

print(df.isnull().sum())

df['age'].hist(bins = 50)
plt.show()

print(df['age'].value_counts())

print(df['age'].max())

print(df['age'].describe())

print(df['bmi'].describe())

df['bmi'].hist()
plt.show()

print(df['children'].value_counts())

df['expenses'].hist()
plt.show()

df['sex_numeric'] = df['sex'].map({'female':0,'male':1})
df['smoker_numeric'] = df['smoker'].map({'yes':1,'no':0})
df['region_numeric'] = df['region'].map({'southwest':1,'southeast':2,'northwest':3,'northeast':4})

print(df[['sex', 'sex_numeric']])

df.drop(columns = ['sex', 'smoker', 'region'], inplace=True)

print(df.head())

corr = df.corr()
sns.heatmap(corr, annot=True)
plt.show()

#Standardization of Data

from sklearn.preprocessing import StandardScaler

scale = ['age', 'bmi', 'children', 'region_numeric']
scaler = StandardScaler()
df[scale] = scaler.fit_transform(df[scale])

print(df.head())

y = df['expenses']
X = df.drop(columns = ['expenses'])

print(X.head())

#Split-uim datele pt alg de machine learning, 80% train, 20% test

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print(df.shape)
print(X_train.shape)
print(X_test.shape)

print(y_train.shape)
print(y_test.shape)

#Linear Regression

from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

print(lr.score(X_test, y_test))
#coeficientii( vector de coef, reprez pantele fiecarei var independente)
print(lr.coef_)
#interceptul = termenul liber al modelului de rgresie liniara
#practic, valoarea prezisa de model atunci cand inputurile sunt 0
#(sau val cea mai mica a modelului)
#interceptul permite modelului sa se ridice sau sa coboare pe axa y
print(lr.intercept_)

#Facem predictiile pt model sa comparam actual versus model
y_pred = lr.predict(X_test)

plt.figure(figsize = (10, 8))

c = [i for i in range(1, len(X_test.index) + 1, 1)]

plt.plot(c, y_test, color = 'blue', linestyle = '-')
plt.plot(c, y_pred, color = 'red', linestyle = '-')
plt.suptitle("Actual vs Predicted", fontsize = 20)
plt.xlabel('index')
plt.legend(['Actual', 'Predicted'], loc = 'best')

plt.show()

#Comparam metricile actual si predicted

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print('MSE:', mse)
print('MAE:', mae)
print('R2:', r2)

#Printam rezultatele finale actual vs predicted:

X_test['predicted_expenses'] = y_pred
X_test['actual_expenses'] = y

X_test['error'] = X_test['actual_expenses'] - X_test['predicted_expenses']

print(X_test[['predicted_expenses' , 'actual_expenses' , 'error']])