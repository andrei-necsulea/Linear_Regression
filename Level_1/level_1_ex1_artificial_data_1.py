from matplotlib.pyplot import title
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np

#This example is not correct because:
#zg is quadratic which leads the model to approximate something nonlinear
#zg must be something gaussian, must lead and maintain linearity of the model
#if wanna keep zg quadratic, I might be use other models for prediction
#See "level_1_ex1_artificial_data_2.py" for correct implementation

x = np.linspace(-250000, 1000000, 10).reshape(-1, 1)
zg = x**2 - 2*x

y = 3*x + 4 + zg

lr = LinearRegression()
lr.fit(x, y)

print("\nCoefficients are : " , lr.coef_)
print("\nIntercept is : ", lr.intercept_)
print("\nPrediction is : ", lr.predict(x))

fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(10, 5))

ax1.plot(x, y)
ax1.plot(x, lr.predict(x))
ax1.legend(['Actual','Prediction'],loc='best')

ax2.scatter(x, y)
ax2.plot(x, lr.predict(x))
ax2.legend(['Actual','Prediction'],loc='best')

ax1.ticklabel_format(style='sci', scilimits=(0,0), useMathText=True)
ax2.ticklabel_format(style='sci', scilimits=(0,0), useMathText=True)
fig.suptitle("Linear Regression : y = 3x + 4 + noise", fontsize=14)

plt.show()