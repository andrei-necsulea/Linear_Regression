from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np

# Still can be improved. So, I will take new domain of values for x
# and compute some metrics for testing the fit.
# Complete version in "level_1_ex1_artificial_data_3.py"

x = np.linspace(-250000, 1000000, 10).reshape(-1, 1)

rng = np.random.default_rng(42)
zg = rng.normal(0, 10000, size=x.shape)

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