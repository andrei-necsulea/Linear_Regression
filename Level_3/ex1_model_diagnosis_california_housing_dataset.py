from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt
from scipy.stats import probplot

dataset=fetch_california_housing()

X=dataset.data
y=dataset.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

residuals = y_test - y_pred

fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(16, 4))

ax1.scatter(y_pred, residuals, label='residuals')
ax1.plot(y_pred, [0]*len(y_pred), color='red', label='prediction')
ax1.set_title('Residuals vs Predicted')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Residuals')
ax1.grid(alpha=0.3)
ax1.legend()

ax2.hist(residuals, bins=30, label='residuals', color='violet')
ax2.set_title('Histogram of Residuals')
ax2.set_xlabel('Residual')
ax2.set_ylabel('Count')
ax2.grid(alpha=0.3)
ax2.legend()

probplot(residuals, dist='norm', plot=ax3)
ax3.set_title('Q-Q Plot (Residuals)')
ax3.grid(alpha=0.3)
ax3.legend(labels=['residuals','prediction'])

ax4.scatter(X_test[:,0], residuals, label='residuals')
ax4.plot(X_test[:, 0], [0]*len(X_test[:, 0]), color='red', label='prediction')
ax4.set_title('Residuals vs MedInc')
ax4.set_xlabel('MedInc (test)')
ax4.set_ylabel('Residuals')
ax4.grid(alpha=0.3)
ax4.legend()

plt.show()