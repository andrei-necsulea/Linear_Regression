from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np

# 1) Date
data = fetch_california_housing()

X = data.data
y = data.target

feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2) RFECV
lr = LinearRegression()
selector = RFECV(lr, step=1, cv=5, scoring="r2", n_jobs=-1)
selector.fit(X_train, y_train)

# 3) Rezultate
print("Număr optim de features ales de RFECV:", selector.n_features_)
selected_feats = [f for f, keep in zip(feature_names, selector.support_) if keep]
print("Feature-urile selectate:", selected_feats)

# 4) Plot scor CV vs număr de features
plt.figure(figsize=(7,5))

scores = selector.cv_results_["mean_test_score"]

x = np.arange(1, len(scores) + 1)
plt.plot(x, scores, marker="o")

plt.xlabel("Număr de feature-uri păstrate")
plt.ylabel("Mean R² (CV)")
plt.title("RFECV - Scor R² în funcție de numărul de features")
plt.grid(alpha=0.3)
plt.show()

# 5) Bar chart cu coeficienți doar pentru features selectate
coef_selected = selector.estimator_.coef_
x = np.arange(len(selected_feats))

plt.figure(figsize=(8,5))
plt.bar(x, coef_selected)
plt.xticks(x, selected_feats, rotation=45, ha="right")
plt.title("Coeficienții (LinearRegression) pentru features selectate de RFECV")
plt.axhline(0, color="red", lw=1)
plt.tight_layout()
plt.show()