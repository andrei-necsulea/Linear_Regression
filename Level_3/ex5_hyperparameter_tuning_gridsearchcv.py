import math

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

# --------- 1) Data ---------
data = fetch_california_housing()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------- 2) Pipelines + grids ---------
ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(max_iter=20000))])
lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=20000))])
enet_pipe  = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000))])

ridge_grid = {"model__alpha": np.logspace(-3, 3, 13)}               # 0.001 ... 1000
lasso_grid = {"model__alpha": np.logspace(-5, 0, 11)}                # 1e-5 ... 1
enet_grid  = {"model__alpha": np.logspace(-4, 1, 10),               # 1e-4 ... 10
              "model__l1_ratio": np.linspace(0.1, 0.9, 9)}          # mix L1/L2

def run_grid(name, pipe, grid, Xtr, ytr):
    gs = GridSearchCV(
        pipe, grid, cv=5, scoring="r2", n_jobs=-1, return_train_score=False
    )
    gs.fit(Xtr, ytr)
    print(f"\n=== {name} ===")
    print("Best params:", gs.best_params_)
    print("Best CV R² :", f"{gs.best_score_:.4f}")
    return gs

ridge_gs = run_grid("Ridge", ridge_pipe, ridge_grid, X_train, y_train)
lasso_gs = run_grid("Lasso", lasso_pipe, lasso_grid, X_train, y_train)
enet_gs  = run_grid("ElasticNet", enet_pipe, enet_grid, X_train, y_train)

# --------- 3) Evaluate on TEST ---------
def evaluate(name, fitted_estimator, Xte, yte):
    y_pred = fitted_estimator.predict(Xte)
    r2   = r2_score(yte, y_pred)
    mae  = mean_absolute_error(yte, y_pred)
    rmse = math.sqrt(mean_squared_error(yte, y_pred))
    print(f"{name:>12} | R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f}")
    return y_pred

print("\n--- Test performance ---")
y_pred_ridge = evaluate("Ridge(best)",     ridge_gs.best_estimator_, X_test, y_test)
y_pred_lasso = evaluate("Lasso(best)",     lasso_gs.best_estimator_, X_test, y_test)
y_pred_enet  = evaluate("ElasticNet(best)", enet_gs.best_estimator_, X_test, y_test)

# --------- 4) Extra: coeficienți (după scalare) ---------
ridge_coef = ridge_gs.best_estimator_.named_steps["model"].coef_
lasso_coef = lasso_gs.best_estimator_.named_steps["model"].coef_
enet_coef  = enet_gs.best_estimator_.named_steps["model"].coef_

print("\nNon-zero coefs  |  total 8 features")
print(f"  Ridge     : {np.count_nonzero(ridge_coef)}/8")
print(f"  Lasso     : {np.count_nonzero(lasso_coef)}/8")
print(f"  ElasticNet: {np.count_nonzero(enet_coef)}/8")

# (opțional) vezi perechea (feature, coeficient) pentru modelul câștigător:
winner = ridge_gs  # sau lasso_gs, enet_gs – în funcție de ce iese mai bine
w_coefs = winner.best_estimator_.named_steps["model"].coef_
print("\nCoeficienți (", type(winner.best_estimator_.named_steps['model']).__name__, "):")
for f, c in zip(feature_names, w_coefs):
    print(f"{f:>10} : {c: .4f}")