# compare_baseline_vs_tuned.py
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
import math

# ---------------- Data ----------------
data = fetch_california_housing()
X, y = data.data, data.target
feature_names = data.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def evaluate(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    y_pred = model.predict(Xte)
    r2   = r2_score(yte, y_pred)
    mae  = mean_absolute_error(yte, y_pred)
    rmse = math.sqrt(mean_squared_error(yte, y_pred))
    print(f"{name:>16} | R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f}")
    return y_pred, r2, mae, rmse

print("\n=== Baseline vs Tuned Models (California Housing) ===")

# ---------------- Baseline ----------------
baseline = LinearRegression()
_, r2_bl, mae_bl, rmse_bl = evaluate("Linear (baseline)", baseline, X_train, X_test, y_train, y_test)

# ---------------- Tuned models (GridSearch) ----------------
ridge_pipe = Pipeline([("scaler", StandardScaler()), ("model", Ridge(max_iter=20000))])
lasso_pipe = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=20000))])
enet_pipe  = Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000))])

ridge_grid = {"model__alpha": np.logspace(-3, 3, 13)}          # 0.001 ... 1000
lasso_grid = {"model__alpha": np.logspace(-5, 0, 11)}          # 1e-5 ... 1
enet_grid  = {"model__alpha": np.logspace(-4, 1, 10),          # 1e-4 ... 10
              "model__l1_ratio": np.linspace(0.1, 0.9, 9)}     # mix L1/L2

def fit_grid(name, pipe, grid):
    gs = GridSearchCV(pipe, grid, cv=5, scoring="r2", n_jobs=-1, return_train_score=False)
    gs.fit(X_train, y_train)
    print(f"\n{name} — best params: {gs.best_params_}, best CV R²: {gs.best_score_:.4f}")
    return gs.best_estimator_

ridge_best = fit_grid("Ridge", ridge_pipe, ridge_grid)
lasso_best = fit_grid("Lasso", lasso_pipe, lasso_grid)
enet_best  = fit_grid("ElasticNet", enet_pipe, enet_grid)

# ---------------- Test evaluation ----------------
print("\n--- Test performance ---")
_, r2_r, mae_r, rmse_r   = evaluate("Ridge (best)",     ridge_best, X_train, X_test, y_train, y_test)
_, r2_l, mae_l, rmse_l   = evaluate("Lasso (best)",     lasso_best, X_train, X_test, y_train, y_test)
_, r2_e, mae_e, rmse_e   = evaluate("ElasticNet(best)", enet_best,  X_train, X_test, y_train, y_test)

# ---------------- Small summary ----------------
def arrow(curr, base):  # up/down markers
    return "↑" if curr > base else "↓" if curr < base else "≈"

print("\nSummary vs Baseline (R² / MAE / RMSE):")
print(f"  Ridge     : {r2_r:.4f}{arrow(r2_r, r2_bl)} / {mae_r:.4f}{arrow(-mae_r, -mae_bl)} / {rmse_r:.4f}{arrow(-rmse_r, -rmse_bl)}")
print(f"  Lasso     : {r2_l:.4f}{arrow(r2_l, r2_bl)} / {mae_l:.4f}{arrow(-mae_l, -mae_bl)} / {rmse_l:.4f}{arrow(-rmse_l, -rmse_bl)}")
print(f"  ElasticNet: {r2_e:.4f}{arrow(r2_e, r2_bl)} / {mae_e:.4f}{arrow(-mae_e, -mae_bl)} / {rmse_e:.4f}{arrow(-rmse_e, -rmse_bl)}")

# (opțional) vezi coeficienți ai modelului câștigător
winner = ridge_best  # schimbă dacă altul iese mai bun
coefs = winner.named_steps["model"].coef_
print("\nCoeficienți ai modelului câștigător:")
for f, c in zip(feature_names, coefs):
    print(f"{f:>10} : {c: .4f}")
