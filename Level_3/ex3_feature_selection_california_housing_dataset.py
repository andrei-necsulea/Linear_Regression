# Ex4 – Feature Selection (California Housing)
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.feature_selection import RFE
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import math

# 1) Date + split
data = fetch_california_housing()

X = data.data
y = data.target

feature_names = data.feature_names  # ['MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def eval_model(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    r2 = r2_score(yte, pred)
    mae = mean_absolute_error(yte, pred)
    rmse = math.sqrt(mean_squared_error(yte, pred))
    print(f"{name:>20} | R²={r2:.4f} | MAE={mae:.4f} | RMSE={rmse:.4f}")
    return r2, mae, rmse

print("\n=== Baseline & Feature Selection ===\n")

# 2) Baseline: LinearRegression pe toate feature-urile
baseline = LinearRegression()
eval_model("Baseline (all feats)", baseline, X_train, X_test, y_train, y_test)

# 3) LassoCV (Feature Selection + scalare în pipeline)
lasso_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso",  LassoCV(alphas=[0.0005, 0.001, 0.005, 0.01, 0.05, 0.1],
                       cv=5, random_state=42, max_iter=20000))
])
lasso_pipe.fit(X_train, y_train)

lasso = lasso_pipe.named_steps["lasso"]
alpha_ = lasso.alpha_
coefs  = lasso.coef_

selected_mask = coefs != 0
selected_feats_lasso = [f for f, keep in zip(feature_names, selected_mask) if keep]

print(f"\nLassoCV a ales alpha = {alpha_:.5f}")
print("Feature-uri păstrate de Lasso:", selected_feats_lasso if selected_feats_lasso else "(niciunul)")

# Model simplu doar cu feature-urile selectate de Lasso (re-antrenăm LinearRegression)
if any(selected_mask):
    X_train_lasso = X_train[:, selected_mask]
    X_test_lasso  = X_test[:, selected_mask]
    eval_model("Linear pe Lasso feats", LinearRegression(), X_train_lasso, X_test_lasso, y_train, y_test)
else:
    print("⚠️ Lasso a eliminat toate feature-urile pentru valorile date de alpha. Încearcă o grilă mai mică de alphas.")

# 4) RFE (Recursive Feature Elimination) cu LinearRegression – păstrăm TOP 5
rfe = RFE(estimator=LinearRegression(), n_features_to_select=5)
rfe.fit(X_train, y_train)
mask_rfe = rfe.support_
selected_feats_rfe = [f for f, keep in zip(feature_names, mask_rfe) if keep]
print("\nRFE (top 5) a păstrat:", selected_feats_rfe)

X_train_rfe = X_train[:, mask_rfe]
X_test_rfe  = X_test[:, mask_rfe]
eval_model("Linear pe RFE top5", LinearRegression(), X_train_rfe, X_test_rfe, y_train, y_test)

# 5) (opțional) Compară direct cu LinearRegression pe toate feat-urile dar scalat
#    (nu e necesar pentru LR, dar ajută când compari coeficienți cu modele regularizate)
# scaled_baseline = Pipeline([("scaler", StandardScaler()), ("lr", LinearRegression())])
# eval_model("Baseline (scaled all)", scaled_baseline, X_train, X_test, y_train, y_test)
