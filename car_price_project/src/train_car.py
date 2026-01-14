import json
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# Utility
# -----------------------------------------------------------
def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return (
        r2_score(y_test, preds),
        mean_absolute_error(y_test, preds),
        np.sqrt(mean_squared_error(y_test, preds)),
        preds
    )


def np_to_py(o):
    """Convert numpy types to python types for JSON."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o

# -----------------------------------------------------------
# Load Dataset
# -----------------------------------------------------------
data_path = os.path.join("data", "synthetic_car_prices_20_features.csv")
df = pd.read_csv(data_path)

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

metrics_summary = {}

# Make output dirs
os.makedirs("figures", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------------------------------------
# Linear Regression
# -----------------------------------------------------------
pipe_lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
pipe_lr.fit(X_train, y_train)
r2, mae, rmse, preds_lr = evaluate(pipe_lr, X_test, y_test)
metrics_summary["linear_regression"] = {"R2": r2, "MAE": mae, "RMSE": rmse}

plt.scatter(y_test, preds_lr)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Linear Regression: Pred vs Actual")
plt.savefig("figures/pred_vs_actual_linear.png")
plt.close()

# -----------------------------------------------------------
# Lasso Regression
# -----------------------------------------------------------
pipe_lasso = Pipeline([("scaler", StandardScaler()), ("lasso", Lasso())])
grid_lasso = GridSearchCV(pipe_lasso, {"lasso__alpha": [0.1, 1, 10, 50]}, cv=3)
grid_lasso.fit(X_train, y_train)

r2, mae, rmse, _ = evaluate(grid_lasso, X_test, y_test)
metrics_summary["lasso_regression"] = {
    "best_alpha": int(grid_lasso.best_params_["lasso__alpha"]),
    "R2": r2,
    "MAE": mae,
    "RMSE": rmse,
}

pd.Series(
    grid_lasso.best_estimator_.named_steps["lasso"].coef_,
    index=X.columns
).to_csv("outputs/lasso_coefficients.csv")

# -----------------------------------------------------------
# Ridge Regression
# -----------------------------------------------------------
pipe_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())])
grid_ridge = GridSearchCV(pipe_ridge, {"ridge__alpha": [0.1, 1, 2, 5, 10]}, cv=3)
grid_ridge.fit(X_train, y_train)

r2, mae, rmse, _ = evaluate(grid_ridge, X_test, y_test)
metrics_summary["ridge_regression"] = {
    "best_alpha": int(grid_ridge.best_params_["ridge__alpha"]),
    "R2": r2,
    "MAE": mae,
    "RMSE": rmse,
}

pd.Series(
    grid_ridge.best_estimator_.named_steps["ridge"].coef_,
    index=X.columns
).to_csv("outputs/ridge_coefficients.csv")

# -----------------------------------------------------------
# SVR
# -----------------------------------------------------------
pipe_svr = Pipeline([("scaler", StandardScaler()), ("svr", SVR())])
param_svr = {"svr__C": [10, 100, 1000], "svr__epsilon": [10, 100, 1000]}
grid_svr = GridSearchCV(pipe_svr, param_svr, cv=3)
grid_svr.fit(X_train, y_train)

r2, mae, rmse, preds_svr = evaluate(grid_svr, X_test, y_test)
metrics_summary["svr"] = {
    "best_params": {k: np_to_py(v) for k, v in grid_svr.best_params_.items()},
    "R2": r2,
    "MAE": mae,
    "RMSE": rmse,
}

plt.scatter(y_test, preds_svr)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("SVR: Pred vs Actual")
plt.savefig("figures/pred_vs_actual_svr.png")
plt.close()

# -----------------------------------------------------------
# PCA + Linear
# -----------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

lin = LinearRegression().fit(X_train_pca, y_train)
preds = lin.predict(X_test_pca)

metrics_summary["pca_linear_regression"] = {
    "n_components": int(pca.n_components_),
    "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    "R2": r2_score(y_test, preds),
    "MAE": mean_absolute_error(y_test, preds),
    "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
}

plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.title("PCA Scree Plot")
plt.xlabel("Components")
plt.ylabel("Explained Variance")
plt.savefig("figures/pca_scree.png")
plt.close()

# -----------------------------------------------------------
# PCA + SVR
# -----------------------------------------------------------
pipe_pca_svr = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),
    ("svr", SVR())
])
params_svr_pca = {"svr__C": [10, 100], "svr__epsilon": [100, 1000]}
grid_pca_svr = GridSearchCV(pipe_pca_svr, params_svr_pca, cv=3)
grid_pca_svr.fit(X_train, y_train)

preds = grid_pca_svr.predict(X_test)
metrics_summary["pca_svr"] = {
    "best_params": {k: np_to_py(v) for k, v in grid_pca_svr.best_params_.items()},
    "n_components": int(grid_pca_svr.best_estimator_.named_steps["pca"].n_components_),
    "R2": r2_score(y_test, preds),
    "MAE": mean_absolute_error(y_test, preds),
    "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
}

# -----------------------------------------------------------
# Save JSON
# -----------------------------------------------------------
with open("outputs/metrics_summary.json", "w") as f:
    json.dump(metrics_summary, f, indent=4, default=np_to_py)

print("🎉 Done! Results saved to figures/ and outputs/")
