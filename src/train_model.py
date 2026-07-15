import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

train = pd.read_csv("data/processed/train.csv")
X_train = train.drop(columns=["won"])
y_train = train["won"]

# Baseline — left untuned on purpose, it's your comparison floor
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
joblib.dump(log_reg, "models/logistic_baseline.pkl")

# Random Forest — tuned via cross-validated random search
rf_params = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 8, None],
    "min_samples_leaf": [1, 5, 10, 20],
    "max_features": ["sqrt", "log2", 0.5],
}
rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=rf_params,
    n_iter=20, cv=5, scoring="f1", random_state=42, n_jobs=-1,
)
rf_search.fit(X_train, y_train)
rf = rf_search.best_estimator_
print("Best RF params:", rf_search.best_params_)
joblib.dump(rf, "models/random_forest.pkl")

# XGBoost — same treatment
xgb_params = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
}
xgb_search = RandomizedSearchCV(
    XGBClassifier(random_state=42),
    param_distributions=xgb_params,
    n_iter=20, cv=5, scoring="f1", random_state=42, n_jobs=-1,
)
xgb_search.fit(X_train, y_train)
xgb = xgb_search.best_estimator_
print("Best XGBoost params:", xgb_search.best_params_)
joblib.dump(xgb, "models/xgboost.pkl")

print("Training complete. Models saved to models/")