import pandas as pd
import numpy as np
import joblib
import shap

test = pd.read_csv("data/processed/test.csv")
X_test = test.drop(columns=["won"])

for name, path in [("Random Forest", "models/random_forest.pkl"), ("XGBoost", "models/xgboost.pkl")]:
    model = joblib.load(path)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # different shap/model versions return this shape differently — normalize it
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif np.ndim(shap_values) == 3:
        shap_values = shap_values[:, :, 1]

    importance = pd.Series(
        np.abs(shap_values).mean(axis=0), index=X_test.columns
    ).sort_values(ascending=False)

    print(f"\n=== {name} SHAP Feature Importance ===")
    print(importance)