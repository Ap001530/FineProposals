import pandas as pd
import joblib
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

test = pd.read_csv("data/processed/test.csv")
X_test = test.drop(columns=["won"])
y_test = test["won"]

models = {
    "Logistic Regression": joblib.load("models/logistic_baseline.pkl"),
    "Random Forest": joblib.load("models/random_forest.pkl"),
    "XGBoost": joblib.load("models/xgboost.pkl"),
}

for name, model in models.items():
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))