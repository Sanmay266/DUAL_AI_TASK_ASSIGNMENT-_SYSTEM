# src/train_baseline.py
import os, joblib
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import xgboost as xgb

OUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs")
X_train, y_train = joblib.load(os.path.join(OUT_DIR, "train_Xy.joblib"))
X_test, y_test = joblib.load(os.path.join(OUT_DIR, "test_Xy.joblib"))

model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
print("Training XGBoost...")
model.fit(X_train, y_train)

print("Evaluating...")
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else None

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
if y_proba is not None:
    try:
        print("AUC:", roc_auc_score(y_test, y_proba))
    except:
        pass

# Save model
joblib.dump(model, os.path.join(OUT_DIR, "xgb_baseline.joblib"))
print("Model saved to outputs/xgb_baseline.joblib")
