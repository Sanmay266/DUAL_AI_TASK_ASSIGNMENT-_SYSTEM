# src/train_model.py
import os, joblib
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Paths
OUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs")

# Load preprocessed train/test
X_train, y_train = joblib.load(os.path.join(OUT_DIR, "train_Xy.joblib"))
X_test, y_test = joblib.load(os.path.join(OUT_DIR, "test_Xy.joblib"))

# --- Train Logistic Regression ---
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# --- Save model ---
pickle.dump(model, open(os.path.join(OUT_DIR, "model.pkl"), "wb"))
print("✅ Model trained and saved to outputs/model.pkl")
