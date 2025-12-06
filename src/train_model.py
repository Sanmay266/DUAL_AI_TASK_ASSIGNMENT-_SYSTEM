# ================================================
# src/model_train.py
# Enhanced Version with Ensemble Learning & Balancing
# ================================================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import RandomOverSampler

# ==== Paths ====
BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "../data/synthetic_tasks_assignment_v4.xlsx")
OUT_DIR = os.path.join(BASE_DIR, "../outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("📂 Loading dataset...")

# ==== Load Dataset ====
try:
    df = pd.read_excel(DATA_PATH)
except Exception as e:
    raise FileNotFoundError(f"❌ Error loading dataset: {e}")

# ==== Column Detection ====
task_col = None
for col in df.columns:
    if 'task' in col.lower():
        task_col = col
        break

if not task_col:
    raise KeyError("❌ No task-related column found in dataset!")

if 'assigned_user' not in df.columns:
    raise KeyError("❌ 'assigned_user' column missing!")

print(f"🧩 Using column '{task_col}' as task text")

# ==== Features & Labels ====
X = df[task_col].astype(str)
y = df['assigned_user'].astype(str)

# ==== Encode Labels ====
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# ==== TF-IDF Vectorization (Rich Features) ====
print("🧠 Extracting text features with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 3),
    stop_words='english',
    sublinear_tf=True
)
X_vec = vectorizer.fit_transform(X)

# ==== Handle Imbalance ====
print("⚖️ Balancing dataset...")
ros = RandomOverSampler(random_state=42)
X_res, y_res = ros.fit_resample(X_vec, y_encoded)

# ==== Train-Test Split ====
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# ==== Ensemble Model ====
print("🧩 Training Ensemble Model...")
rf = RandomForestClassifier(n_estimators=200, random_state=42)
gb = GradientBoostingClassifier(random_state=42)
lr = LogisticRegression(max_iter=1000)

model = VotingClassifier(
    estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
    voting='soft'
)

model.fit(X_train, y_train)

# ==== Evaluate ====
print("📊 Evaluating Model...")
accuracy = model.score(X_test, y_test)
scores = cross_val_score(model, X_res, y_res, cv=5)
cv_mean, cv_std = scores.mean(), scores.std()

print(f"✅ Base Ensemble Accuracy: {accuracy:.3f}")
print(f"✅ Cross-validation Accuracy: {cv_mean:.3f} ± {cv_std:.3f}")

# ==== Save Models ====
print("💾 Saving models and encoders...")
joblib.dump(model, os.path.join(OUT_DIR, "trained_model.pkl"))
joblib.dump(vectorizer, os.path.join(OUT_DIR, "vectorizer.pkl"))
joblib.dump(label_encoder, os.path.join(OUT_DIR, "label_encoder.pkl"))

print(f"📁 All files saved to: {OUT_DIR}")

# ==== Feature Importance (optional) ====
if hasattr(rf, 'feature_importances_'):
    importances = rf.feature_importances_
    top_indices = np.argsort(importances)[-10:]
    top_features = [vectorizer.get_feature_names_out()[i] for i in top_indices]
    print("🔥 Top Important Features:", top_features)

print("🎉 Training Complete!")
# ==== Save Trained Components ====
print("💾 Saving model and vectorizer...")

OUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

import joblib
joblib.dump(model, os.path.join(OUT_DIR, "task_assignment_model.pkl"))
joblib.dump(vectorizer, os.path.join(OUT_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(label_encoder, os.path.join(OUT_DIR, "label_encoder.pkl"))

print("✅ Model, Vectorizer, and Encoder saved successfully to outputs/")
