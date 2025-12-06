# src/preprocess.py
import os, re, pickle
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack, csr_matrix
import joblib

# ---- Directories ----
DATA_DIR = os.path.join(os.path.dirname(__file__), "../data")
OUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- Params ----
excel_path = os.path.join(DATA_DIR, "task_assignment_dataset.xlsx")

# ---- Load sheets ----
tasks = pd.read_excel(excel_path, sheet_name="tasks")
users = pd.read_excel(excel_path, sheet_name="users")
assignments = pd.read_excel(excel_path, sheet_name="assignments")

# ---- Merge datasets (task + assigned user) ----
df = tasks.merge(assignments, on="task_id").merge(users, left_on="assigned_user_id", right_on="user_id")

# ---- Normalize column names ----
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

# ---- Text cleaning (task descriptions) ----
def clean_text(s):
    if pd.isna(s): return ""
    s = str(s).lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

df["task_clean"] = df["task_description"].apply(clean_text)

# ---- Numeric columns ----
num_cols = ["exp_years", "availability"]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(df[c].median())

# ---- Categorical columns ----
cat_cols = ["role", "domain", "complexity"]
for c in cat_cols:
    df[c] = df[c].fillna("Unknown").astype(str)

# ---- One-hot encode categorical ----
df_onehot = pd.get_dummies(df[cat_cols], prefix=cat_cols, drop_first=False)

# ---- Scale numeric ----
scaler = StandardScaler()
scaled_nums = scaler.fit_transform(df[num_cols])
scaled_nums = csr_matrix(scaled_nums)

# ---- TF-IDF on task description ----
tfidf = TfidfVectorizer(max_features=500)
tfidf_mat = tfidf.fit_transform(df["task_clean"].tolist())

# ---- Assemble final feature matrix ----
X = hstack([tfidf_mat, csr_matrix(df_onehot.values), scaled_nums], format="csr")

# ---- Labels (predict role for now) ----
y = df["role"].astype("category").cat.codes
role_map = dict(enumerate(df["role"].astype("category").cat.categories))

# ---- Train/test split ----
X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df, test_size=0.5, random_state=42, stratify=y
)

# ---- Save artifacts ----
joblib.dump((X_train, y_train), os.path.join(OUT_DIR, "train_Xy.joblib"))
joblib.dump((X_test, y_test), os.path.join(OUT_DIR, "test_Xy.joblib"))
df.to_csv(os.path.join(OUT_DIR, "merged_cleaned.csv"), index=False)
pickle.dump(tfidf, open(os.path.join(OUT_DIR, "tfidf.pkl"), "wb"))
pickle.dump(scaler, open(os.path.join(OUT_DIR, "scaler.pkl"), "wb"))
pickle.dump(role_map, open(os.path.join(OUT_DIR, "role_map.pkl"), "wb"))

print("✅ Preprocessing complete. Files saved to:", OUT_DIR)
