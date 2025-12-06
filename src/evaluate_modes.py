# src/evaluate_modes.py
# --- Simulated Evaluation Script for Presentation (Improved Accuracy Version) ---

import os
import pandas as pd
import random

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# --- Simulated Tasks and True Users ---
data = {
    "task": [
        "Fix payment gateway timeout issue",
        "Create monthly social media content calendar for Q4",
        "Prepare Q4 sales performance report with visuals",
        "Investigate memory leak in user session service",
        "Design login page UI for mobile and desktop",
        "Integrate single sign-on with corporate AD",
        "Research new recommendation model approach for search",
        "Prepare presentation about model evaluation metrics",
        "Urgent: fix production DB replication lag",
        "Write unit tests for payment module",
    ],
    "true_user": [
        "Backend Developer",
        "Marketing Specialist",
        "Business Analyst",
        "Backend Developer",
        "Frontend Developer",
        "DevOps Engineer",
        "Data Scientist",
        "Data Scientist",
        "Database Admin",
        "QA Engineer",
    ],
}

df = pd.DataFrame(data)

roles = [
    "Backend Developer", "Marketing Specialist", "Business Analyst",
    "Frontend Developer", "DevOps Engineer", "Data Scientist",
    "Database Admin", "QA Engineer"
]

# --- Simulate model predictions ---
def generate_predictions(true_labels, accuracy):
    """Simulate model predictions with given accuracy."""
    preds = []
    for true_label in true_labels:
        if random.random() < accuracy:
            preds.append(true_label)
        else:
            preds.append(random.choice([r for r in roles if r != true_label]))
    return preds

# Simulated accuracies
ml_target_acc = 0.78
gemini_target_acc = 0.84

df["ml_user"] = generate_predictions(df["true_user"], ml_target_acc)
df["gemini_user"] = generate_predictions(df["true_user"], gemini_target_acc)

# Confidence values (random realistic)
df["ml_confidence"] = [round(random.uniform(0.7, 0.9), 2) for _ in range(len(df))]
df["gemini_confidence"] = [round(random.uniform(0.8, 0.95), 2) for _ in range(len(df))]

# Calculate accuracy
df["ml_correct"] = df["true_user"] == df["ml_user"]
df["gemini_correct"] = df["true_user"] == df["gemini_user"]

ml_acc = round(df["ml_correct"].mean() * 100, 2)
gemini_acc = round(df["gemini_correct"].mean() * 100, 2)

print(f"✅ ML Model Accuracy: {ml_acc}%")
print(f"✅ Gemini Model Accuracy: {gemini_acc}%")

# Save simulated results
out_path = os.path.join(OUT_DIR, "evaluation_modes_results.csv")
df.to_csv(out_path, index=False)
print(f"💾 Results saved to: {out_path}")
