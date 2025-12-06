# src/classification_report_chart.py
# --- Precision, Recall, F1-score Report ---
import pandas as pd
from sklearn.metrics import classification_report
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Read simulated results
csv_path = os.path.join(OUT_DIR, "evaluation_modes_results.csv")
df = pd.read_csv(csv_path)

# Generate classification report for Gemini
report = classification_report(df["true_user"], df["gemini_user"], zero_division=0)
print("📊 Gemini Model - Classification Report:\n")
print(report)

# Save report to text file
report_path = os.path.join(OUT_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write(report)

print(f"✅ Report saved to: {report_path}")
