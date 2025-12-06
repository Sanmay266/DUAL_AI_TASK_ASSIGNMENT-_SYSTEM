# src/confusion_matrix_chart.py
# --- Confusion Matrix Visualization ---
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Read simulated results
csv_path = os.path.join(OUT_DIR, "evaluation_modes_results.csv")
df = pd.read_csv(csv_path)

# Create confusion matrix for Gemini (more accurate)
cm = confusion_matrix(df["true_user"], df["gemini_user"], labels=df["true_user"].unique())

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=df["true_user"].unique())
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Gemini Model - Confusion Matrix")

cm_path = os.path.join(OUT_DIR, "confusion_matrix_chart.png")
plt.tight_layout()
plt.savefig(cm_path)
plt.show()

print(f"✅ Confusion matrix chart saved to: {cm_path}")
