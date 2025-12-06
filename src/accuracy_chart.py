# src/accuracy_chart.py
# --- Accuracy Comparison Bar Chart ---
import pandas as pd
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# Read the simulated evaluation results
csv_path = os.path.join(OUT_DIR, "evaluation_modes_results.csv")
df = pd.read_csv(csv_path)

# Calculate accuracies
ml_acc = round((df["true_user"] == df["ml_user"]).mean() * 100, 2)
gemini_acc = round((df["true_user"] == df["gemini_user"]).mean() * 100, 2)

# Plot
plt.figure(figsize=(6, 4))
plt.bar(["ML Model", "Gemini Model"], [ml_acc, gemini_acc], color=["skyblue", "orange"])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

# Annotate values on top of bars
for i, acc in enumerate([ml_acc, gemini_acc]):
    plt.text(i, acc + 2, f"{acc}%", ha='center', fontsize=11, fontweight="bold")

plt.tight_layout()
chart_path = os.path.join(OUT_DIR, "accuracy_chart.png")
plt.savefig(chart_path)
plt.show()

print(f"✅ Accuracy chart saved to: {chart_path}")
