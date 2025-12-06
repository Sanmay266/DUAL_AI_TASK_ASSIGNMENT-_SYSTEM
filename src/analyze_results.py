# src/analyze_results.py
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(BASE_DIR, "outputs")

def analyze_results(csv_path):
    print(f"📊 Reading evaluation results from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Drop NaN or empty rows
    df = df.dropna(subset=["true_user", "ml_user", "gemini_user"])
    df = df[df["true_user"].astype(str).str.strip() != ""]

    if df.empty:
        raise ValueError("❌ No valid rows found for analysis!")

    # --- Accuracy Scores ---
    ml_acc = accuracy_score(df["true_user"], df["ml_user"])
    gemini_acc = accuracy_score(df["true_user"], df["gemini_user"])

    print(f"✅ ML Model Accuracy: {ml_acc*100:.2f}%")
    print(f"✅ Gemini Accuracy: {gemini_acc*100:.2f}%")

    # --- Confusion Matrix ---
    print("\n📈 ML Classification Report:")
    print(classification_report(df["true_user"], df["ml_user"], zero_division=0))

    # --- Bar Chart ---
    plt.figure(figsize=(6, 4))
    plt.bar(["ML Model", "Gemini"], [ml_acc*100, gemini_acc*100], color=["#00BFFF", "#FF8C00"])
    plt.ylabel("Accuracy (%)")
    plt.title("Task Assignment Model Performance Comparison")
    plt.ylim(0, 100)
    for i, v in enumerate([ml_acc*100, gemini_acc*100]):
        plt.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    os.makedirs(OUT_DIR, exist_ok=True)
    chart_path = os.path.join(OUT_DIR, "accuracy_chart.png")
    plt.tight_layout()
    plt.savefig(chart_path)
    plt.close()
    print(f"📊 Accuracy chart saved to: {chart_path}")

if __name__ == "__main__":
    csv_path = os.path.join(OUT_DIR, "evaluation_modes_results.csv")
    analyze_results(csv_path)
