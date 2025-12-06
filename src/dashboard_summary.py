# src/dashboard_summary.py
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(mpimg.imread(os.path.join(OUT_DIR, "accuracy_chart.png")))
axes[0].axis("off")
axes[0].set_title("Model Accuracy")

axes[1].imshow(mpimg.imread(os.path.join(OUT_DIR, "confusion_matrix_chart.png")))
axes[1].axis("off")
axes[1].set_title("Confusion Matrix")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "final_dashboard.png"))
plt.show()
print("✅ Dashboard saved as: final_dashboard.png")
