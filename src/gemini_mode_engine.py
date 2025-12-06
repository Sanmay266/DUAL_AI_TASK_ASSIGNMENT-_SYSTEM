import joblib
import os
import numpy as np

# ==============================
# 📂 Load Trained Components
# ==============================
output_dir = r"C:\project\task_assignment\outputs"
model_path = os.path.join(output_dir, "trained_model.pkl")
vectorizer_path = os.path.join(output_dir, "vectorizer.pkl")
encoder_path = os.path.join(output_dir, "label_encoder.pkl")

print("📦 Loading model and encoders...")
model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)
label_encoder = joblib.load(encoder_path)

# ==============================
# 🧠 Gemini Mode Engine
# ==============================
def gemini_engine(task_description):
    """Generate intelligent task assignment with reasoning and improvement ideas."""
    X_input = vectorizer.transform([task_description])
    prediction = model.predict(X_input)
    predicted_user = label_encoder.inverse_transform(prediction)[0]

    # Confidence estimation (based on tree votes)
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_input)
        confidence = np.max(probs) * 100
    else:
        confidence = 100

    # Gemini-style output
    print("\n🔮 GEMINI MODE ANALYSIS")
    print("=" * 40)
    print(f"📝 Task: {task_description}")
    print(f"👤 Best Assigned User: {predicted_user}")
    print(f"📊 Confidence: {confidence:.2f}%")

    print("\n🧠 Gemini Reasoning:")
    print(f"→ Based on keyword patterns and TF-IDF relevance, the system matched this task "
          f"to '{predicted_user}', who shows strongest alignment with skills and context keywords.")

    print("\n💡 Gemini Suggestions for Improvement:")
    print("1️⃣ Add more varied training samples for better generalization.")
    print("2️⃣ Use domain-specific stopwords or embeddings (e.g., Word2Vec/BERT).")
    print("3️⃣ Integrate user workload or availability data for smarter assignment.")
    print("4️⃣ Validate predictions with manual reviews for first few runs.")

# ==============================
# 🧪 Example Run
# ==============================
if __name__ == "__main__":
    task_input = input("\nEnter a new task description to test Gemini Mode: ")
    gemini_engine(task_input)
