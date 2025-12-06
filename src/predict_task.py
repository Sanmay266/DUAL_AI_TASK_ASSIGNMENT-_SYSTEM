import joblib
import os

# ==============================
# Load Saved Files
# ==============================
base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, "..", "outputs")

model_path = os.path.join(output_dir, "trained_model.pkl")
vectorizer_path = os.path.join(output_dir, "vectorizer.pkl")
label_encoder_path = os.path.join(output_dir, "label_encoder.pkl")

# Load model components
try:
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    label_encoder = joblib.load(label_encoder_path)
    print("✅ Model, Vectorizer, and Label Encoder loaded successfully!\n")
except Exception as e:
    print(f"❌ Error loading model files: {e}")
    exit()

# ==============================
# Define Prediction Function
# ==============================
def predict_task(task_description):
    try:
        X = vectorizer.transform([task_description])
        pred = model.predict(X)
        user = label_encoder.inverse_transform(pred)[0]
        return user
    except Exception as e:
        return f"⚠️ Prediction error: {e}"

# ==============================
# Interactive Testing
# ==============================
if __name__ == "__main__":
    print("🔮 Task Assignment Prediction System")
    print("Type 'exit' to quit.\n")

    while True:
        task = input("📝 Enter task description: ")
        if task.lower() == "exit":
            print("👋 Exiting prediction mode...")
            break
        result = predict_task(task)
        print(f"👤 Assigned User: {result}\n")
