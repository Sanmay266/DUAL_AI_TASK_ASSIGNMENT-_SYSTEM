# src/gemini_mode.py

import os
from dotenv import load_dotenv
import google.generativeai as genai
import joblib
import numpy as np

# ==== Load API Key ====
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ==== Load trained files ====
model = joblib.load("outputs/ensemble_model.pkl")
vectorizer = joblib.load("outputs/vectorizer.pkl")
label_encoder = joblib.load("outputs/label_encoder.pkl")

# ==== Gemini function ====
def gemini_analyze(task_desc, ml_pred, confidence):
    """
    Uses Gemini to analyze the task and provide reasoning.
    """
    prompt = f"""
    The ML model predicted user '{ml_pred}' for the task: "{task_desc}" 
    with confidence {confidence:.2f}.
    
    You are Gemini — a reasoning engine. 
    1. Analyze the task and justify if this user fits the task.
    2. If not ideal, suggest the most suitable user role or reason.
    3. Suggest improvements to the dataset or ML model briefly.
    """

    try:
        model_gemini = genai.GenerativeModel("gemini-1.5-flash")
        response = model_gemini.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Gemini analysis failed: {e}"

# ==== Run analysis ====
def predict_with_gemini(task_description):
    vec = vectorizer.transform([task_description])
    pred_encoded = model.predict(vec)[0]
    pred_user = label_encoder.inverse_transform([pred_encoded])[0]
    confidence = np.max(model.predict_proba(vec))

    print("\n🔮 GEMINI MODE ANALYSIS")
    print("========================================")
    print(f"📝 Task: {task_description}")
    print(f"👤 ML Predicted User: {pred_user}")
    print(f"📊 Confidence: {confidence:.2f}")
    print("\n🤖 Gemini Reasoning:\n")
    print(gemini_analyze(task_description, pred_user, confidence))

# Example test
if __name__ == "__main__":
    task = input("Enter a new task description: ")
    predict_with_gemini(task)
