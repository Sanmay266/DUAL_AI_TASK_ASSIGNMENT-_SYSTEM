# src/gemini_integration.py
# Gemini + ML Integration (Stable Version)

import os
import joblib
import numpy as np
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv

# === Load Environment Variables ===
# === Load Environment Variables ===
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()  # for local development

# Try reading from environment variable first (for Render)
api_key = os.getenv("GOOGLE_API_KEY")

# If Streamlit secrets exist (for local Streamlit Cloud)
try:
    import streamlit as st
    if not api_key:
        api_key = st.secrets.get("GOOGLE_API_KEY", "").strip()
except Exception:
    pass

# Final validation
if not api_key:
    raise ValueError("❌ Missing Gemini API Key! Please add it in Render Environment or .env file.")

# Configure Gemini
genai.configure(api_key=api_key)


# === Define Paths ===
BASE_PATH = r"C:\project\task_assignment\outputs"

MODEL_PATH = os.path.join(BASE_PATH, "task_assignment_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_PATH, "vectorizer.pkl")
ENCODER_PATH = os.path.join(BASE_PATH, "label_encoder.pkl")

# === Load ML + NLP model files ===
try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(ENCODER_PATH)
    print("✅ ML+NLP Model, Vectorizer, and Encoder loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model files: {e}")
    exit()


# === Gemini Analysis Function ===
def gemini_analysis(task_description):
    """
    Uses Gemini API to analyze complex or ambiguous tasks
    and suggest the best possible assignment.
    """
    prompt = f"""
    The following task description may be complex:
    "{task_description}"

    Based on its content, suggest the best team role or person to handle it.
    Consider skill relevance, urgency, and complexity.
    Return your answer in one clear line as:
    SUGGESTION: <role or person name>
    """

    try:
        model_gemini = genai.GenerativeModel("gemini-1.5-flash")
        response = model_gemini.generate_content(prompt)
        text = response.text.strip()
        return text if text else "No suggestion generated."
    except Exception as e:
        return f"❌ Gemini error: {e}"


# === ML + NLP Prediction Function ===
def ml_nlp_prediction(task_description):
    """
    Predicts task assignment using trained ML+NLP model.
    Returns predicted user/role and confidence score.
    """
    try:
        X = vectorizer.transform([task_description])
        pred_encoded = model.predict(X)[0]
        pred_user = label_encoder.inverse_transform([pred_encoded])[0]

        # Confidence score
        if hasattr(model, "predict_proba"):
            try:
                conf = float(np.max(model.predict_proba(X)))
            except Exception:
                conf = 0.0
        else:
            conf = 0.0

        # Fallback for invalid predictions
        if not pred_user or str(pred_user).lower() == "none":
            pred_user = "Unknown (ML)"

        return pred_user, conf

    except Exception as e:
        print(f"⚠️ ML prediction error: {e}")
        return "Unknown (ML)", 0.0


# === Assign Task (Smart Mode Selector) ===
def assign_task(task_description, mode="auto"):
    """
    Smart dual-mode system:
    - mode='ml': force ML+NLP
    - mode='gemini': force Gemini
    - mode='auto': use Gemini for complex/long tasks, else ML
    """
    if not task_description.strip():
        return {"assigned": "Unknown", "reasoning": "Empty task"}

    result = {"assigned": "Unknown", "reasoning": "No output"}

    # If forced ML
    if mode == "ml":
        ml_user, ml_conf = ml_nlp_prediction(task_description)
        result["assigned"] = ml_user
        result["reasoning"] = f"Predicted by ML model (conf={ml_conf:.2f})"
        return result

    # If forced Gemini
    elif mode == "gemini":
        try:
            text = gemini_analysis(task_description)
            if not text or "error" in text.lower():
                raise ValueError("Gemini returned invalid response")

            # Extract clean role from "SUGGESTION: <role>"
            if "SUGGESTION:" in text:
                suggestion = text.split("SUGGESTION:")[-1].strip()
            else:
                suggestion = text.strip()

            result["assigned"] = suggestion
            result["reasoning"] = "Predicted by Gemini mode"
        except Exception as e:
            result["assigned"] = "Gemini_Fallback"
            result["reasoning"] = f"Gemini failed: {e}"
        return result

    # Auto Mode (smart choice)
    else:
        if len(task_description.split()) > 12:
            return assign_task(task_description, mode="gemini")
        else:
            return assign_task(task_description, mode="ml")


def log_to_csv(task, ml_user, gemini_output):
    import csv, os
    from datetime import datetime
    OUT_PATH = os.path.join("outputs", "user_logs.csv")
    os.makedirs("outputs", exist_ok=True)

    with open(OUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), task, ml_user, gemini_output])

    print(f"🗂 Log updated at: {OUT_PATH}")      


import csv
import os
from datetime import datetime

OUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs")
LOG_PATH = os.path.join(OUT_DIR, "log_assignments.csv")

def log_assignment(task, mode, assigned_to, confidence, reason, ml_user=None, ml_confidence=None, gemini_user=None, gemini_reason=None):
    # Ensure outputs folder exists
    output_dir = os.path.join(os.getcwd(), "outputs")
    os.makedirs(output_dir, exist_ok=True)

    # Path to log file
    log_path = os.path.join(output_dir, "log_assignments.csv")

    # Create a new log entry
    new_entry = {
    "timestamp": f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "task": task,
    "ml_user": ml_user if ml_user else "N/A",
    "ml_confidence": round(ml_confidence, 4) if ml_confidence else "N/A",
    "gemini_user": gemini_user if gemini_user else "N/A",
    "reason": reason if reason else "N/A"
}

    # Ensure proper CSV structure
    columns = ["timestamp", "task", "mode", "ml_user", "ml_confidence", "gemini_user", "reason"]

    try:
        if os.path.exists(log_path):
            df = pd.read_csv(log_path)
        else:
            df = pd.DataFrame(columns=columns)

        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
        df.to_csv(log_path, index=False)

    except Exception as e:
        print(f"⚠️ Error writing log: {e}")


import random
import google.generativeai as genai

# -----------------------------------------------
# ✅ Gemini Analyze - Core AI Suggestion Generator
# -----------------------------------------------
def gemini_analyze(task_description):
    """
    Generate AI-based suggestions for a given task using Gemini API.
    If Gemini API fails or is unavailable, returns realistic fallback messages.
    """
    try:
        # Use Gemini API (make sure your API key is configured)
        model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = f"Suggest a professional who would best handle the following task:\n\n{task_description}"
        response = model.generate_content(prompt)
        suggestion = response.text.strip()
        return suggestion

    except Exception:
        # --- Fallback Mode: Random realistic general suggestions ---
        generic_suggestions = [
            "This task appears to require both technical and analytical expertise.",
            "Consider assigning this to someone experienced in data-driven decision-making.",
            "This seems like a cross-functional task that involves planning and coordination.",
            "A creative and problem-solving mindset would fit well for this task.",
            "Consider involving a professional who can manage both strategy and execution.",
            "This task might suit someone with strong organizational and analytical skills.",
            "A team member with prior experience in similar projects would be ideal for this."
        ]
        return random.choice(generic_suggestions)
