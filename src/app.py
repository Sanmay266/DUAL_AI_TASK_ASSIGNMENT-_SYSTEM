# src/app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import os

# Initialize app
app = FastAPI(title="Task Assignment Predictor")

# Load model and encoders
model_path = os.path.join(os.path.dirname(__file__), "../outputs/trained_model.pkl")
vectorizer_path = os.path.join(os.path.dirname(__file__), "../outputs/vectorizer.pkl")
encoder_path = os.path.join(os.path.dirname(__file__), "../outputs/label_encoder.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)
label_encoder = joblib.load(encoder_path)

# Request body
class TaskInput(BaseModel):
    task: str

@app.get("/")
def root():
    return {"message": "✅ Task Assignment API is running!"}

@app.post("/predict")
def predict_task(data: TaskInput):
    # Transform task
    text_vec = vectorizer.transform([data.task])
    
    # Predict
    pred = model.predict(text_vec)[0]
    assigned_user = label_encoder.inverse_transform([pred])[0]
    
    return {
        "task": data.task,
        "predicted_user": assigned_user
    }
