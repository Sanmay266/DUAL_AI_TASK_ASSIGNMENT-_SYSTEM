# ⚡ AI Task Assignment Dashboard

An AI-powered Task Assignment System combining **Machine Learning (ML)** and **Google Gemini API** for intelligent role prediction and task allocation.

## 🚀 Features

- Task classification using **ML + NLP** model
- Role assignment based on **Gemini reasoning**
- Auto-generated explanations for each prediction
- Streamlit web interface with dark mode
- Detailed **prediction history and logs**

## 📁 Project Structure

```
├── src/
│   ├── app/           # Main application
│   ├── models/        # ML model training & prediction
│   ├── utils/         # Helper utilities
│   └── evaluation/    # Model evaluation scripts
├── data/              # Dataset files
├── outputs/           # Generated outputs & logs
├── tests/             # Test files
├── requirements.txt
└── README.md
```

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

## 🔑 Environment Setup

Create a `.env` file with your Gemini API key:

```
GOOGLE_API_KEY=your_api_key_here
```

## 🚀 Usage

```bash
streamlit run src/app/main_app.py
```
