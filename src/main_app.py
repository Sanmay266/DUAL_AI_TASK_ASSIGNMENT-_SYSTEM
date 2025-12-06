# src/main_app.py
# AI Task Assignment Dashboard with ML + Gemini Integration (Improved Gemini Fallback)
# Author: Shiva Charan

import os
import streamlit as st
import pandas as pd
from gemini_integration import ml_nlp_prediction, assign_task, gemini_analyze
from gemini_integration import log_assignment
import streamlit as st
import os

# 🔍 Check if Gemini API key is available
api_key = None
try:
    api_key = st.secrets["GOOGLE_API_KEY"]
    st.success("✅ Gemini API key found in Streamlit Secrets!")
except Exception:
    api_key = os.getenv("GOOGLE_API_KEY", None)
    if api_key:
        st.info("ℹ️ Gemini API key found in .env file.")
    else:
        st.error("❌ No Gemini API key found! Please set it in Streamlit Secrets.")

# ==============================
# 🔧 Setup & Config
# ==============================
st.set_page_config(
    page_title="AI Task Assignment Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme UI
st.markdown("""
    <style>
        body { background-color: #0e1117; color: #e0e0e0; }
        .stApp { background-color: #0e1117; }
        .stTextInput > div > div > input {
            background-color: #262730; color: white; border-radius: 8px;
        }
        .stButton > button {
            background-color: #00C853; color: white;
            font-weight: bold; border-radius: 8px; height: 3em;
            transition: 0.3s;
        }
        .stButton > button:hover {
            background-color: #00E676; color: black;
        }
        /* Table Styling */
        .stDataFrame { background-color: #111827; color: #FAFAFA; border-radius: 10px; }
        .dataframe th { background-color: #1F2937 !important; color: #22C55E !important; font-weight: bold; }
        .dataframe td { color: #E5E7EB !important; }
    </style>
""", unsafe_allow_html=True)

# ==============================
# 🧠 Helper Settings
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================
# 🎯 Header Section
# ==============================
st.title("⚡ AI Task Assignment Dashboard")
st.subheader("Powered by ML + Gemini Models")

st.markdown("---")

# ==============================
# ✍️ Input Section
# ==============================
st.markdown("### 🧾 Try with a Single Task")

task_description = st.text_input("Enter task description", placeholder="e.g., Design a new homepage UI")

if st.button("🎯 Predict Role"):
    if not task_description.strip():
        st.warning("⚠️ Please enter a task description before predicting.")
    elif len(task_description.split()) < 3:
        st.warning("⚠️ Task description seems too short. Please describe the task clearly.")
    elif not any(word in task_description.lower() for word in [
        "fix", "create", "design", "prepare", "build", "integrate",
        "analyze", "update", "implement", "test", "deploy", "research"
    ]):
        st.warning("⚠️ Please enter a valid work-related task (e.g., 'Fix login issue', 'Prepare annual report').")
    else:
        with st.spinner("🔍 Analyzing task..."):
            try:
                # ML Model Prediction
                ml_user, ml_conf = ml_nlp_prediction(task_description)
                st.success(f"✅ **ML Model Suggestion:** {ml_user} ({ml_conf:.2f})")

                # Gemini Prediction with fallback
                gemini_user = "N/A"
                gemini_reason = ""

                try:
                    gemini_res = assign_task(task_description, mode="gemini")
                    gemini_user = gemini_res.get("assigned", "N/A")
                    gemini_reason = gemini_res.get("reasoning", "")
                    
                    # If Gemini gives invalid or fallback response, use ML result
                    if "fallback" in gemini_user.lower() or "invalid" in gemini_user.lower() or gemini_user == "N/A":
                        gemini_user = ml_user
                        gemini_reason = gemini_analyze(task_description)
                except Exception as ge:
                    gemini_user = ml_user
                    gemini_reason = f"Gemini error — {ge}. Used ML fallback."

                st.info(f"💡 **Gemini Suggestion:** {gemini_user} — {gemini_reason}")

                # Save results to log
                try:
                    log_assignment(
                        task=task_description,
                        mode="Gemini" if gemini_reason else "ML",
                        assigned_to=gemini_user,
                        confidence=ml_conf,
                        reason=gemini_reason if gemini_reason else "Auto-generated explanation",
                        ml_user=ml_user,
                        ml_confidence=ml_conf,
                        gemini_user=gemini_user,
                        gemini_reason=gemini_reason
                    )
                    st.info("🧾 Prediction logged successfully!")
                except Exception as e:
                    st.warning(f"⚠️ Could not log prediction: {e}")

            except Exception as e:
                st.error(f"❌ Error during prediction: {e}")


# ==============================
# 📊 Prediction History Section (Fixed Layout)
# ==============================
LOG_PATH = os.path.join("outputs", "log_assignments.csv")

st.header("📜 Prediction History")

if os.path.exists(LOG_PATH):
    try:
        df = pd.read_csv(LOG_PATH)

        if df.empty:
            st.info("📭 No predictions logged yet.")
        else:
            # ✅ Clean and reorder columns properly
            expected_cols = ["timestamp", "task", "ml_user", "ml_confidence", "gemini_user", "reason"]
            df = df[[c for c in expected_cols if c in df.columns]]

            # ✅ Add index column for numbering
            df.index = range(1, len(df) + 1)
            df.index.name = "No."

            # ✅ Adjust text wrapping for better visibility
            st.markdown(
                """
                <style>
                div[data-testid="stDataFrame"] { width: 100% !important; overflow-x: auto; }
                table { width: 100% !important; table-layout: auto; }
                th, td { text-align: left !important; white-space: nowrap !important; }
                </style>
                """,
                unsafe_allow_html=True,
            )

            # ✅ Display table neatly
            st.dataframe(df, use_container_width=True, height=500)
            st.success(f"✅ Showing {len(df)} logged predictions.")

            # ✅ Add clear button
            col1, col2 = st.columns([3, 1])
            with col2:
                if st.button("🧹 Clear History", use_container_width=True):
                    df.iloc[0:0].to_csv(LOG_PATH, index=False)
                    st.success("✅ Prediction history cleared successfully!")
                    st.rerun()
    except Exception as e:
        st.error(f"⚠️ Error loading history: {e}")
else:
    st.warning("⚠️ No log file found yet. Run a few predictions first.")

# ==============================
# 🧠 Sidebar Info
# ==============================
st.sidebar.header("🧩 Model Controls")
st.sidebar.write("Select which model to use for predictions or analysis.")

st.sidebar.markdown("""
- ✅ ML Model: Uses trained scikit-learn classifier  
- 🔮 Gemini Model: Uses Google Gemini AI for reasoning  
- 📊 Logs are saved automatically in `/outputs/log_predictions.csv`
- PROJECT DEVELOPED BY VISLONA AIML G2 INTERNS (MANNE SHIVA CHARAN, VIDHI, BHAVIK, SAMRIDDHI JAIN AND VINOD)
""")
