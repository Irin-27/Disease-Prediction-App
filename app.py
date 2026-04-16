"""
app.py
======
Streamlit UI for the Diabetes Prediction App.

WHAT IT DOES:
  - Loads the pre-trained model + scaler from .pkl files
  - Presents a clean form for 8 health inputs
  - Predicts diabetic / non-diabetic with confidence %
  - Shows model comparison stats
  - Shows feature importances

INTERVIEW EXPLANATION:
  "Streamlit lets me build an interactive web app in pure Python —
   no HTML, CSS, or JavaScript needed. I just describe the UI
   as Python code and Streamlit renders it as a web app."

RUN LOCALLY:
  streamlit run app.py
"""

import streamlit as st
import numpy as np
import pickle
import os

# ─────────────────────────────────────────────
# PAGE CONFIG (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — minimal, clean look
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .result-positive {
        background: #ffe4e4;
        border-left: 5px solid #e53935;
        padding: 16px 20px;
        border-radius: 8px;
        color: #b71c1c;
        font-size: 18px;
        font-weight: 600;
    }
    .result-negative {
        background: #e8f5e9;
        border-left: 5px solid #43a047;
        padding: 16px 20px;
        border-radius: 8px;
        color: #1b5e20;
        font-size: 18px;
        font-weight: 600;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    .stButton > button {
        width: 100%;
        background-color: #1565C0;
        color: white;
        font-size: 16px;
        font-weight: 600;
        padding: 12px;
        border-radius: 8px;
        border: none;
    }
    .stButton > button:hover {
        background-color: #0D47A1;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL (cached so it loads only once)
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    """
    @st.cache_resource:
    INTERVIEW: "Streamlit re-runs the entire script on every user interaction.
     @st.cache_resource tells Streamlit to load heavy objects (like ML models)
     only ONCE and reuse them — making the app fast."
    """
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("model_metadata.pkl", "rb") as f:
            metadata = pickle.load(f)
        return model, scaler, metadata
    except FileNotFoundError:
        return None, None, None

model, scaler, metadata = load_model()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 About This App")
    st.markdown("""
    This app predicts the likelihood of **diabetes** based on 
    clinical measurements using Machine Learning.
    
    **Dataset:** Pima Indians Diabetes Dataset  
    **Algorithm:** Random Forest / Logistic Regression  
    **Deployment:** Streamlit + Render
    """)

    st.markdown("---")
    st.markdown("### 📊 Model Performance")

    if metadata:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{metadata['accuracy']}%")
        with col2:
            st.metric("ROC-AUC", f"{metadata['roc_auc']}")

        st.markdown("#### Model Comparison")
        st.markdown(f"""
        | Model | Accuracy | AUC |
        |-------|---------|-----|
        | Logistic Reg. | {metadata['lr_accuracy']}% | {metadata['lr_auc']} |
        | Random Forest | {metadata['rf_accuracy']}% | {metadata['rf_auc']} |
        """)
        st.success(f"✅ Best model: **{metadata['model_name']}**")
    else:
        st.warning("Run `train_model.py` first to generate model files.")

    st.markdown("---")
    st.markdown("### 📌 Interview Notes")
    with st.expander("What is Logistic Regression?"):
        st.markdown("""
        Applies a **sigmoid function** to a linear equation to output a
        probability between 0 and 1. Fast, interpretable, great baseline.
        """)
    with st.expander("What is Random Forest?"):
        st.markdown("""
        Builds many **Decision Trees** on random data subsets and votes.
        Handles non-linearity, provides feature importances, usually more
        accurate than logistic regression.
        """)
    with st.expander("What is ROC-AUC?"):
        st.markdown("""
        **Area Under the ROC Curve.** Measures how well a model
        distinguishes between classes. 1.0 = perfect, 0.5 = random guess.
        Better than accuracy for imbalanced datasets.
        """)

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.title("🏥 Diabetes Prediction App")
st.markdown("Enter patient health metrics below to predict diabetes risk.")

if model is None:
    st.error("""
    ⚠️ **Model not found!**
    
    Please run the training script first:
    ```bash
    python train_model.py
    ```
    This will generate `model.pkl`, `scaler.pkl`, and `model_metadata.pkl`.
    """)
    st.stop()

# ─────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────
st.markdown("### 📝 Patient Information")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Reproductive & Metabolic**")

        pregnancies = st.number_input(
            "Number of Pregnancies",
            min_value=0, max_value=20, value=1, step=1,
            help="Total number of times pregnant"
        )
        glucose = st.number_input(
            "Glucose Level (mg/dL)",
            min_value=0, max_value=300, value=110,
            help="Plasma glucose concentration (2-hour oral glucose tolerance test)"
        )
        blood_pressure = st.number_input(
            "Blood Pressure (mm Hg)",
            min_value=0, max_value=200, value=72,
            help="Diastolic blood pressure"
        )
        skin_thickness = st.number_input(
            "Skin Thickness (mm)",
            min_value=0, max_value=100, value=20,
            help="Triceps skin fold thickness"
        )

    with col2:
        st.markdown("**Body Composition & History**")

        insulin = st.number_input(
            "Insulin Level (μU/mL)",
            min_value=0, max_value=900, value=80,
            help="2-Hour serum insulin level"
        )
        bmi = st.number_input(
            "BMI (kg/m²)",
            min_value=0.0, max_value=70.0, value=25.0, step=0.1,
            help="Body Mass Index = weight(kg) / height(m)²"
        )
        dpf = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.000, max_value=3.000, value=0.471, step=0.001,
            format="%.3f",
            help="A function that scores likelihood of diabetes based on family history"
        )
        age = st.number_input(
            "Age (years)",
            min_value=1, max_value=120, value=33, step=1,
            help="Patient age in years"
        )

    st.markdown("---")
    submitted = st.form_submit_button("🔍 Predict Diabetes Risk")

# ─────────────────────────────────────────────
# PREDICTION LOGIC
# ─────────────────────────────────────────────
if submitted:
    # Prepare input array (same order as training data!)
    input_data = np.array([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, dpf, age
    ]])

    # Scale input using the SAME scaler fitted during training
    # INTERVIEW: "It's critical to use the same scaler from training —
    #  if we re-fit the scaler on new data, the scaling will be different
    #  and the model will get wrong inputs."
    input_scaled = scaler.transform(input_data)

    # Get prediction and probability
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0]
    confidence   = probability[prediction] * 100

    st.markdown("---")
    st.markdown("### 🎯 Prediction Result")

    if prediction == 1:
        st.markdown(f"""
        <div class="result-positive">
            🔴 HIGH RISK — Diabetic Detected<br>
            <small>Confidence: {confidence:.1f}% | Probability of diabetes: {probability[1]*100:.1f}%</small>
        </div>
        """, unsafe_allow_html=True)
        st.warning("⚠️ This is an AI prediction, not a medical diagnosis. Please consult a doctor.")
    else:
        st.markdown(f"""
        <div class="result-negative">
            🟢 LOW RISK — No Diabetes Detected<br>
            <small>Confidence: {confidence:.1f}% | Probability of diabetes: {probability[1]*100:.1f}%</small>
        </div>
        """, unsafe_allow_html=True)
        st.info("ℹ️ This is an AI prediction, not a medical diagnosis. Regular check-ups are recommended.")

    # Probability bar
    st.markdown("#### Probability Breakdown")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("🟢 No Diabetes", f"{probability[0]*100:.1f}%")
        st.progress(probability[0])
    with col_b:
        st.metric("🔴 Diabetes", f"{probability[1]*100:.1f}%")
        st.progress(probability[1])

    # Feature importance chart (if available)
    if metadata and "feature_importances" in metadata:
        st.markdown("#### 📊 Which features matter most?")
        import pandas as pd

        fi_df = pd.DataFrame({
            "Feature": list(metadata["feature_importances"].keys()),
            "Importance": list(metadata["feature_importances"].values())
        }).sort_values("Importance", ascending=True)

        st.bar_chart(fi_df.set_index("Feature")["Importance"])
        st.caption("Feature importances from Random Forest — higher = more influential in prediction")

    # Input summary
    with st.expander("📋 Your input summary"):
        import pandas as pd
        summary_df = pd.DataFrame({
            "Feature": ["Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
                        "Insulin", "BMI", "Diabetes Pedigree", "Age"],
            "Your Value": [pregnancies, glucose, blood_pressure, skin_thickness,
                           insulin, bmi, dpf, age],
            "Typical Range": ["0–17", "70–140 mg/dL", "60–90 mm Hg", "10–50 mm",
                              "16–166 μU/mL", "18.5–30 kg/m²", "0.08–2.42", "21–81"]
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#888; font-size:13px;">
    Built with Python · Scikit-learn · Streamlit &nbsp;|&nbsp; 
    Dataset: Pima Indians Diabetes (Kaggle) &nbsp;|&nbsp;
    ⚠️ For educational purposes only — not a medical device
</div>
""", unsafe_allow_html=True)
