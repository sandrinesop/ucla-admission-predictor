

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.predict import predict_admission
from src.utils import setup_logging

setup_logging(log_filename="app.log")

st.set_page_config(
    page_title="UCLA Admission Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 UCLA Admission Predictor")
st.markdown(
    "Enter your academic profile below to predict your chances "
    "of admission to UCLA using a Neural Network model."
)

# ── Input Form ───────────────────────────────────────────────
with st.form("admission_form"):

    st.subheader("📝 Academic Scores")
    col1, col2, col3 = st.columns(3)

    with col1:
        gre = st.number_input(
            "GRE Score (260–340)", min_value=260, max_value=340, value=316
        )
    with col2:
        toefl = st.number_input(
            "TOEFL Score (0–120)", min_value=0, max_value=120, value=107
        )
    with col3:
        cgpa = st.number_input(
            "CGPA (0–10)", min_value=0.0, max_value=10.0,
            value=8.5, step=0.1
        )

    st.subheader("📋 Application Strength")
    col4, col5 = st.columns(2)

    with col4:
        sop = st.slider(
            "Statement of Purpose (SOP) Strength (1–5)",
            min_value=1.0, max_value=5.0, value=3.0, step=0.5
        )
        lor = st.slider(
            "Letter of Recommendation (LOR) Strength (1–5)",
            min_value=1.0, max_value=5.0, value=3.0, step=0.5
        )

    with col5:
        university_rating = st.selectbox(
            "Bachelor's University Rating (1–5)",
            options=[1, 2, 3, 4, 5], index=2
        )
        research = st.radio(
            "Research Experience",
            options=[0, 1],
            format_func=lambda x: "Yes ✅" if x == 1 else "No ❌",
            horizontal=True
        )

    submitted = st.form_submit_button("🔍 Predict Admission")

# ── Prediction ───────────────────────────────────────────────
if submitted:
    try:
        result = predict_admission(
            gre=gre, toefl=toefl, cgpa=cgpa,
            sop=sop, lor=lor,
            university_rating=university_rating,
            research=research
        )

        st.divider()
        st.subheader("Prediction Result")

        if result["prediction"] == "Admitted":
            st.success("🎉 **ADMITTED** — Your profile meets the UCLA threshold!")
        else:
            st.error("❌ **NOT ADMITTED** — Your profile is below the UCLA threshold.")

        prob_pct = result["probability"] * 100
        st.metric(label="Model Confidence", value=f"{prob_pct:.1f}%")
        st.progress(result["probability"])

        # Show tips
        st.divider()
        st.subheader("📌 Profile Summary")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("GRE Score", f"{gre}/340")
        col_b.metric("TOEFL Score", f"{toefl}/120")
        col_c.metric("CGPA", f"{cgpa}/10")

        if result["prediction"] == "Not Admitted":
            st.info(
                "💡 **Tips to improve:** Students admitted to UCLA typically "
                "have GRE > 320, TOEFL > 105, CGPA > 8.5, and research experience."
            )

    except FileNotFoundError as e:
        st.error(
            f"Model not found. Please run `python main.py` first to train "
            f"the model.\n\nDetails: {e}"
        )
    except ValueError as e:
        st.warning(f"⚠️ Invalid input: {e}")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

# ── Footer ───────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: MLPClassifier (Neural Network) | "
    "Dataset: UCLA Admissions | "
    "Threshold: 80% admission probability"
)