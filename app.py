
# ==========================================
# AI POWERED HEALTHCARE RECOMMENDATION SYSTEM
# ==========================================

# Import Libraries

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Healthcare Recommendation System",
    page_icon="🏥",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1, h2, h3 {
    color: #111827;
}

.stButton>button {
    background: linear-gradient(to right, #2563eb, #1d4ed8);
    color: white;
    border: none;
    border-radius: 12px;
    height: 50px;
    width: 220px;
    font-size: 18px;
    font-weight: bold;
}

.stButton>button:hover {
    background: linear-gradient(to right, #1d4ed8, #1e3a8a);
    color: white;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 0px 12px rgba(0,0,0,0.08);
}

.result-box {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(to right, #d4fc79, #96e6a1);
    font-size: 28px;
    font-weight: bold;
    color: #111;
    text-align: center;
    margin-top: 20px;
    box-shadow: 0px 0px 15px rgba(0,0,0,0.1);
}

.recommend-box {
    padding: 20px;
    border-radius: 15px;
    background-color: #dbeafe;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.05);
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

model = pickle.load(open("healthcare_model.pkl", "rb"))

label_encoder = pickle.load(open("label_encoder.pkl", "rb"))

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏥 Healthcare Dashboard")

st.sidebar.info("""
AI-Powered Personalized Healthcare & Medicine Recommendation System
""")

page = st.sidebar.radio(
    "Navigation",
    [
        "Disease Prediction",
        "Healthcare Analytics"
    ]
)

# ==========================================
# PAGE 1 - DISEASE PREDICTION
# ==========================================

if page == "Disease Prediction":

    st.title("🏥 AI-Powered Personalized Healthcare System")

    st.markdown("""
    ### Intelligent Disease Prediction & Healthcare Recommendation Engine
    """)

    st.write("")

    # ==========================================
    # USER INPUT SECTION
    # ==========================================

    st.header("🩺 Enter Patient Details")

    col1, col2 = st.columns(2)

    with col1:

        fever = st.selectbox(
            "Fever",
            ["Yes", "No"]
        )

        cough = st.selectbox(
            "Cough",
            ["Yes", "No"]
        )

        fatigue = st.selectbox(
            "Fatigue",
            ["Yes", "No"]
        )

        breathing = st.selectbox(
            "Difficulty Breathing",
            ["Yes", "No"]
        )

    with col2:

        age = st.slider(
            "Age",
            1,
            100,
            25
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        blood_pressure = st.selectbox(
            "Blood Pressure Level",
            [0, 1, 2]
        )

        cholesterol = st.selectbox(
            "Cholesterol Level",
            [0, 1, 2]
        )

    # ==========================================
    # PREDICTION BUTTON
    # ==========================================

    if st.button("🔍 Predict Disease"):

        # Convert values

        fever_val = 1 if fever == "Yes" else 0
        cough_val = 1 if cough == "Yes" else 0
        fatigue_val = 1 if fatigue == "Yes" else 0
        breathing_val = 1 if breathing == "Yes" else 0

        gender_val = 1 if gender == "Male" else 0

        # Risk Logic

        if age < 30:
            risk_level = 1
        elif age < 60:
            risk_level = 2
        else:
            risk_level = 0

        # Outcome Variable

        outcome_variable = 1 if (
            fever_val == 1 and
            cough_val == 1 and
            fatigue_val == 1
        ) else 0

        # Scaled Features

        age_scaled = age / 100
        bp_scaled = blood_pressure / 2
        chol_scaled = cholesterol / 2

        # Final Input Data

        input_data = np.array([[
            0,
            fever_val,
            cough_val,
            fatigue_val,
            breathing_val,
            age,
            gender_val,
            blood_pressure,
            cholesterol,
            outcome_variable,
            age_scaled,
            bp_scaled,
            chol_scaled
        ]])

        # Prediction

        prediction = model.predict(input_data)

        predicted_disease = label_encoder.inverse_transform(prediction)

        # ==========================================
        # RESULT
        # ==========================================

        st.markdown(f"""
        <div class="result-box">

        ✅ Predicted Disease: {predicted_disease[0]}

        </div>
        """, unsafe_allow_html=True)

        # ==========================================
        # CONFIDENCE SCORE
        # ==========================================

        probability = model.predict_proba(input_data)

        confidence = np.max(probability) * 100

        st.progress(int(confidence))

        st.write(f"### Prediction Confidence: {confidence:.2f}%")

        # ==========================================
        # RISK LEVEL
        # ==========================================

        if age > 60:

            st.error("⚠ High Risk Patient")

        elif age > 40:

            st.warning("⚠ Moderate Risk Patient")

        else:

            st.success("✅ Low Risk Patient")

        # ==========================================
        # RECOMMENDATIONS
        # ==========================================

        st.subheader("💊 Personalized Recommendations")

        st.markdown("""
        <div class="recommend-box">

        ✔ Maintain proper hydration<br><br>

        ✔ Take sufficient rest<br><br>

        ✔ Monitor symptoms regularly<br><br>

        ✔ Consult a healthcare professional if symptoms increase

        </div>
        """, unsafe_allow_html=True)

        # ==========================================
        # DIET
        # ==========================================

        st.subheader("🥗 Diet Suggestions")

        st.write("""
        • Eat nutritious foods  
        • Increase fruit intake  
        • Avoid oily foods  
        • Drink plenty of water  
        """)

        # ==========================================
        # EXERCISE
        # ==========================================

        st.subheader("🏃 Exercise Suggestions")

        st.write("""
        • Light walking  
        • Breathing exercises  
        • Regular stretching  
        • Meditation / Yoga  
        """)

# ==========================================
# PAGE 2 - ANALYTICS DASHBOARD
# ==========================================

else:

    st.title("📊 Healthcare Analytics Dashboard")

    st.markdown("### Data Insights & Patient Health Trends")

    st.write("")

    # ==========================================
    # METRICS
    # ==========================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="metric-card">
        <h3>Total Patients</h3>
        <h1>349</h1>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="metric-card">
        <h3>Total Diseases</h3>
        <h1>116</h1>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="metric-card">
        <h3>Model Accuracy</h3>
        <h1>37%</h1>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # ==========================================
    # CHARTS
    # ==========================================

    chart1, chart2 = st.columns(2)

    with chart1:

        disease_data = pd.DataFrame({
            "Disease": [
                "Asthma",
                "Stroke",
                "Osteoporosis",
                "Diabetes",
                "Hypertension"
            ],
            "Count": [23, 16, 14, 10, 10]
        })

        fig1 = px.bar(
            disease_data,
            x="Disease",
            y="Count",
            color="Count",
            title="Top Diseases"
        )

        fig1.update_layout(
            height=320,
            title_font_size=22
        )

        st.plotly_chart(fig1, use_container_width=True)

    with chart2:

        risk_data = pd.DataFrame({
            "Risk": ["Low", "Medium", "High"],
            "Count": [61, 199, 89]
        })

        fig2 = px.pie(
            risk_data,
            names="Risk",
            values="Count",
            title="Risk Level Distribution",
            hole=0.5
        )

        fig2.update_layout(
            height=320,
            title_font_size=22
        )

        st.plotly_chart(fig2, use_container_width=True)

    # ==========================================
    # GENDER DISTRIBUTION
    # ==========================================

    gender_data = pd.DataFrame({
        "Gender": ["Male", "Female"],
        "Count": [173, 176]
    })

    fig3 = px.bar(
        gender_data,
        x="Gender",
        y="Count",
        color="Gender",
        title="Gender Distribution"
    )

    fig3.update_layout(
        height=320,
        title_font_size=22
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==========================================
    # INSIGHTS
    # ==========================================

    st.subheader("📌 Key Insights")

    st.info("""
    ✔ Most patients belong to medium risk category.

    ✔ Asthma is the most common disease in the dataset.

    ✔ Gender distribution is balanced.

    ✔ Healthcare analytics helps in early disease prediction.
    """)

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style='text-align:center'>

### 🏥 AI Healthcare Recommendation System

Developed using Machine Learning & Streamlit

Made by Harshita Prajapati ❤️

</div>
""", unsafe_allow_html=True)

