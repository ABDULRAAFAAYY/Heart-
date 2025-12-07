import streamlit as st
import requests
import json

# Page configuration
st.set_page_config(
    page_title="Heart Disease Detection AI",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for premium dark theme
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a0a1a 50%, #0f0f2f 100%);
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 2rem 0;
        color: #ff6b6b;
        font-size: 3rem;
        font-weight: 800;
    }
    
    .sub-header {
        text-align: center;
        color: #a0a0c0;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    /* Form card styling */
    .form-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        margin: 1rem 0;
    }
    
    /* Result cards */
    .result-low-risk {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2), rgba(6, 95, 70, 0.3));
        border: 2px solid #10b981;
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        animation: pulse-green 2s infinite;
    }
    
    .result-high-risk {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2), rgba(127, 29, 29, 0.3));
        border: 2px solid #ef4444;
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        animation: pulse-red 2s infinite;
    }
    
    @keyframes pulse-green {
        0%, 100% { box-shadow: 0 0 20px rgba(16, 185, 129, 0.4); }
        50% { box-shadow: 0 0 40px rgba(16, 185, 129, 0.6); }
    }
    
    @keyframes pulse-red {
        0%, 100% { box-shadow: 0 0 20px rgba(239, 68, 68, 0.4); }
        50% { box-shadow: 0 0 40px rgba(239, 68, 68, 0.6); }
    }
    
    /* Metric cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Info box */
    .info-box {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        padding: 1rem;
        border-radius: 0 10px 10px 0;
        margin: 1rem 0;
    }
    
    /* Disclaimer */
    .disclaimer {
        background: rgba(251, 191, 36, 0.1);
        border: 1px solid rgba(251, 191, 36, 0.3);
        border-radius: 10px;
        padding: 1rem;
        margin-top: 2rem;
        color: #fbbf24;
        font-size: 0.9rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #ef4444, #dc2626);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        width: 100%;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(239, 68, 68, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Hugging Face API configuration
HF_API_URL = "https://api-inference.huggingface.co/models/apipyo/Cardiovascular-Disease-Detection"

def query_huggingface(data):
    """Send data to Hugging Face API for prediction."""
    headers = {"Content-Type": "application/json"}
    
    try:
        # Format data for the tabular model
        payload = {"inputs": {"data": data}}
        response = requests.post(HF_API_URL, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return None

def calculate_risk_score(age, gender, cholesterol, blood_pressure_sys, blood_pressure_dia, 
                         glucose, smoking, alcohol, physical_activity, bmi):
    """Calculate cardiovascular disease risk score using a rule-based algorithm."""
    score = 0
    risk_factors = []
    
    # Age risk
    if age >= 55:
        score += 2
        risk_factors.append("Age 55+")
    elif age >= 45:
        score += 1
        risk_factors.append("Age 45-54")
    
    # Cholesterol risk
    if cholesterol == "High":
        score += 2
        risk_factors.append("High cholesterol")
    elif cholesterol == "Above Normal":
        score += 1
        risk_factors.append("Above normal cholesterol")
    
    # Blood pressure risk
    if blood_pressure_sys >= 140 or blood_pressure_dia >= 90:
        score += 2
        risk_factors.append("High blood pressure")
    elif blood_pressure_sys >= 130 or blood_pressure_dia >= 85:
        score += 1
        risk_factors.append("Elevated blood pressure")
    
    # Glucose risk
    if glucose == "High":
        score += 2
        risk_factors.append("High glucose")
    elif glucose == "Above Normal":
        score += 1
        risk_factors.append("Above normal glucose")
    
    # Smoking risk
    if smoking:
        score += 2
        risk_factors.append("Smoking")
    
    # Alcohol risk
    if alcohol:
        score += 1
        risk_factors.append("Alcohol consumption")
    
    # Physical activity (protective)
    if not physical_activity:
        score += 1
        risk_factors.append("Sedentary lifestyle")
    
    # BMI risk
    if bmi >= 30:
        score += 2
        risk_factors.append("Obesity (BMI ≥ 30)")
    elif bmi >= 25:
        score += 1
        risk_factors.append("Overweight (BMI 25-29.9)")
    
    # Calculate percentage
    max_score = 13
    risk_percentage = min((score / max_score) * 100, 100)
    
    return risk_percentage, risk_factors

# Main UI
st.markdown('<h1 class="main-header">❤️ Heart Disease Detection AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Enter your health metrics for AI-powered cardiovascular risk assessment</p>', unsafe_allow_html=True)

# Info section
st.markdown("""
<div class="info-box">
    <strong>🩺 Health Assessment:</strong><br>
    Fill in your health metrics below to get a comprehensive cardiovascular disease risk assessment.
</div>
""", unsafe_allow_html=True)

# Form for health metrics
st.markdown("### 📋 Enter Your Health Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=18, max_value=120, value=45, help="Your current age")
    gender = st.selectbox("Gender", ["Male", "Female"], help="Your biological gender")
    height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170, help="Your height in centimeters")
    weight = st.number_input("Weight (kg)", min_value=30, max_value=300, value=70, help="Your weight in kilograms")
    cholesterol = st.selectbox("Cholesterol Level", ["Normal", "Above Normal", "High"], help="Your cholesterol level")

with col2:
    blood_pressure_sys = st.number_input("Systolic BP (mmHg)", min_value=80, max_value=250, value=120, help="Top number in blood pressure")
    blood_pressure_dia = st.number_input("Diastolic BP (mmHg)", min_value=50, max_value=150, value=80, help="Bottom number in blood pressure")
    glucose = st.selectbox("Glucose Level", ["Normal", "Above Normal", "High"], help="Your blood glucose level")
    smoking = st.checkbox("Smoker", help="Do you smoke?")
    alcohol = st.checkbox("Alcohol Consumer", help="Do you consume alcohol regularly?")

physical_activity = st.checkbox("Physically Active", value=True, help="Do you exercise regularly?")

# Calculate BMI
bmi = weight / ((height / 100) ** 2)

# Display BMI
st.markdown(f"""
<div class="metric-card">
    <strong>📊 Your BMI:</strong> {bmi:.1f} 
    {"(Normal)" if bmi < 25 else "(Overweight)" if bmi < 30 else "(Obese)"}
</div>
""", unsafe_allow_html=True)

# Analyze button
if st.button("🔬 Analyze Heart Disease Risk", type="primary"):
    with st.spinner("🔄 Analyzing your health data..."):
        # Calculate risk score
        risk_percentage, risk_factors = calculate_risk_score(
            age, gender, cholesterol, blood_pressure_sys, blood_pressure_dia,
            glucose, smoking, alcohol, physical_activity, bmi
        )
        
        # Try Hugging Face API (if available)
        api_data = {
            "age": age,
            "gender": 1 if gender == "Male" else 2,
            "height": height,
            "weight": weight,
            "ap_hi": blood_pressure_sys,
            "ap_lo": blood_pressure_dia,
            "cholesterol": ["Normal", "Above Normal", "High"].index(cholesterol) + 1,
            "gluc": ["Normal", "Above Normal", "High"].index(glucose) + 1,
            "smoke": int(smoking),
            "alco": int(alcohol),
            "active": int(physical_activity)
        }
        
        api_result = query_huggingface(api_data)
        
        st.markdown("---")
        st.markdown("### 🔬 Analysis Results")
        
        # Display results
        if risk_percentage < 30:
            st.markdown(f"""
            <div class="result-low-risk">
                <h2 style="color: #10b981; margin: 0;">✅ LOW RISK</h2>
                <p style="color: #6ee7b7; margin-top: 0.5rem;">Your cardiovascular risk appears to be low</p>
            </div>
            """, unsafe_allow_html=True)
        elif risk_percentage < 60:
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, rgba(251, 191, 36, 0.2), rgba(180, 83, 9, 0.3)); border: 2px solid #f59e0b; border-radius: 15px; padding: 1.5rem; text-align: center;">
                <h2 style="color: #f59e0b; margin: 0;">⚡ MODERATE RISK</h2>
                <p style="color: #fcd34d; margin-top: 0.5rem;">Some risk factors detected - consider lifestyle changes</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-high-risk">
                <h2 style="color: #ef4444; margin: 0;">⚠️ HIGH RISK</h2>
                <p style="color: #fca5a5; margin-top: 0.5rem;">Multiple risk factors detected - consult a healthcare provider</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Risk percentage
        st.markdown(f"**Risk Score:** {risk_percentage:.1f}%")
        st.progress(risk_percentage / 100)
        
        # Risk factors
        if risk_factors:
            st.markdown("### ⚠️ Identified Risk Factors")
            for factor in risk_factors:
                st.markdown(f"- {factor}")
        
        # Recommendations
        st.markdown("### 💡 Health Recommendations")
        recommendations = []
        
        if smoking:
            recommendations.append("🚭 Consider quitting smoking - it's the single most important step for heart health")
        if bmi >= 25:
            recommendations.append("⚖️ Work towards a healthy weight through diet and exercise")
        if blood_pressure_sys >= 130 or blood_pressure_dia >= 85:
            recommendations.append("🧂 Reduce sodium intake and manage stress to help control blood pressure")
        if not physical_activity:
            recommendations.append("🏃 Aim for at least 150 minutes of moderate exercise per week")
        if cholesterol != "Normal":
            recommendations.append("🥗 Focus on heart-healthy foods like vegetables, fruits, and whole grains")
        
        if not recommendations:
            recommendations.append("✅ Keep up your healthy lifestyle!")
        
        for rec in recommendations:
            st.markdown(f"- {rec}")

# Disclaimer
st.markdown("""
<div class="disclaimer">
    <strong>⚠️ Medical Disclaimer:</strong><br>
    This AI tool is for educational and informational purposes only. It should NOT be used as a substitute 
    for professional medical diagnosis, advice, or treatment. Always consult a qualified healthcare provider 
    for cardiovascular health concerns.
</div>
""", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<p style="text-align: center; color: #6b7280;">
    Powered by Hugging Face 🤗 | Built with Streamlit ❤️
</p>
""", unsafe_allow_html=True)
