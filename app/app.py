
from pathlib import Path

import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgroVision AI | Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #f5f8f4;
    }

    [data-testid="stSidebar"] {
        background-color: #102a22;
    }

    [data-testid="stSidebar"] * {
        color: #ffffff;
    }

    .hero {
        background: linear-gradient(120deg, #123c2d, #24734b);
        padding: 38px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 42px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #e2f3e8;
        font-size: 17px;
    }

    .metric-card {
        background: white;
        padding: 22px;
        border-radius: 14px;
        border: 1px solid #e3ebe3;
        box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    }

    .metric-label {
        color: #607568;
        font-size: 14px;
    }

    .metric-value {
        color: #176b43;
        font-size: 29px;
        font-weight: 700;
    }

    .module-card {
        background: white;
        padding: 24px;
        border-radius: 14px;
        border: 1px solid #e3ebe3;
        min-height: 190px;
    }

    .module-card h3 {
        color: #176b43;
    }

    .footer {
        text-align: center;
        color: #718078;
        padding: 25px;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🌱 AgroVision AI")
    st.caption("Smart Agriculture Intelligence")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Dashboard")
    st.markdown("🍅 Disease Detection")
    st.markdown("🌾 Crop Yield Prediction")
    st.markdown("📊 Model Analytics")

    st.divider()

    st.caption("AI-powered agricultural decision support")

# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌱 AgroVision AI</h1>
    <p>
        Intelligent Agriculture Through Machine Learning
        and Deep Learning
    </p>
    <p>
        Detect tomato leaf diseases and predict crop yields
        using AI-powered models.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# MODEL PERFORMANCE METRICS
# --------------------------------------------------

st.subheader("📈 Model Performance Overview")

col1, col2, col3, col4 = st.columns(4)

metrics = [
    (col1, "Disease Detection Accuracy", "92.20%"),
    (col2, "Crop Yield Model R²", "95.22%"),
    (col3, "Disease Classes", "10"),
    (col4, "Crop Categories", "10"),
]

for column, label, value in metrics:
    with column:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Disease accuracy: fine-tuned MobileNetV2 official test set. "
    "Crop-yield R²: final Random Forest test evaluation."
)

st.divider()

# --------------------------------------------------
# PROJECT MODULES
# --------------------------------------------------

st.subheader("🚀 Explore AgroVision AI")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="module-card">
        <h3>🍅 Tomato Disease Detection</h3>
        <p>
            Upload a tomato leaf image to classify it into
            one of ten disease or healthy categories.
        </p>
        <p><b>Deep Learning:</b> Fine-tuned MobileNetV2</p>
        <p><b>Test Accuracy:</b> 92.20%</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Open Disease Detection",
        use_container_width=True
    ):
        st.switch_page("pages/1_Disease_Detection.py")

with col2:
    st.markdown("""
    <div class="module-card">
        <h3>🌾 Crop Yield Prediction</h3>
        <p>
            Estimate crop yield using agricultural and
            environmental input features.
        </p>
        <p><b>Machine Learning:</b> Random Forest Regressor</p>
        <p><b>Test R² Score:</b> 95.22%</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "Open Crop Yield Prediction",
        use_container_width=True
    ):
        st.switch_page("pages/2_Crop_Yield_Prediction.py")

st.divider()

# --------------------------------------------------
# TECHNOLOGY STACK
# --------------------------------------------------

st.subheader("🛠️ Technology Stack")

tech1, tech2, tech3, tech4 = st.columns(4)

tech1.info("**Python**\n\nCore programming")
tech2.info("**TensorFlow**\n\nDeep Learning")
tech3.info("**Scikit-learn**\n\nMachine Learning")
tech4.info("**Streamlit**\n\nWeb Application")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    AgroVision AI | AI-Powered Smart Agriculture<br>
    Educational and research demonstration project.
</div>
""", unsafe_allow_html=True)
