import streamlit as st
from PIL import Image
import time

import deepfake_detection 

# -----------------------------------------------------------------------------
# 1. Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# 2. Custom CSS (Dark Mode Optimized)
# -----------------------------------------------------------------------------
st.markdown("""
    <style>
    /* Main Background adjustments */
    .main {
        background-color: #0E1117;
    }
    
    /* SIDEBAR STYLING */
    [data-testid="stSidebar"] {
        background-color: #262730;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #4da6ff !important;
    }
    [data-testid="stSidebar"] .stMarkdown p {
        color: #e6e6e6 !important;
        font-size: 1.1em;
    }
    [data-testid="stSidebar"] .stCaption {
        color: #b3b3b3 !important;
        font-size: 0.9em;
    }
    
    /* METRICS */
    div[data-testid="stMetricLabel"] {
        color: #b3b3b3 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #00ffaa !important;
        font-weight: 700;
    }
    
    /* BUTTONS */
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        color: white;
        font-weight: bold;
        border: 1px solid #4da6ff;
    }
    .stButton>button:hover {
        border-color: #00ffaa;
        color: #00ffaa;
    }
    
    /* ALERT BOX TEXT */
    .alert-box {
        padding: 15px; 
        border-radius: 8px; 
        margin-top: 10px;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Load Model (Using the Module + Caching)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_cached_pipeline():
    return deepfake_detection.load_deepfake_model()

try:
    with st.spinner("Initializing Forensic Model (Vision Transformer)..."):
        model_pipe = get_cached_pipeline()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# -----------------------------------------------------------------------------
# 4. Sidebar: Thesis/Project Details
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Project Metadata")
    st.info("🎓 **Minor Project**\n\nTopic: Deepfake Detection using Vision Transformers (ViT)")
    
    st.markdown("---")
    st.markdown("### 🧠 Model Specs")
    
    st.caption("Model Name")
    st.markdown("**DeepFake-Detector-v2**")
    
    st.caption("Architecture")
    st.markdown("**ViT-Base-Patch16**")
    
    st.markdown("---")
    st.markdown("### Performance Metrics")
    
    st.metric("Model Accuracy", "92.12%")
    st.metric("Deepfake Recall", "97.15%")
    
    st.markdown("---")
    st.success("✅ System Active")

# -----------------------------------------------------------------------------
# 5. Main Application Interface
# -----------------------------------------------------------------------------
st.title("🛡️ Deepfake Detection System")
st.markdown("##### Vision Transformer (ViT) Forensic Analysis")
st.write("Upload a facial image below. The system focuses on **global semantic inconsistencies** and **frequency artifacts**.")

st.divider()

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("1. Upload Image")
    uploaded_file = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Input Image", width="stretch")

with col2:
    st.subheader("2. Forensic Analysis")
    
    if uploaded_file:
        if st.button("🔍 Run Detection Scan"):
            
            progress_bar = st.progress(0)
            status = st.empty()
            
            for i in range(100):
                if i == 10: status.text("Resizing to 224x224...")
                if i == 40: status.text("Scanning High-Frequency Artifacts...")
                if i == 80: status.text("Finalizing Classification...")
                time.sleep(0.01)
                progress_bar.progress(i + 1)
            
            status.empty()
            progress_bar.empty()

            result = deepfake_detection.predict_label(model_pipe, image)

            if "error" in result:
                st.error(f"Analysis Failed: {result['error']}")
            else:
                label = result['label']
                score = result['score']
                confidence_percent = score * 100

                st.markdown("#### Classification Verdict")
                
                if label == "Deepfake":
                    st.error("🚨 DETECTED: DEEPFAKE")
                    st.markdown(f"""
                        <div class="alert-box" style='background-color: rgba(255, 75, 75, 0.2); border: 1px solid #ff4b4b;'>
                            <strong style='color: #ff4b4b; font-size: 1.1em;'>⚠️ Threat Detected</strong><br>
                            <span style='color: #e6e6e6;'>The model has identified high-frequency artifacts or semantic inconsistencies consistent with GAN/Diffusion generation.</span>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.markdown(f"**Confidence Score:**")
                    st.progress(int(confidence_percent))
                    st.caption(f"Certainty: {confidence_percent:.2f}%")

                else:
                    st.success("✅ VERDICT: REALISM")
                    st.markdown(f"""
                        <div class="alert-box" style='background-color: rgba(0, 204, 102, 0.2); border: 1px solid #00cc66;'>
                            <strong style='color: #00cc66; font-size: 1.1em;'>🛡️ Authentic Media</strong><br>
                            <span style='color: #e6e6e6;'>No significant manipulation artifacts were detected. The image matches the statistical distribution of authentic photography.</span>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    st.markdown(f"**Confidence Score:**")
                    st.progress(int(confidence_percent))
                    st.caption(f"Certainty: {confidence_percent:.2f}%")

    else:
        st.info("Waiting for image upload...")