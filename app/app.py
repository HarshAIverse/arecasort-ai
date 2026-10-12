import os
import sys
import base64
import pickle
import requests
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# Ensure local imports work when running from app or root
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from preprocessing import process_arecanut_image_steps, preprocess_and_convert_to_array
from utils import save_uploaded_file

load_dotenv()

# Page configuration
st.set_page_config(
    page_title="ArecaSort AI | Quality Grading & Sorting System",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Base64 helper for logo & images
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

logo_path = os.path.join(current_dir, "arecanut-logo.png")
logo_base64 = get_base64_image(logo_path)
logo_img_tag = (
    f'<img src="data:image/png;base64,{logo_base64}" class="brand-logo-img" alt="ArecaSort AI Logo">'
    if logo_base64 else '<span style="font-size: 2.2rem; margin-right: 12px;">🌴</span>'
)

# Load the trained model dynamically
model_candidates = [
    os.path.join(root_dir, "models", "bagging+dtree+voting+data3(bag5)"),
    os.path.join(current_dir, "..", "models", "bagging+dtree+voting+data3(bag5)"),
    os.path.join(os.getcwd(), "models", "bagging+dtree+voting+data3(bag5)")
]

model = None
for path in model_candidates:
    if os.path.exists(path):
        try:
            with open(path, "rb") as model_file:
                model = pickle.load(model_file)
                break
        except Exception:
            continue

# Weather fetcher with free fallback & agronomic drying advisory
def get_weather(location):
    api_key = os.getenv("WEATHER_API_KEY")
    if api_key:
        try:
            url = f"http://api.weatherstack.com/current?access_key={api_key}&query={location}"
            response = requests.get(url, timeout=5)
            data = response.json()
            if "current" in data:
                temp_c = int(data['current']['temperature'])
                humidity = int(data['current']['humidity'])
                return format_weather_data(
                    source="WeatherStack Satellite",
                    location=f"{data['location']['name']}, {data['location']['region']}",
                    temp=temp_c,
                    condition=data['current']['weather_descriptions'][0] if data['current'].get('weather_descriptions') else "Clear",
                    wind_speed=data['current']['wind_speed'],
                    wind_dir=data['current']['wind_dir'],
                    humidity=humidity,
                    uv=data['current'].get('uv_index', '3')
                )
        except Exception:
            pass

    # Free high-precision fallback via wttr.in
    try:
        url = f"https://wttr.in/{requests.utils.quote(location)}?format=j1"
        response = requests.get(url, timeout=5)
        data = response.json()
        curr = data['current_condition'][0]
        area = data['nearest_area'][0]
        area_name = area.get('areaName', [{}])[0].get('value', location)
        region = area.get('region', [{}])[0].get('value', 'India')
        temp_c = int(curr['temp_C'])
        humidity = int(curr['humidity'])
        return format_weather_data(
            source="Live Agrometeorology Feed",
            location=f"{area_name}, {region}",
            temp=temp_c,
            condition=curr['weatherDesc'][0]['value'],
            wind_speed=curr['windspeedKmph'],
            wind_dir=curr['winddir16Point'],
            humidity=humidity,
            uv=curr.get('uvIndex', '4')
        )
    except Exception:
        return None

def format_weather_data(source, location, temp, condition, wind_speed, wind_dir, humidity, uv):
    # Dynamic farm drying advisory based on meteorological parameters
    if humidity < 55 and temp >= 25:
        drying_advisory = "Optimal Sun Drying: Moisture dissipation is rapid. Turn batches every 3 hours for uniform chali curing."
        drying_badge = "🟢 Peak Drying Conditions"
        drying_color = "#10b981"
    elif humidity >= 75:
        drying_advisory = "High Moisture Alert: Delay open yard drying or use polyhouse dryers to prevent Kole Roga fungal spore growth."
        drying_badge = "🔴 High Humidity Alert"
        drying_color = "#ef4444"
    else:
        drying_advisory = "Moderate Conditions: Steady drying rate. Monitor nut kernel temperature to avoid case hardening."
        drying_badge = "🟡 Moderate Drying"
        drying_color = "#f59e0b"

    return {
        "source": source,
        "location": location,
        "temp": f"{temp}°C",
        "condition": condition,
        "wind": f"{wind_speed} km/h • {wind_dir}",
        "humidity": f"{humidity}%",
        "uv": uv,
        "drying_advisory": drying_advisory,
        "drying_badge": drying_badge,
        "drying_color": drying_color
    }

# News fetcher
def get_agriculture_news():
    api_key = os.getenv("NEWS_API_KEY")
    if api_key:
        try:
            url = f"https://newsapi.org/v2/everything?q=agriculture+india+arecanut&apiKey={api_key}"
            response = requests.get(url, timeout=5)
            data = response.json()
            articles = data.get('articles', [])
            if articles:
                return articles[:4]
        except Exception:
            pass

    return [
        {
            "tag": "APMC MARKET TRENDS",
            "title": "CAMPCO & Coastal APMC Report High Demand for Grade 1 Chali Lots",
            "source": "Krishi Jagran",
            "summary": "Prime dried arecanuts with unblemished kernels continue to command premium prices, creating strong incentives for machine-sorted batches.",
            "url": "https://krishijagran.com/"
        },
        {
            "tag": "PLANT PATHOLOGY",
            "title": "ICAR-CPCRI Updates Guidance on Fruit Rot (Kole Roga) Prevention",
            "source": "ICAR - CPCRI",
            "summary": "Proactive application of 1% Bordeaux mixture combined with automated sorting removes infected nuts before drying yard cross-contamination.",
            "url": "https://cpcri.icar.gov.in/"
        },
        {
            "tag": "AI IN AGRICULTURE",
            "title": "Machine Vision Grading Deployed Across Karnataka & Kerala Cooperatives",
            "summary": "Directional gradient filtering and Sobel texture matrices allow instant classification between whole Chali, Gotu, and defective Kole nuts.",
            "source": "AgriTech India",
            "url": "https://agricoop.nic.in/"
        },
        {
            "tag": "CROP ADVISORY",
            "title": "Horticultural Directorate Releases Post-Harvest Curing Protocols",
            "summary": "Controlled moisture loss protocols help retain arecanut density and minimize outer fungal spotting in coastal plantations.",
            "source": "Karnataka Horticulture",
            "url": "https://horticulture.karnataka.gov.in/"
        }
    ]

# Embedded Custom Design System (CSS)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800;900&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global reset and dark theme background */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #06090e;
        background-image: 
            radial-gradient(circle at 15% 15%, rgba(16, 185, 129, 0.08) 0%, transparent 45%),
            radial-gradient(circle at 85% 25%, rgba(6, 182, 212, 0.07) 0%, transparent 40%),
            radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.05) 0%, transparent 50%);
        background-attachment: fixed;
        color: #e2e8f0;
    }

    /* Hide standard Streamlit header and decoration */
    #MainMenu, header, footer {visibility: hidden;}
    .stDecoration {display:none;}
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 95rem;
    }

    /* Top Brand Navigation HUD */
    .brand-hud {
        background: rgba(13, 19, 32, 0.75);
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 20px;
        padding: 16px 28px;
        margin-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 12px 35px -10px rgba(0, 0, 0, 0.5), 0 0 20px rgba(16, 185, 129, 0.12);
        backdrop-filter: blur(16px);
    }

    .brand-left {
        display: flex;
        align-items: center;
        gap: 16px;
    }

    .brand-logo-img {
        width: 50px;
        height: 50px;
        border-radius: 12px;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.4);
        border: 1.5px solid rgba(52, 211, 153, 0.4);
    }

    .brand-title-text {
        font-family: 'Outfit', sans-serif;
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #f8fafc 0%, #4ade80 50%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.1;
        letter-spacing: -0.8px;
    }

    .brand-tagline {
        color: #94a3b8;
        font-size: 0.88rem;
        font-weight: 500;
        margin: 3px 0 0 0;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .brand-right {
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .author-pill {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(6, 182, 212, 0.12) 100%);
        border: 1px solid rgba(52, 211, 153, 0.35);
        color: #34d399;
        padding: 8px 16px;
        border-radius: 999px;
        font-size: 0.84rem;
        font-weight: 600;
        letter-spacing: 0.2px;
        box-shadow: 0 0 15px rgba(16, 185, 129, 0.15);
    }

    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        background-color: #10b981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10b981;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }

    @keyframes pulse {
        0% { transform: scale(0.95); opacity: 0.7; }
        50% { transform: scale(1.15); opacity: 1; }
        100% { transform: scale(0.95); opacity: 0.7; }
    }

    /* Metric HUD Ribbon */
    .metric-ribbon {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-bottom: 24px;
    }

    .metric-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 14px 18px;
        backdrop-filter: blur(12px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(52, 211, 153, 0.3);
    }

    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.8px;
        color: #64748b;
        margin-bottom: 4px;
    }

    .metric-value {
        font-family: 'Outfit', sans-serif;
        font-size: 1.55rem;
        font-weight: 700;
        color: #f1f5f9;
    }

    .metric-sub {
        font-size: 0.76rem;
        color: #10b981;
        margin-top: 2px;
    }

    /* Main Glass Card Containers */
    .panel-card {
        background: rgba(13, 20, 36, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 18px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(16px);
    }

    .panel-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 18px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        padding-bottom: 12px;
    }

    .panel-title {
        font-family: 'Outfit', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #f8fafc;
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0;
    }

    /* Section Tabs and Streamlit Overrides */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: rgba(15, 23, 42, 0.6);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 0.88rem;
        color: #94a3b8;
        border: none !important;
        background-color: transparent !important;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.25) 0%, rgba(6, 182, 212, 0.2) 100%) !important;
        color: #34d399 !important;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.2);
    }

    /* Streamlit Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        font-family: 'Outfit', sans-serif;
        letter-spacing: 0.3px;
        transition: all 0.2s ease;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        border: 1px solid #34d399;
        color: #ffffff;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.35);
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(16, 185, 129, 0.5);
    }

    .stButton > button[kind="secondary"] {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: #f1f5f9;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #34d399;
        color: #34d399;
        transform: translateY(-2px);
    }

    /* Pipeline gallery cards */
    .step-gallery-card {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 12px;
        margin-bottom: 16px;
        transition: transform 0.2s, border-color 0.2s;
    }
    .step-gallery-card:hover {
        border-color: rgba(52, 211, 153, 0.35);
        transform: translateY(-2px);
    }

    .step-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        padding: 2px 8px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
        margin-bottom: 6px;
    }

    /* Quality Grading Badges */
    .grade-container-1 {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 182, 212, 0.12) 100%);
        border: 2px solid #10b981;
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(16, 185, 129, 0.2), inset 0 0 20px rgba(16, 185, 129, 0.08);
        margin-top: 15px;
    }

    .grade-container-2 {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.12) 100%);
        border: 2px solid #f59e0b;
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(245, 158, 11, 0.2), inset 0 0 20px rgba(245, 158, 11, 0.08);
        margin-top: 15px;
    }

    .grade-container-3 {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.12) 100%);
        border: 2px solid #ef4444;
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 10px 30px rgba(239, 68, 68, 0.2), inset 0 0 20px rgba(239, 68, 68, 0.08);
        margin-top: 15px;
    }

    .grade-headline {
        font-family: 'Outfit', sans-serif;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }

    /* Live Weather Card Styles */
    .weather-hud {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.8) 0%, rgba(17, 30, 56, 0.8) 100%);
        border: 1px solid rgba(6, 182, 212, 0.25);
        border-radius: 18px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4);
    }

    .weather-temp-big {
        font-family: 'Outfit', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1;
        margin-right: 14px;
    }

    /* News card styles */
    .news-card-glass {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 14px;
        transition: transform 0.2s, border-color 0.2s;
    }
    .news-card-glass:hover {
        transform: translateY(-2px);
        border-color: rgba(52, 211, 153, 0.3);
    }

    .news-tag {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #38bdf8;
        letter-spacing: 0.6px;
        margin-bottom: 4px;
    }

    /* Footer styling */
    .ultra-footer {
        text-align: center;
        padding: 30px 0 15px 0;
        margin-top: 50px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        color: #64748b;
        font-size: 0.88rem;
    }
    .ultra-footer a {
        color: #34d399;
        text-decoration: none;
        font-weight: 600;
    }
    .ultra-footer a:hover {
        text-decoration: underline;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 1. Top Navigation HUD
st.markdown(
    f"""
    <div class="brand-hud">
        <div class="brand-left">
            {logo_img_tag}
            <div>
                <h1 class="brand-title-text">ArecaSort AI</h1>
                <p class="brand-tagline">
                    <span><span class="status-dot"></span>An AI-Powered Automated Areca Nut Quality Grading and Sorting System</span>
                </p>
                <p style="margin: 3px 0 0 0; font-size: 0.85rem; color: #34d399; font-weight: 600; letter-spacing: 0.2px;">
                    “Smarter Sorting, Better Quality, Zero Manual Intervention.”
                </p>
            </div>
        </div>
        <div class="brand-right">
            <div class="author-pill">
                👨‍💻 Engineered by Harshal Suryavanshi (@HarshAIverse)
            </div>
            <a href="https://github.com/HarshAIverse/ArecaSort-AI" target="_blank" style="text-decoration: none;">
                <button style="background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.15); color: #cbd5e1; padding: 7px 14px; border-radius: 8px; font-size: 0.82rem; cursor: pointer; font-weight: 600;">
                    ⭐ GitHub Source
                </button>
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# 2. Key Metrics Telemetry Ribbon
st.markdown(
    """
    <div class="metric-ribbon">
        <div class="metric-card">
            <div class="metric-label">Ensemble Model</div>
            <div class="metric-value">Bagged DTree</div>
            <div class="metric-sub">Entropy Criterion • SMOTE Balanced</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Benchmark Accuracy</div>
            <div class="metric-value">89.2%</div>
            <div class="metric-sub">Cross-Validated on Grade 1, 2, 3</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Feature Dimension</div>
            <div class="metric-value">16,384</div>
            <div class="metric-sub">128×128 Sobel Gradient Magnitude</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Computer Vision Pipeline</div>
            <div class="metric-value">6 Stages</div>
            <div class="metric-sub">rembg • CLAHE • Sobel Gradients</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Two-Column Workspace Layout
col_workspace, col_telemetry = st.columns([7, 5])

with col_workspace:
    st.markdown(
        """
        <div class="panel-header">
            <h3 class="panel-title">🔬 Diagnostic Workbench</h3>
            <span style="font-size: 0.8rem; color: #94a3b8; font-family: 'JetBrains Mono';">v1.0.0 ACTIVE</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    tab_upload, tab_sample = st.tabs(["📤 Upload Arecanut Image", "🧪 Test With Benchmark Samples"])

    uploaded_file = None

    with tab_upload:
        file_input = st.file_uploader(
            "Select an image file (JPG, PNG, WEBP, TIFF)",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
            help="For prime precision, place the arecanut centered against a contrasting background.",
            key="nut_uploader"
        )
        if file_input:
            uploaded_file = file_input

    with tab_sample:
        st.markdown("<p style='font-size:0.86rem; color:#94a3b8; margin-bottom: 12px;'>Choose a verified laboratory sample to test the pipeline immediately:</p>", unsafe_allow_html=True)
        
        sample_paths = {
            "example-image.jpg": os.path.join(root_dir, "image-preprocessing", "example-image.jpg"),
            "IMG_20241102_173526591.jpg": os.path.join(root_dir, "image-preprocessing", "IMG_20241102_173526591.jpg"),
            "temp_image.png": os.path.join(root_dir, "image-preprocessing", "input", "temp_image.png")
        }
        
        # Filter existing
        existing_samples = {k: v for k, v in sample_paths.items() if os.path.exists(v)}
        
        if existing_samples:
            s_cols = st.columns(len(existing_samples))
            for s_idx, (s_name, s_p) in enumerate(existing_samples.items()):
                with s_cols[s_idx]:
                    st.image(s_p, use_container_width=True)
                    if st.button(f"Load Sample {s_idx+1}", key=f"btn_sample_{s_idx}"):
                        st.session_state["sample_loaded"] = s_p
                        st.rerun()

    if "sample_loaded" in st.session_state and uploaded_file is None:
        uploaded_file = st.session_state["sample_loaded"]

    # Active Image Processing Section
    if uploaded_file is not None:
        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        
        preview_col, action_col = st.columns([1, 1])
        with preview_col:
            st.image(uploaded_file, caption="Target Nut Sample Loaded", width=320)
        
        with action_col:
            st.markdown(
                """
                <div style="background: rgba(15, 23, 42, 0.6); padding: 14px 18px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.06); margin-bottom: 14px;">
                    <span style="font-size: 0.8rem; color: #34d399; font-weight: 700; text-transform: uppercase;">Ready for Analysis</span>
                    <p style="font-size: 0.85rem; color: #94a3b8; margin: 4px 0 0 0;">
                        Decomposes kernel surface into 6 intermediate machine-vision tensors and produces a 16,384-dimensional feature array.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            process_btn = st.button("⚡ Execute Computer Vision Pipeline", type="primary", use_container_width=True)

        if process_btn:
            with st.spinner("Extracting multi-spectral gradients & removing background..."):
                try:
                    temp_file_path = save_uploaded_file(uploaded_file)
                    steps = process_arecanut_image_steps(temp_file_path)
                    image_array = preprocess_and_convert_to_array(temp_file_path)

                    st.session_state.steps = steps
                    st.session_state.image_array = image_array
                    st.toast("Feature extraction completed successfully!", icon="✅")
                except Exception as e:
                    st.error(f"Processing error: {e}")

        # Display Gallery of 6 Processing Steps
        if "steps" in st.session_state:
            st.markdown("---")
            st.markdown("#### 🧬 Multi-Stage Computer Vision Decomposition")
            
            steps = st.session_state.steps
            step_keys = list(steps.keys())
            
            step_descriptions = {
                "Original Image": "Raw sensor feed capture before transformation.",
                "Background Removed": "Isolates the nut body from surrounding surface noise.",
                "Resized Image (128x128)": "Normalizes kernel dimensions to a standardized 128×128 geometry.",
                "Grayscale Image": "Collapses chromatic layers into pure luminance intensities.",
                "CLAHE Enhanced Image": "Amplifies subtle kernel ridges, cracks, and rot spots.",
                "Sharpened Image": "High-pass filter enhances boundary transitions and fissures.",
                "Sobel Gradient Magnitude": "Computes directional derivatives (G = √(Gx² + Gy²)) for classification."
            }

            for i in range(0, len(step_keys), 3):
                chunk = step_keys[i:i + 3]
                cols = st.columns(3)
                for c_idx, key in enumerate(chunk):
                    idx = i + c_idx
                    desc_text = step_descriptions.get(key, "Computer vision tensor transformation.")
                    with cols[c_idx]:
                        st.markdown(
                            f"""
                            <div class="step-gallery-card">
                                <span class="step-tag">STAGE 0{idx+1}</span>
                                <div style="font-size: 0.88rem; font-weight: 700; color: #f1f5f9; margin-bottom: 4px;">{key}</div>
                                <div style="font-size: 0.74rem; color: #94a3b8; margin-bottom: 8px;">{desc_text}</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        st.image(steps[key], use_container_width=True)

            # Quality Classification Action
            st.markdown("---")
            st.markdown("#### 🏷️ Intelligent Quality Grading")
            
            eval_btn = st.button("🎯 Predict Quality Grade (DTree Classifier)", type="secondary", use_container_width=True)
            
            if eval_btn:
                if model is not None and "image_array" in st.session_state:
                    with st.spinner("Evaluating kernel feature vector across Decision Tree boundaries..."):
                        pred = model.predict([st.session_state.image_array])[0]
                        st.session_state.prediction = pred
                else:
                    st.error("Model file not loaded. Verify models/ directory.")

            if "prediction" in st.session_state:
                pred = st.session_state.prediction
                if pred == 1:
                    st.markdown(
                        """
                        <div class="grade-container-1">
                            <h2 class="grade-headline" style="color: #4ade80;">
                                🏆 Grade 1: Prime Chali Quality
                            </h2>
                            <p style="margin: 8px 0 4px 0; font-size: 1.05rem; font-weight: 600; color: #e2e8f0;">
                                Top-Tier Whole Dried Nut • Maximum Commercial APMC Valuation
                            </p>
                            <p style="font-size: 0.88rem; color: #a7f3d0; margin-bottom: 12px;">
                                <b>Visual Indicators:</b> Dense kernel mass, zero Kole Roga fungal decay, uniform brown interior, fully matured.
                            </p>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.82rem; color: #dcfce7; background: rgba(0,0,0,0.25); padding: 10px; border-radius: 8px;">
                                <div><b>Market Recommendation:</b> Prime lot auction</div>
                                <div><b>Moisture Recommendation:</b> Ideal (9-11%)</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                elif pred == 2:
                    st.markdown(
                        """
                        <div class="grade-container-2">
                            <h2 class="grade-headline" style="color: #fbbf24;">
                                📦 Grade 2: Standard Gotu Quality
                            </h2>
                            <p style="margin: 8px 0 4px 0; font-size: 1.05rem; font-weight: 600; color: #e2e8f0;">
                                Commercial Second Grade • Intact Outer Layer • Sound Interior Kernel
                            </p>
                            <p style="font-size: 0.88rem; color: #fde68a; margin-bottom: 12px;">
                                <b>Visual Indicators:</b> Retains characteristic white/pale outer film; internal tissue is firm with no fungal penetration.
                            </p>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.82rem; color: #fef3c7; background: rgba(0,0,0,0.25); padding: 10px; border-radius: 8px;">
                                <div><b>Market Recommendation:</b> Standard industrial / retail trade</div>
                                <div><b>Moisture Recommendation:</b> 11-13%</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        """
                        <div class="grade-container-3">
                            <h2 class="grade-headline" style="color: #f87171;">
                                ⚠️ Grade 3: Kole / Defective Quality
                            </h2>
                            <p style="margin: 8px 0 4px 0; font-size: 1.05rem; font-weight: 600; color: #e2e8f0;">
                                Low Grade / Diseased / Discolored • Culling Advised
                            </p>
                            <p style="font-size: 0.88rem; color: #fecaca; margin-bottom: 12px;">
                                <b>Visual Indicators:</b> Damage from fruit rot (Kole Roga / Phytophthora meadii), cracked shell, blackened kernel.
                            </p>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.82rem; color: #fee2e2; background: rgba(0,0,0,0.25); padding: 10px; border-radius: 8px;">
                                <div><b>Market Recommendation:</b> Cull or separate to protect lot reputation</div>
                                <div><b>Biosecurity Advisory:</b> Isolate to avoid fungal spore spread</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

with col_telemetry:
    # 1. Live Weather & Drying Telemetry Widget
    st.markdown(
        """
        <div class="panel-header">
            <h3 class="panel-title">🌦️ Microclimate & Curing Telemetry</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    loc_c1, loc_c2 = st.columns([3, 1])
    with loc_c1:
        selected_city = st.text_input("Enter farming district/taluk:", value="Bengaluru", label_visibility="collapsed")
    with loc_c2:
        fetch_w = st.button("Refresh", key="fetch_weather_btn")

    weather_data = get_weather(selected_city)
    if weather_data:
        st.markdown(
            f"""
            <div class="weather-hud">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <span style="font-size: 0.95rem; font-weight: 700; color: #38bdf8;">📍 {weather_data['location']}</span>
                    <span style="font-size: 0.72rem; color: #64748b; font-family: 'JetBrains Mono';">{weather_data['source']}</span>
                </div>
                <div style="display: flex; align-items: center; margin: 10px 0;">
                    <span class="weather-temp-big">{weather_data['temp']}</span>
                    <div>
                        <div style="font-size: 1.1rem; font-weight: 600; color: #f8fafc;">{weather_data['condition']}</div>
                        <div style="font-size: 0.8rem; color: #94a3b8;">Wind: {weather_data['wind']}</div>
                    </div>
                </div>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 12px 0; background: rgba(0,0,0,0.25); padding: 8px 12px; border-radius: 10px;">
                    <div style="font-size: 0.8rem; color: #cbd5e1;">💧 <b>Humidity:</b> {weather_data['humidity']}</div>
                    <div style="font-size: 0.8rem; color: #cbd5e1;">☀️ <b>UV Index:</b> {weather_data['uv']}</div>
                </div>
                <div style="border-top: 1px solid rgba(255,255,255,0.06); padding-top: 10px; margin-top: 10px;">
                    <span style="font-size: 0.75rem; font-weight: 700; color: {weather_data['drying_color']}; text-transform: uppercase;">
                        {weather_data['drying_badge']}
                    </span>
                    <p style="font-size: 0.8rem; color: #94a3b8; margin: 3px 0 0 0;">
                        {weather_data['drying_advisory']}
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 2. Agricultural News & Price Bulletin
    st.markdown(
        """
        <div class="panel-header" style="margin-top: 25px;">
            <h3 class="panel-title">📰 Arecanut Market Intelligence</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    news_items = get_agriculture_news()
    for item in news_items:
        tag = item.get("tag", "AGRICULTURAL BULLETIN")
        title = item.get("title", "Market Update")
        source = item.get("source", {}).get("name", "Agri Desk") if isinstance(item.get("source"), dict) else item.get("source", "Agri Desk")
        desc = item.get("description", item.get("summary", ""))
        url = item.get("url", "https://krishijagran.com/")
        
        st.markdown(
            f"""
            <div class="news-card-glass">
                <div class="news-tag">{tag} • {source}</div>
                <div style="font-size: 0.92rem; font-weight: 700; color: #f8fafc; margin-bottom: 5px; line-height: 1.3;">
                    {title}
                </div>
                <div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 10px; line-height: 1.4;">
                    {desc[:130]}...
                </div>
                <a href="{url}" target="_blank" style="color: #34d399; font-size: 0.8rem; text-decoration: none; font-weight: 600;">
                    Read Official Dispatch ↗
                </a>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 3. Quality Standard Reference Matrix
    st.markdown(
        """
        <div class="panel-header" style="margin-top: 25px;">
            <h3 class="panel-title">📚 Official APMC Grading Matrix</h3>
        </div>
        <div style="background: rgba(15, 23, 42, 0.6); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 16px;">
            <div style="margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 8px;">
                <b style="color: #4ade80;">Grade 1: Chali (ಚಾಲಿ)</b>
                <p style="font-size: 0.78rem; color: #94a3b8; margin: 2px 0 0 0;">Highest rate. Mature, whole-husk dried arecanut without hollow cavities or mold.</p>
            </div>
            <div style="margin-bottom: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); padding-bottom: 8px;">
                <b style="color: #fbbf24;">Grade 2: Gotu (ಗೋಟು)</b>
                <p style="font-size: 0.78rem; color: #94a3b8; margin: 2px 0 0 0;">Medium commercial rate. Nut carries white powdery outer residue; sound core.</p>
            </div>
            <div>
                <b style="color: #f87171;">Grade 3: Kole / Defective (ಕೊಳೆ)</b>
                <p style="font-size: 0.78rem; color: #94a3b8; margin: 2px 0 0 0;">Lowest rate. Diseased with Kole Roga (fruit rot), insect bored, or cracked.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# Clean, professional developer footer
st.markdown(
    """
    <div class="ultra-footer">
        <p>© 2025-2026 <b>ArecaSort AI</b> • Architected by <b>Harshal Suryavanshi</b> (<b>HarshAIverse</b>)</p>
        <p style="font-size: 0.82rem; margin-top: 4px;">
            <a href="https://github.com/HarshAIverse" target="_blank">GitHub Profile</a> • 
            <a href="mailto:harshalsuryavanshi1106@gmail.com">harshalsuryavanshi1106@gmail.com</a> • 
            <a href="https://github.com/HarshAIverse/ArecaSort-AI" target="_blank">ArecaSort AI Repository</a>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)