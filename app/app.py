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

# Set Streamlit page layout
st.set_page_config(
    page_title="ArecaVision | AI Arecanut Quality Classification",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to convert local image to base64 for reliable rendering in HTML
def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

logo_path = os.path.join(current_dir, "arecanut-logo.png")
logo_base64 = get_base64_image(logo_path)
logo_img_tag = f'<img src="data:image/png;base64,{logo_base64}" width="52" style="border-radius: 10px; margin-right: 14px; vertical-align: middle;">' if logo_base64 else '🌴 '

# Load the trained model dynamically
model_candidates = [
    os.path.join(root_dir, "models", "bagging+dtree+voting+data3(bag5)"),
    os.path.join(current_dir, "..", "models", "bagging+dtree+voting+data3(bag5)"),
    os.path.join(os.getcwd(), "models", "bagging+dtree+voting+data3(bag5)")
]

model = None
model_loaded_path = None
for path in model_candidates:
    if os.path.exists(path):
        try:
            with open(path, "rb") as model_file:
                model = pickle.load(model_file)
                model_loaded_path = path
                break
        except Exception:
            continue

# Weather fetcher with free fallback
def get_weather(location):
    api_key = os.getenv("WEATHER_API_KEY")
    if api_key:
        try:
            url = f"http://api.weatherstack.com/current?access_key={api_key}&query={location}"
            response = requests.get(url, timeout=5)
            data = response.json()
            if "current" in data:
                return {
                    "source": "WeatherStack",
                    "location": f"{data['location']['name']}, {data['location']['region']}",
                    "temp": f"{data['current']['temperature']}°C",
                    "condition": data['current']['weather_descriptions'][0] if data['current'].get('weather_descriptions') else "Normal",
                    "wind": f"{data['current']['wind_speed']} km/h ({data['current']['wind_dir']})",
                    "humidity": f"{data['current']['humidity']}%",
                    "uv": data['current'].get('uv_index', 'N/A'),
                    "time": data['location'].get('localtime', 'N/A')
                }
        except Exception:
            pass

    # Free fallback via wttr.in (works with zero API key required)
    try:
        url = f"https://wttr.in/{requests.utils.quote(location)}?format=j1"
        response = requests.get(url, timeout=5)
        data = response.json()
        curr = data['current_condition'][0]
        area = data['nearest_area'][0]
        area_name = area.get('areaName', [{}])[0].get('value', location)
        region = area.get('region', [{}])[0].get('value', 'India')
        return {
            "source": "Live Meteorological Feed",
            "location": f"{area_name}, {region}",
            "temp": f"{curr['temp_C']}°C",
            "condition": curr['weatherDesc'][0]['value'],
            "wind": f"{curr['windspeedKmph']} km/h ({curr['winddir16Point']})",
            "humidity": f"{curr['humidity']}%",
            "uv": curr.get('uvIndex', 'N/A'),
            "time": curr.get('localObsDateTime', 'Live')
        }
    except Exception:
        return None

# Agriculture news fetcher
def get_agriculture_news():
    api_key = os.getenv("NEWS_API_KEY")
    if api_key:
        try:
            url = f"https://newsapi.org/v2/everything?q=agriculture+india+arecanut&apiKey={api_key}"
            response = requests.get(url, timeout=5)
            news_data = response.json()
            articles = news_data.get('articles', [])
            if articles:
                return articles
        except Exception:
            pass

    # Curated live updates for Indian arecanut & horticulture farmers
    return [
        {
            "title": "CAMPCO & Directorate of Arecanut & Spices Announce Minimum Support & Market Price Trends",
            "source": {"name": "Krishi Jagran"},
            "description": "Market trends for Chali, Bette, and Gotu arecanut indicate strong demand with quality-graded lots fetching premium rates.",
            "url": "https://krishijagran.com/"
        },
        {
            "title": "ICAR-CPCRI Guidance: Managing Fruit Rot (Kole Roga) in Arecanut Plantations",
            "source": {"name": "ICAR - CPCRI"},
            "description": "Proactive 1% Bordeaux mixture spraying and proper post-harvest drying protocols protect kernel grade and value.",
            "url": "https://cpcri.icar.gov.in/"
        },
        {
            "title": "Modern Machine Vision Technologies Accelerate Precision Grading for Areca Farmers",
            "source": {"name": "AgriTech India"},
            "description": "Automated Sobel edge gradient and spectral features help separate Grade 1 Chali from Grade 2 Gotu and Grade 3 defective nuts.",
            "url": "https://agricoop.nic.in/"
        },
        {
            "title": "Horticulture Department Releases Seasonal Weather Advisory for Coastal & Malnad Karnataka",
            "source": {"name": "Horticulture Dept"},
            "description": "Farmers advised to optimize drying yard moisture levels for improved chali density and higher grade classification.",
            "url": "https://horticulture.karnataka.gov.in/"
        }
    ]

# Custom CSS for modern aesthetic styling
st.markdown(
    """
    <style>
    /* Main app styles */
    .stApp {
        background: linear-gradient(135deg, #090d16 0%, #0d1527 50%, #08111e 100%);
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Top Header Container */
    .header-bar {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(34, 197, 94, 0.25);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 25px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
    }
    
    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4ade80, #22c55e, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .brand-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 2px 0 0 0;
    }

    .author-badge {
        display: inline-flex;
        align-items: center;
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
        padding: 6px 14px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Cards and Glassmorphism */
    .glass-card {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 18px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    }
    
    /* Grade result cards */
    .grade-badge-1 {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.2) 0%, rgba(16, 185, 129, 0.3) 100%);
        border: 2px solid #22c55e;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        color: #86efac;
    }

    .grade-badge-2 {
        background: linear-gradient(135deg, rgba(234, 179, 8, 0.2) 0%, rgba(202, 138, 4, 0.3) 100%);
        border: 2px solid #eab308;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        color: #fef08a;
    }

    .grade-badge-3 {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(220, 38, 38, 0.3) 100%);
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 18px;
        text-align: center;
        color: #fca5a5;
    }

    /* Footer */
    .custom-footer {
        text-align: center;
        padding: 24px 0 10px 0;
        margin-top: 40px;
        border-top: 1px solid rgba(255, 255, 255, 0.1);
        color: #94a3b8;
        font-size: 0.9rem;
    }
    .custom-footer a {
        color: #4ade80;
        text-decoration: none;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Top Header Bar with User Branding
st.markdown(
    f"""
    <div class="header-bar">
        <div style="display: flex; align-items: center;">
            {logo_img_tag}
            <div>
                <h1 class="brand-title">ArecaVision</h1>
                <p class="brand-subtitle">AI-Powered Arecanut Quality Classification & Smart Farming Suite</p>
            </div>
        </div>
        <div>
            <span class="author-badge">
                👨‍💻 Developed by Harshal Suryavanshi (HarshAIverse)
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar with Project Info & Settings
with st.sidebar:
    st.markdown("### 🌴 About ArecaVision")
    st.write(
        "**ArecaVision** is an intelligent computer-vision application engineered by "
        "**Harshal Suryavanshi** for automated quality grading of arecanuts (betel nuts) "
        "to assist farmers, cooperatives, and APMC traders."
    )
    st.markdown("---")
    st.markdown("### 📊 Classification Standards")
    st.markdown(
        """
        - 🟢 **Grade 1 (Chali / Prime)**: Unblemished, dense dried nut, highest market price.
        - 🟡 **Grade 2 (Gotu / Standard)**: Characteristic outer layer, standard market grade.
        - 🔴 **Grade 3 (Kole / Damaged)**: Diseased (fruit rot), broken or defective nut.
        """
    )
    st.markdown("---")
    st.markdown("### 🤖 Model Status")
    if model is not None:
        st.success("✅ Pre-trained Bagged Decision Tree Model Loaded (Bag 5 - SMOTE Balanced)")
    else:
        st.warning("⚠️ Pre-trained model not found at default path. Image preprocessing active.")

    st.markdown("---")
    st.markdown("### 👨‍💻 Developer & Contact")
    st.markdown("**Author:** Harshal Suryavanshi")
    st.markdown("📧 [Email Harshal](mailto:harshalsuryavanshi1106@gmail.com)")
    st.markdown("💻 [GitHub: @HarshAIverse](https://github.com/HarshAIverse)")

# Main Layout: 2 Columns
col_main, col_side = st.columns([7, 5])

with col_main:
    st.markdown("### 📷 Arecanut Image Processing & Quality Analysis")
    
    with st.expander("ℹ️ How the Computer Vision Pipeline Works", expanded=False):
        st.write("""
        1. **Background Removal**: Extracts the nut from arbitrary background lighting.
        2. **Standardized Resizing**: Scales the image to 128x128 resolution.
        3. **Grayscale Conversion**: Translates multi-channel intensity.
        4. **CLAHE Enhancement**: Contrast Limited Adaptive Histogram Equalization normalizes texture.
        5. **Laplacian/Sharpening**: Accentuates surface fissures, rot marks, and texture layers.
        6. **Sobel Gradient Magnitude**: Computes directional derivative edge responses for 16,384-feature classification.
        """)

    # Upload or sample selection
    tab_upload, tab_sample = st.tabs(["📤 Upload Image", "🖼️ Try Sample Images"])

    uploaded_file = None
    with tab_upload:
        file_input = st.file_uploader(
            "Choose an arecanut image (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
            help="High-contrast images with the nut centered yield optimal results."
        )
        if file_input:
            uploaded_file = file_input

    with tab_sample:
        sample_dir = os.path.join(root_dir, "image-preprocessing")
        sample_options = {}
        if os.path.exists(sample_dir):
            for file in os.listdir(sample_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    sample_options[file] = os.path.join(sample_dir, file)
        
        if sample_options:
            selected_sample = st.selectbox("Select a benchmark sample image:", list(sample_options.keys()))
            if st.button("Load Selected Sample"):
                st.session_state["sample_loaded"] = sample_options[selected_sample]
                st.rerun()

    if "sample_loaded" in st.session_state and uploaded_file is None:
        uploaded_file = st.session_state["sample_loaded"]

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Selected Arecanut Image", width=340)

        process_btn = st.button("🚀 Process Image & Extract Features", type="primary", use_container_width=True)

        if process_btn:
            with st.spinner("Processing image through the computer vision pipeline..."):
                try:
                    temp_file_path = save_uploaded_file(uploaded_file)
                    steps = process_arecanut_image_steps(temp_file_path)
                    image_array = preprocess_and_convert_to_array(temp_file_path)

                    st.session_state.steps = steps
                    st.session_state.image_array = image_array
                    st.success("✨ Image processed successfully into 16,384 gradient features!")
                except Exception as e:
                    st.error(f"Error processing image: {e}")

        # If image is processed, display gallery of steps
        if "steps" in st.session_state:
            st.markdown("#### 🔍 Visual Feature Pipeline Breakdown")
            steps = st.session_state.steps
            
            p_cols = st.columns(3)
            step_keys = list(steps.keys())
            for idx, key in enumerate(step_keys):
                with p_cols[idx % 3]:
                    st.caption(f"**Step {idx+1}: {key}**")
                    st.image(steps[key], use_container_width=True)

            st.markdown("---")
            st.markdown("#### 🎯 Quality Grading Classification")
            
            if st.button("🏷️ Classify Arecanut Quality Grade", type="secondary", use_container_width=True):
                if model is not None and "image_array" in st.session_state:
                    with st.spinner("Evaluating with Decision Tree Ensemble Classifier..."):
                        pred = model.predict([st.session_state.image_array])[0]
                        st.session_state.prediction = pred
                else:
                    st.error("Model is not loaded. Please ensure the model file exists in `models/`.")

            if "prediction" in st.session_state:
                pred = st.session_state.prediction
                if pred == 1:
                    st.markdown(
                        """
                        <div class="grade-badge-1">
                            <h2 style="margin: 0; font-size: 2rem;">🏆 Grade 1: Prime Chali</h2>
                            <p style="margin: 8px 0 0 0; font-size: 1.1rem; font-weight: 500;">
                                Premium First Quality • High Kernel Density • Prime Market Value
                            </p>
                            <p style="font-size: 0.9rem; color: #bbf7d0; margin-top: 5px;">
                                Characteristics: Clean, unblemished surface, fully cured interior, zero fungal damage.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                elif pred == 2:
                    st.markdown(
                        """
                        <div class="grade-badge-2">
                            <h2 style="margin: 0; font-size: 2rem;">📦 Grade 2: Standard Gotu</h2>
                            <p style="margin: 8px 0 0 0; font-size: 1.1rem; font-weight: 500;">
                                Standard Commercial Quality • Characteristic Outer Film • Ready for Processing
                            </p>
                            <p style="font-size: 0.9rem; color: #fef9c3; margin-top: 5px;">
                                Characteristics: Retains partial white outer layer, sound interior kernel, standard APMC pricing.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        """
                        <div class="grade-badge-3">
                            <h2 style="margin: 0; font-size: 2rem;">⚠️ Grade 3: Kole / Defective</h2>
                            <p style="margin: 8px 0 0 0; font-size: 1.1rem; font-weight: 500;">
                                Low Grade / Diseased / Discolored • Recommended for Culling
                            </p>
                            <p style="font-size: 0.9rem; color: #fecaca; margin-top: 5px;">
                                Characteristics: Damaged by fruit rot (Kole Roga) or cracking; unsuitable for prime trade.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

with col_side:
    # Live Weather Widget
    st.markdown("### 🌦️ Real-Time Agricultural Weather")
    with st.container():
        loc_col1, loc_col2 = st.columns([3, 1])
        with loc_col1:
            location_input = st.text_input("Enter farming district/city:", value="Bengaluru", label_visibility="collapsed")
        with loc_col2:
            get_w_btn = st.button("Fetch")

        weather = get_weather(location_input)
        if weather:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div style="display: flex; justify-content: space-between; align-items: baseline;">
                        <h4 style="margin:0; color:#4ade80;">📍 {weather['location']}</h4>
                        <span style="font-size: 0.8rem; color: #94a3b8;">{weather['source']}</span>
                    </div>
                    <div style="display: flex; align-items: center; margin: 12px 0;">
                        <span style="font-size: 2.4rem; font-weight: 700; color: #fff; margin-right: 15px;">{weather['temp']}</span>
                        <span style="font-size: 1.1rem; color: #cbd5e1;">{weather['condition']}</span>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.9rem; color: #94a3b8;">
                        <div>💨 <b>Wind:</b> {weather['wind']}</div>
                        <div>💧 <b>Humidity:</b> {weather['humidity']}</div>
                        <div>☀️ <b>UV Index:</b> {weather['uv']}</div>
                        <div>🕒 <b>Observed:</b> {weather['time']}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.info("Enter a location and click Fetch for real-time agricultural weather.")

    # Agriculture News Feed
    st.markdown("### 📰 Indian Agriculture & Areca News")
    articles = get_agriculture_news()
    if articles:
        for article in articles[:4]:
            with st.container():
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding: 14px 18px; margin-bottom: 12px;">
                        <div style="font-weight: 600; font-size: 0.95rem; color: #f1f5f9; margin-bottom: 4px;">
                            {article.get('title', 'Agricultural Update')}
                        </div>
                        <div style="font-size: 0.82rem; color: #94a3b8; margin-bottom: 8px;">
                            Source: <b>{article.get('source', {}).get('name', 'Agri Desk')}</b>
                        </div>
                        <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
                            {article.get('description', '')[:140]}...
                        </div>
                        <a href="{article.get('url', '#')}" target="_blank" style="color: #4ade80; font-size: 0.82rem; text-decoration: none; font-weight: 600;">
                            Read Full Coverage ↗
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# Footer
st.markdown(
    f"""
    <div class="custom-footer">
        <p>© 2025-2026 <b>ArecaVision</b> • Developed & Maintained by <b>Harshal Suryavanshi</b> (<b>HarshAIverse</b>)</p>
        <p>
            <a href="https://github.com/HarshAIverse" target="_blank">GitHub Profile</a> • 
            <a href="mailto:harshalsuryavanshi1106@gmail.com">Contact Developer</a> • 
            <a href="https://github.com/HarshAIverse/ArecaVision" target="_blank">Repository Source</a>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)