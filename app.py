import streamlit as st
import pandas as pd
import json
import urllib.request
from datetime import date
from pathlib import Path

import io
import os
import torch
import torch.nn as nn
import gdown
from PIL import Image
from torchvision import models
from torchvision.models import ViT_B_16_Weights

st.set_page_config(
    page_title="AgriVision | Smart Farming",
    page_icon="🌿",
    layout="wide"
)

# -------------------- AGRIVISION AI MODEL --------------------

MODEL_PATH = "models/AgriVision_ViT_B16.pth"
MODEL_FILE_ID = "1Gn_JKY1DMWkJE7JXJefNuY2FBrkjxjDf"

@st.cache_resource
def load_agrivision_model():

    os.makedirs("models", exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading AgriVision AI model..."):
            downloaded = gdown.download(
                id=MODEL_FILE_ID,
                output=MODEL_PATH,
                quiet=False
            )

        if not downloaded or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed.")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.vit_b_16(weights=None)

    model.heads.head = nn.Linear(
        model.heads.head.in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    return model, class_names, transform


def predict_leaf(image_bytes):

    model, class_names, transform = load_agrivision_model()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(probabilities, dim=1)

    predicted_class = class_names[predicted_index.item()]
    confidence_score = confidence.item() * 100

    return predicted_class, confidence_score
# -------------------- AGRIVISION AI MODEL --------------------

MODEL_PATH = "models/AgriVision_ViT_B16.pth"
MODEL_FILE_ID = "1Gn_JKY1DMWkJE7JXJefNuY2FBrkjxjDf"

@st.cache_resource
def load_agrivision_model():

    os.makedirs("models", exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading AgriVision AI model..."):
            downloaded = gdown.download(
                id=MODEL_FILE_ID,
                output=MODEL_PATH,
                quiet=False
            )

        if not downloaded or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed.")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.vit_b_16(weights=None)
    model.heads.head = nn.Linear(
        model.heads.head.in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    return model, class_names, transform

def predict_leaf(image_bytes):
    model, class_names, transform = load_agrivision_model()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = torch.max(probabilities, dim=1)

    predicted_class = class_names[predicted_index.item()]
    confidence_score = confidence.item() * 100

    return predicted_class, confidence_score

# -------------------- THEME --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans Devanagari', sans-serif;
}
.stApp {background:#f6f7ef;}
[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#123b2b,#1d573b);
}
[data-testid="stSidebar"] * {color:#f4f8ee !important;}
.hero {
    background:linear-gradient(110deg,rgba(12,48,32,.94),rgba(30,89,55,.72)),
    url('https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1800&q=85');
    background-size:cover;
    background-position:center;
    border-radius:24px;
    padding:42px 38px;
    color:white;
    min-height:260px;
}
.hero h1 {
    font-size:42px;
    line-height:1.1;
    margin:0 0 12px 0;
    color:white;
}
.hero p {font-size:17px;max-width:720px;color:#edf5e8;}
.eyebrow {
    letter-spacing:2px;
    text-transform:uppercase;
    font-size:11px;
    font-weight:700;
    color:#d3e8c8;
}
.kpi {
    background:white;
    border:1px solid #e7ebdf;
    border-radius:18px;
    padding:18px 20px;
    min-height:112px;
}
.kpi .num {font-size:28px;font-weight:700;color:#174b33;}
.kpi .lbl {font-size:13px;color:#68756b;}
.panel {
    background:white;
    border:1px solid #e7ebdf;
    border-radius:18px;
    padding:20px;
}
.tag {
    display:inline-block;
    background:#e8f2e7;
    color:#20543a;
    border-radius:30px;
    padding:5px 10px;
    font-size:12px;
    font-weight:600;
}
h1,h2,h3 {color:#183f2e;}
div.stButton > button {
    border-radius:12px;
    border:0;
    background:#1f6a45;
    color:white;
    font-weight:600;
    min-height:42px;
}
div.stButton > button:hover {background:#174d34;color:white;}
.smallmuted {color:#6c786e;font-size:13px;}
</style>
""", unsafe_allow_html=True)


# -------------------- DISTRICT LOCATIONS --------------------
DISTRICTS = {
    "Pune": (18.5204, 73.8567),
    "Nashik": (19.9975, 73.7898),
    "Ahmednagar": (19.0948, 74.7480),
    "Nagpur": (21.1458, 79.0882),
    "Kolhapur": (16.7050, 74.2433),
    "Satara": (17.6805, 74.0183),
    "Solapur": (17.6599, 75.9064),
    "Sangli": (16.8524, 74.5815),
    "Jalgaon": (21.0077, 75.5626),
    "Amravati": (20.9374, 77.7796)
}


# -------------------- WEATHER API --------------------
@st.cache_data(ttl=900)
def get_weather(latitude, longitude):
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        "&current=temperature_2m,relative_humidity_2m,"
        "apparent_temperature,precipitation,weather_code,wind_speed_10m"
        "&daily=temperature_2m_max,temperature_2m_min,"
        "precipitation_sum,precipitation_probability_max"
        "&timezone=Asia%2FKolkata"
        "&forecast_days=7"
    )

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "AgriVision-Farming-Prototype/1.0"}
    )

    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def weather_description(code):
    descriptions = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snowfall",
        73: "Moderate snowfall",
        75: "Heavy snowfall",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Thunderstorm with heavy hail"
    }
    return descriptions.get(code, "Weather condition unavailable")


# -------------------- LANGUAGE --------------------
L = {
    "English": {
        "Home": "Home",
        "Scan Leaf": "Scan Leaf",
        "Crop Doctor": "Crop Doctor",
        "Voice Assistant": "Voice Assistant",
        "Weather": "Weather",
        "Soil Health": "Soil Health",
        "Crop Planner": "Crop Planner",
        "Water & Fertilizer": "Water & Fertilizer",
        "Pest Guide": "Pest Guide",
        "Market & Profit": "Market & Profit",
        "Government Schemes": "Government Schemes",
        "My Farm": "My Farm",
        "Reminders": "Reminders",
        "About": "About AgriVision",
        "tagline": "SMART FARMING • HEALTHY CROPS • BETTER FUTURE",
        "welcome": "A smarter way to care for your crops.",
        "intro": "Practical crop information, field records and AI-assisted plant health screening — designed around farmers.",
        "quick": "Quick actions",
        "weather": "Weather snapshot",
        "records": "Your farm at a glance",
        "recent": "Recent field activity",
        "district": "Your district",
        "crop": "Main crop",
        "land": "Farm size (acres)",
        "save": "Save farm profile",
        "upload": "Upload a clear leaf photo",
        "cropselect": "Select crop",
        "analyze": "Check image",
        "demo": "Demo / sample guidance",
        "notice": "AI model not connected. This screen can validate and preview an image, but it will not invent a disease prediction.",
        "symptom": "Describe what you see",
        "question": "Ask your farming question",
        "send": "Submit question",
        "soilnote": "Enter values from a soil-test report. AgriVision will explain the entered values; it does not measure soil itself.",
        "task": "New farm task",
        "add": "Add reminder",
        "scheme": "Always verify eligibility and deadlines on the official scheme website.",
        "marketnote": "Illustrative calculator only. Enter your own expected yield, selling price and expenses; no live mandi feed is connected.",
        "abouttext": "AgriVision is a farmer-oriented web prototype for multilingual agricultural guidance and AI-assisted preliminary plant disease screening."
    },
    "मराठी": {
        "Home": "मुख्यपृष्ठ",
        "Scan Leaf": "पान तपासा",
        "Crop Doctor": "पीक व रोग मार्गदर्शक",
        "Voice Assistant": "आवाज सहाय्यक",
        "Weather": "हवामान",
        "Soil Health": "मातीचे आरोग्य",
        "Crop Planner": "पीक नियोजन",
        "Water & Fertilizer": "पाणी व खत",
        "Pest Guide": "कीड मार्गदर्शक",
        "Market & Profit": "बाजारभाव व नफा",
        "Government Schemes": "शासकीय योजना",
        "My Farm": "माझे शेत",
        "Reminders": "स्मरणपत्रे",
        "About": "अ‍ॅग्रीव्हिजन बद्दल",
        "tagline": "स्मार्ट शेती • निरोगी पिके • उज्ज्वल भविष्य",
        "welcome": "तुमच्या शेतीची काळजी घेण्याचा स्मार्ट मार्ग.",
        "intro": "शेतकऱ्यांसाठी पीक माहिती, शेत नोंदी आणि AI-आधारित प्राथमिक पीक आरोग्य तपासणी.",
        "quick": "जलद पर्याय",
        "weather": "हवामान माहिती",
        "records": "तुमच्या शेतीचा आढावा",
        "recent": "अलीकडील नोंदी",
        "district": "तुमचा जिल्हा",
        "crop": "मुख्य पीक",
        "land": "शेताचे क्षेत्र (एकर)",
        "save": "शेताची माहिती जतन करा",
        "upload": "पानाचा स्पष्ट फोटो अपलोड करा",
        "cropselect": "पीक निवडा",
        "analyze": "फोटो तपासा",
        "demo": "नमुना / मार्गदर्शन",
        "notice": "AI मॉडेल जोडलेले नाही. येथे फोटो तपासता व पाहता येईल; परंतु रोगाचे खोटे निदान दाखवले जाणार नाही.",
        "symptom": "तुम्हाला कोणती लक्षणे दिसतात?",
        "question": "शेतीविषयक प्रश्न विचारा",
        "send": "प्रश्न पाठवा",
        "soilnote": "माती परीक्षण अहवालातील मूल्ये भरा. अ‍ॅग्रीव्हिजन त्यांचा अर्थ समजावेल; मातीचे प्रत्यक्ष मोजमाप करणार नाही.",
        "task": "नवीन शेती काम",
        "add": "स्मरणपत्र जोडा",
        "scheme": "योजनेची पात्रता व अंतिम तारीख अधिकृत संकेतस्थळावर तपासा.",
        "marketnote": "हा केवळ अंदाजासाठीचा कॅल्क्युलेटर आहे. स्वतःचे उत्पादन, विक्रीभाव व खर्च भरा; थेट बाजारभाव उपलब्ध नाहीत.",
        "abouttext": "अ‍ॅग्रीव्हिजन हे शेतकऱ्यांसाठी बहुभाषिक कृषी मार्गदर्शन आणि AI-आधारित प्राथमिक पीक रोग तपासणीचे वेब प्रोटोटाइप आहे."
    }
}


# -------------------- SESSION STATE --------------------
if "lang" not in st.session_state:
    st.session_state.lang = "English"

if "records" not in st.session_state:
    st.session_state.records = []

if "tasks" not in st.session_state:
    st.session_state.tasks = []

if "farm" not in st.session_state:
    st.session_state.farm = {
        "district": "Pune",
        "crop": "Tomato",
        "land": 2.0
    }

lang = st.session_state.lang
t = L[lang]

pages = [
    "Home", "Scan Leaf", "Crop Doctor", "Voice Assistant",
    "Weather", "Soil Health", "Crop Planner",
    "Water & Fertilizer", "Pest Guide", "Market & Profit",
    "Government Schemes", "My Farm", "Reminders", "About"
]


# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.markdown("## 🌿 AgriVision")
    st.caption("SMART FARMING COMPANION")

    st.session_state.lang = st.radio(
        "Language / भाषा",
        ["English", "मराठी"],
        horizontal=True,
        index=0 if lang == "English" else 1
    )

    lang = st.session_state.lang
    t = L[lang]

    st.markdown("---")

    page = st.radio(
        "NAVIGATION / मेनू",
        pages,
        format_func=lambda x: t[x],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("Farmer-first • Mobile-friendly • Bilingual")


# -------------------- HELPER FUNCTIONS --------------------
def title(k, sub=None):
    st.title(t.get(k, k))
    if sub:
        st.caption(sub)


def metric(label, value, delta=None):
    st.markdown(
        f'<div class="kpi"><div class="num">{value}</div>'
        f'<div class="lbl">{label}</div></div>',
        unsafe_allow_html=True
    )


def crop_cards():
    data = [
        ("🍅", "Tomato", "Early blight • Leaf mold • Bacterial spot"),
        ("🌾", "Rice", "Blast • Brown spot • Bacterial leaf blight"),
        ("🧵", "Cotton", "Bacterial blight • Alternaria leaf spot"),
        ("🫘", "Soybean", "Rust • Frogeye leaf spot • Mosaic"),
        ("🥔", "Potato", "Early blight • Late blight"),
        ("🍇", "Grapes", "Downy mildew • Powdery mildew")
    ]

    cols = st.columns(3)

    for i, (emoji, name, desc) in enumerate(data):
        with cols[i % 3]:
            st.markdown(
                f'<div class="panel"><div style="font-size:30px">{emoji}</div>'
                f'<b>{name}</b><p class="smallmuted">{desc}</p></div>',
                unsafe_allow_html=True
            )


def show_weather(district):
    latitude, longitude = DISTRICTS[district]

    try:
        data = get_weather(latitude, longitude)
        current = data["current"]
        daily = data["daily"]

        st.success(f"Live weather data for {district}")

        cols = st.columns(4)

        with cols[0]:
            metric("Temperature", f'{current["temperature_2m"]} °C')

        with cols[1]:
            metric("Humidity", f'{current["relative_humidity_2m"]} %')

        with cols[2]:
            metric("Rainfall", f'{current["precipitation"]} mm')

        with cols[3]:
            metric("Wind speed", f'{current["wind_speed_10m"]} km/h')

        st.markdown("### Current conditions")
        st.write(
            weather_description(current["weather_code"])
        )

        st.markdown("### 7-day weather forecast")

        forecast = pd.DataFrame({
            "Date": daily["time"],
            "Max temperature (°C)": daily["temperature_2m_max"],
            "Min temperature (°C)": daily["temperature_2m_min"],
            "Rainfall (mm)": daily["precipitation_sum"],
            "Rain probability (%)": daily["precipitation_probability_max"]
        })

        st.dataframe(
            forecast,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Weather source: Open-Meteo. "
            f"Last data time: {current.get('time', 'Not available')}. "
            "Forecast values may change."
        )

    except Exception as error:
        st.error(
            "Weather data could not be loaded. "
            "Please check your internet connection and try again."
        )
        st.caption(f"Technical details: {error}")


# -------------------- HOME --------------------
if page == "Home":

    st.markdown(
        f'<div class="hero"><div class="eyebrow">{t["tagline"]}</div>'
        f'<h1>{t["welcome"]}</h1><p>{t["intro"]}</p></div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.subheader(t["records"])

    a, b, c, d = st.columns(4)

    with a:
        metric("Registered crops", "03")

    with b:
        metric("Leaf scans saved", str(len(st.session_state.records)))

    with c:
        metric(
            "Open reminders",
            str(sum(not x["done"] for x in st.session_state.tasks))
        )

    with d:
        metric("Farm area", f'{st.session_state.farm["land"]:g} ac')

    st.write("")
    st.subheader(t["quick"])

    q = st.columns(4)

    for col, (ico, name) in zip(
        q,
        [
            ("📷", "Scan Leaf"),
            ("🌱", "Crop Doctor"),
            ("🌦️", "Weather"),
            ("🎙️", "Voice Assistant")
        ]
    ):
        with col:
            st.markdown(
                f'<div class="panel" style="text-align:center">'
                f'<div style="font-size:28px">{ico}</div>'
                f'<b>{t[name]}</b></div>',
                unsafe_allow_html=True
            )

    st.write("")
    left, right = st.columns([1.3, 1])

    with left:
        st.subheader(t["recent"])

        if st.session_state.records:
            st.dataframe(
                pd.DataFrame(st.session_state.records),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No saved scans yet. Start with Scan Leaf.")

    with right:
        st.subheader(t["weather"])
        district = st.session_state.farm["district"]
        st.write(f"Weather for {district}")
        show_weather(district)




# -------------------- SCAN LEAF --------------------
elif page == "Scan Leaf":

    title("Scan Leaf", "AI-powered plant disease detection")

    st.info(
        "Take a leaf photo using your camera or upload a photo "
        "from your device."
    )

    crop_options = {
        "Apple": "Apple",
        "Blueberry": "Blueberry",
        "Cherry": "Cherry_(including_sour)",
        "Corn": "Corn_(maize)",
        "Grape": "Grape",
        "Orange": "Orange",
        "Peach": "Peach",
        "Pepper": "Pepper,_bell",
        "Potato": "Potato",
        "Raspberry": "Raspberry",
        "Soybean": "Soybean",
        "Squash": "Squash",
        "Strawberry": "Strawberry",
        "Tomato": "Tomato"
    }

    crop = st.selectbox(
        "Select your crop",
        list(crop_options.keys())
    )

    camera_tab, upload_tab = st.tabs(
        ["📷 Take a photo", "🖼️ Upload a photo"]
    )

    with camera_tab:
        camera_image = st.camera_input("Capture leaf photo")

    with upload_tab:
        uploaded_image = st.file_uploader(
            "Upload leaf photo",
            type=["jpg", "jpeg", "png"]
        )

    leaf_image = (
        camera_image
        if camera_image is not None
        else uploaded_image
    )

    if leaf_image is not None:

        st.image(
            leaf_image,
            caption="Selected leaf image",
            use_container_width=True
        )

        if st.button("🔍 Analyse Leaf", type="primary"):

            try:
                with st.spinner("AgriVision AI is analysing your leaf..."):

                    predicted_class, confidence = predict_leaf(
                        leaf_image.getvalue()
                    )

                predicted_crop, disease = predicted_class.split(
                    "___", 1
                )

                if predicted_crop != crop_options[crop]:

                    st.warning(
                        f"The model detected {predicted_crop.replace('_', ' ')}, "
                        f"but you selected {crop}. Please check your image "
                        "and selected crop."
                    )

                else:
                    disease_name = disease.replace("_", " ")

                    st.success("Leaf analysis completed!")

                    st.subheader("🌿 AI Prediction")

                    st.write("**Crop:**", crop)
                    st.write("**Detected condition:**", disease_name)

                    st.metric(
                        "Model confidence score",
                        f"{confidence:.2f}%"
                    )

                    st.warning(
                        "This is a preliminary AI screening result, "
                        "not a confirmed diagnosis. Please verify with "
                        "an agricultural expert."
                    )

                    st.session_state.records.append({
                        "Crop": crop,
                        "Condition": disease_name,
                        "Model confidence": f"{confidence:.2f}%"
                    })

            except Exception as error:
                st.error("AI analysis could not be completed.")
                st.caption(str(error))

    else:
        st.info("Please capture or upload a leaf photo.")
# -------------------- CROP DOCTOR --------------------
elif page == "Crop Doctor":

    title("Crop Doctor", "Crop-wise educational disease library")
    crop_cards()

    st.markdown("### Disease information")

    disease = st.selectbox(
        "Choose a disease",
        [
            "Tomato — Early blight",
            "Tomato — Late blight",
            "Rice — Blast",
            "Cotton — Bacterial blight",
            "Potato — Late blight",
            "Grapes — Downy mildew"
        ]
    )

    st.markdown("""
    <div class="panel">
    <b>What to include in a field diagnosis</b>
    <p class="smallmuted">
    Compare visible symptoms, crop stage, recent weather and affected area.
    Similar symptoms can have different causes. Use local agricultural
    expert advice before applying treatments.
    </p>
    <span class="tag">Educational guidance</span>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Add verified crop-specific symptom photographs, causes, "
        "prevention and management notes to expand this library."
    )


# -------------------- VOICE ASSISTANT --------------------
elif page == "Voice Assistant":

    title("Voice Assistant", "Marathi / English farmer help")

    st.info(
        "Text questions work in this prototype. Live speech recognition "
        "and spoken AI replies require a speech/AI service integration."
    )

    st.text_area(
        t["question"],
        key="voice_question",
        height=120
    )

    st.selectbox(
        "Response language",
        ["English", "मराठी"],
        index=0 if lang == "English" else 1
    )

    if st.button(t["send"]):
        st.info(
            "Your question has been captured. Connect a verified "
            "agricultural knowledge service to generate a reliable answer."
        )

    st.markdown("**Suggested questions:**")
    st.write("• My tomato leaves have spots. What should I check?")
    st.write("• टोमॅटोच्या पानांवर डाग पडले आहेत. काय तपासावे?")


# -------------------- WEATHER --------------------
elif page == "Weather":

    title("Weather", "Live local weather and 7-day forecast")

    current_district = st.session_state.farm.get("district", "Pune")

    district = st.selectbox(
        "Select district",
        list(DISTRICTS.keys()),
        index=list(DISTRICTS.keys()).index(current_district)
        if current_district in DISTRICTS else 0
    )

    show_weather(district)

    if st.button("Refresh weather data"):
        get_weather.clear()
        st.rerun()


# -------------------- SOIL HEALTH --------------------
elif page == "Soil Health":

    title("Soil Health", "Understand your soil-test report")
    st.info(t["soilnote"])

    c1, c2, c3 = st.columns(3)

    with c1:
        ph = st.number_input("Soil pH", 0.0, 14.0, 6.5, 0.1)

    with c2:
        n = st.number_input("Nitrogen (kg/ha)", 0.0, 1000.0, 120.0)

    with c3:
        p = st.number_input("Phosphorus (kg/ha)", 0.0, 1000.0, 25.0)

    k = st.number_input("Potassium (kg/ha)", 0.0, 1000.0, 140.0)

    if st.button("Explain my entered values"):
        st.write({
            "pH": ph,
            "Nitrogen": n,
            "Phosphorus": p,
            "Potassium": k
        })

        st.warning(
            "Interpretation depends on local soil-test methods, crop and "
            "laboratory reference ranges. Please consult the report's "
            "rating and local soil expert."
        )


# -------------------- CROP PLANNER --------------------
elif page == "Crop Planner":

    title("Crop Planner", "Plan crop activities by season and growth stage")

    crop = st.selectbox(
        "Crop",
        [
            "Soybean", "Cotton", "Rice", "Tomato",
            "Onion", "Sugarcane", "Grapes", "Wheat", "Maize"
        ]
    )

    sow = date.today()
    st.date_input("Planned sowing date", value=sow)

    st.markdown("### Planning checklist")

    for item in [
        "Check local sowing window and seed variety",
        "Review soil-test report",
        "Prepare field and drainage",
        "Record sowing date",
        "Monitor crop emergence",
        "Schedule regular field inspection",
        "Plan harvest based on crop maturity"
    ]:
        st.checkbox(item)

    st.caption(
        "Calendar entries are general planning prompts, "
        "not district-specific sowing prescriptions."
    )


# -------------------- WATER & FERTILIZER --------------------
elif page == "Water & Fertilizer":

    title(
        "Water & Fertilizer",
        "Water-saving and nutrient-management guidance"
    )

    st.markdown("### Irrigation methods")
    st.write(
        "Drip irrigation • Sprinkler irrigation • Mulching • Irrigation scheduling"
    )

    st.markdown("### Before applying fertilizer")

    for item in [
        "Use a recent soil-test report",
        "Consider crop and growth stage",
        "Follow locally recommended dose and label",
        "Avoid application before heavy rain",
        "Use protective equipment and safe storage"
    ]:
        st.checkbox(item)

    st.warning(
        "Exact fertilizer doses depend on crop, soil test, growth stage "
        "and local recommendations. No universal dose is prescribed here."
    )


# -------------------- PEST GUIDE --------------------
elif page == "Pest Guide":

    title(
        "Pest Guide",
        "Recognise common pest damage and use integrated management"
    )

    pests = [
        ("Aphids", "Clusters of small insects; curled or sticky leaves."),
        ("Whiteflies", "Small white insects; yellowing and honeydew."),
        ("Thrips", "Silvery streaks or scarring on leaves."),
        ("Fruit borer", "Holes and feeding damage on fruits or shoots.")
    ]

    for name, description in pests:
        with st.expander(name):
            st.write(description)
            st.write(
                "Monitor regularly, conserve beneficial insects and consult "
                "local agricultural guidance for control options."
            )


# -------------------- MARKET & PROFIT --------------------
elif page == "Market & Profit":

    title("Market & Profit", "Farm economics and price tracking")
    st.info(t["marketnote"])

    crop = st.selectbox(
        "Crop",
        [
            "Tomato", "Onion", "Soybean", "Cotton",
            "Rice", "Wheat", "Grapes"
        ]
    )

    area = st.number_input("Area (acres)", 0.1, 10000.0, 2.0)
    yield_q = st.number_input(
        "Expected yield (quintals)",
        0.0, 100000.0, 40.0
    )
    price = st.number_input(
        "Expected selling price (₹ / quintal)",
        0.0, 1000000.0, 2000.0
    )
    costs = st.number_input(
        "Total estimated expenses (₹)",
        0.0, 100000000.0, 25000.0, step=1000.0
    )

    revenue = yield_q * price

    x, y = st.columns(2)

    with x:
        metric("Estimated revenue", f"₹{revenue:,.0f}")

    with y:
        metric("Estimated profit / loss", f"₹{revenue - costs:,.0f}")

    st.caption(
        f"Calculation for {crop}, {area:g} acres. "
        "These are your inputs, not a market forecast."
    )

    st.markdown("### Live mandi prices")
    st.warning(
        "No live market-price provider is connected. Do not treat sample "
        "or manually entered values as current mandi prices."
    )


# -------------------- GOVERNMENT SCHEMES --------------------
elif page == "Government Schemes":

    title("Government Schemes", "Farmer support and official resources")
    st.info(t["scheme"])

    schemes = [
        (
            "PM-KISAN",
            "Income support scheme information",
            "https://pmkisan.gov.in/"
        ),
        (
            "MahaDBT Farmer",
            "Maharashtra agriculture scheme portal",
            "https://mahadbt.maharashtra.gov.in/"
        ),
        (
            "Soil Health Card",
            "Soil testing and health-card information",
            "https://soilhealth.dac.gov.in/"
        ),
        (
            "PMFBY",
            "Crop insurance information",
            "https://pmfby.gov.in/"
        )
    ]

    for name, description, url in schemes:
        with st.expander(name):
            st.write(description)
            st.link_button("Open official website", url)


# -------------------- MY FARM --------------------
elif page == "My Farm":

    title("My Farm", "Your farm profile and saved field records")

    district_options = list(DISTRICTS.keys())

    with st.form("farmform"):

        district = st.selectbox(
            t["district"],
            district_options,
            index=district_options.index(
                st.session_state.farm["district"]
            ) if st.session_state.farm["district"] in district_options else 0
        )

        crop = st.selectbox(
            t["crop"],
            [
                "Tomato", "Soybean", "Cotton", "Rice",
                "Onion", "Sugarcane", "Grapes", "Wheat"
            ]
        )

        land = st.number_input(
            t["land"],
            0.1,
            100000.0,
            float(st.session_state.farm["land"])
        )

        if st.form_submit_button(t["save"]):
            st.session_state.farm = {
                "district": district,
                "crop": crop,
                "land": land
            }
            st.success("Farm profile saved for this session.")

    st.subheader("Saved leaf scans")

    if st.session_state.records:
        st.dataframe(
            pd.DataFrame(st.session_state.records),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.caption("No scan records yet.")

    if st.session_state.records:
        csv = pd.DataFrame(st.session_state.records).to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download scan records (CSV)",
            csv,
            "agrivision_field_records.csv",
            "text/csv"
        )


# -------------------- REMINDERS --------------------
elif page == "Reminders":

    title("Reminders", "Keep track of important farm activities")

    with st.form("taskform"):

        task = st.text_input(
            t["task"],
            placeholder="e.g. Inspect tomato leaves"
        )

        due = st.date_input("Due date", value=date.today())
        submitted = st.form_submit_button(t["add"])

        if submitted and task.strip():
            st.session_state.tasks.append({
                "task": task.strip(),
                "due": str(due),
                "done": False
            })
            st.success("Reminder added.")

    for i, item in enumerate(st.session_state.tasks):

        col1, col2 = st.columns([4, 1])

        with col1:
            st.write(f'**{item["task"]}** · {item["due"]}')

        with col2:
            if st.button(
                "Done" if not item["done"] else "Undo",
                key=f"task{i}"
            ):
                item["done"] = not item["done"]
                st.rerun()


# -------------------- ABOUT --------------------
elif page == "About":

    title("About", "AgriVision — Smart Farming Companion")

    st.markdown(
        f'<div class="panel">{t["abouttext"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Proposed technical workflow")

    st.code(
        "Leaf image → Validation → Preprocessing → "
        "Vision Transformer feature extraction → "
        "ML classifier → Result interface",
        language="text"
    )

    st.markdown("### Technology foundation")

    st.write(
        "Python • Streamlit • OpenCV / Pillow • NumPy • Pandas • "
        "PyTorch / scikit-learn (as applicable to the final trained model)"
    )

    st.warning(
        "The current research/report material must be reconciled before "
        "claiming a specific deployed model: some documents describe a CNN "
        "pipeline while the project presentation describes a ViT + ML "
        "multi-crop direction."
    )

    st.markdown("### Responsible use")

    st.write(
        "AgriVision is a prototype for preliminary screening and "
        "educational guidance. It does not replace diagnosis by "
        "an agricultural expert."
    )


# -------------------- FOOTER --------------------
st.markdown("---")

st.caption(
    "AgriVision • Farmer-first agricultural technology prototype • "
    "Verify agronomic decisions with trusted local experts."
)
