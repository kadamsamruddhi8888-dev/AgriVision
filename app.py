
import base64, hashlib, json, sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).parent
DB_PATH = ROOT / "agrivision.db"
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="AgriVision", page_icon="🌿", layout="wide", initial_sidebar_state="expanded")

# -------------------- Visual system --------------------
def image_as_data_uri(path):
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"

hero_uri = image_as_data_uri(ROOT / "assets" / "farmer_leaf_hero.png")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--forest:#173f2d;--forest2:#24583b;--leaf:#477d45;--sage:#dce9d4;--cream:#f7f6ef;--ink:#26372b;--muted:#718073;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f7f7f0;color:var(--ink)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#173f2d,#244f36)}
[data-testid="stSidebar"] *{color:#f4f6ed}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:8px 10px;border-radius:11px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff16}
h1,h2,h3{font-family:'Manrope',sans-serif!important;color:#173f2d;letter-spacing:-.035em}
h1{font-weight:800}
.hero{min-height:405px;border-radius:25px;overflow:hidden;position:relative;display:flex;align-items:center;padding:42px 46px;margin:6px 0 28px;
background-image:linear-gradient(90deg,rgba(15,48,31,.94) 0%,rgba(19,57,35,.84) 43%,rgba(19,57,35,.10) 100%),url("__HERO__");
background-size:cover;background-position:center 43%;box-shadow:0 16px 38px rgba(26,61,37,.13)}
.hero-copy{max-width:590px;color:white;position:relative;z-index:2}
.hero-kicker{font-size:.72rem;letter-spacing:.19em;text-transform:uppercase;color:#d1e6bf;font-weight:700;margin-bottom:17px}
.hero h1{color:#fff!important;font-size:clamp(2.1rem,4vw,3.65rem);line-height:1.04;margin:0 0 18px}
.hero p{color:#eff5e9;font-size:1.06rem;line-height:1.65;margin:0 0 24px;max-width:540px}
.hero-note{color:#d9e9d1;font-size:.82rem;margin-top:15px}
.section-kicker{font-size:.72rem;letter-spacing:.15em;text-transform:uppercase;color:#668167;font-weight:700}
.surface{background:#fff;border:1px solid #e6eadf;border-radius:18px;padding:20px;box-shadow:0 5px 18px rgba(31,61,38,.045)}
.surface-soft{background:#edf3e8;border:1px solid #e1eadb;border-radius:18px;padding:20px}
.stat{background:#fff;border:1px solid #e6eadf;border-radius:17px;padding:17px 19px}
.stat-number{font-family:'Manrope';font-size:1.9rem;font-weight:800;color:#205638}
.stat-label{color:#6d7d70;font-size:.84rem}
.muted{color:#718073;font-size:.9rem}
.tag{display:inline-block;padding:6px 11px;border-radius:99px;background:#e7f0e1;color:#285a37;font-size:.76rem;font-weight:700}
div.stButton>button{border-radius:12px;border:0;background:#2f7044;color:#fff;font-weight:700;padding:.66rem 1rem}
div.stButton>button:hover{background:#205a35;color:#fff;border:0}
div[data-testid="stFileUploader"]{background:#f8faf5;border:1.5px dashed #a9bda1;border-radius:16px;padding:12px}
.stTextInput input,.stSelectbox div[data-baseweb="select"],.stTextArea textarea{border-radius:11px}
hr{border-color:#e3e9df}
footer{visibility:hidden}
</style>
""".replace("__HERO__", hero_uri), unsafe_allow_html=True)

# -------------------- Database --------------------
def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS farmer_profile(
        id INTEGER PRIMARY KEY CHECK(id=1), name TEXT, village TEXT, district TEXT, farm_name TEXT, language TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS field_records(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, crop TEXT, field_name TEXT,
        photo_name TEXT, photo_hash TEXT, note TEXT, result TEXT, confidence REAL, result_type TEXT)""")
    con.commit()
    return con

def profile():
    con=connect()
    row=con.execute("SELECT name,village,district,farm_name,language FROM farmer_profile WHERE id=1").fetchone()
    con.close()
    return row or ("","","","","English")

def save_profile(name,village,district,farm,language):
    con=connect()
    con.execute("""INSERT INTO farmer_profile(id,name,village,district,farm_name,language)
    VALUES(1,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,village=excluded.village,
    district=excluded.district,farm_name=excluded.farm_name,language=excluded.language""",
    (name,village,district,farm,language))
    con.commit();con.close()

def save_record(crop,field,photo,photo_hash,note,result="Observation saved",confidence=None,result_type="Observation"):
    con=connect()
    con.execute("""INSERT INTO field_records(created_at,crop,field_name,photo_name,photo_hash,note,result,confidence,result_type)
    VALUES(?,?,?,?,?,?,?,?,?)""",(datetime.now().strftime("%d %b %Y, %I:%M %p"),crop,field,photo,photo_hash,note,result,confidence,result_type))
    con.commit();con.close()

def records():
    con=connect()
    rows=con.execute("""SELECT created_at,crop,field_name,photo_name,note,result,confidence,result_type
    FROM field_records ORDER BY id DESC""").fetchall()
    con.close();return rows

def delete_records():
    con=connect();con.execute("DELETE FROM field_records");con.commit();con.close()

# -------------------- Model integration --------------------
def load_model_config():
    path=MODEL_DIR/"model_config.json"
    if not path.exists():
        return None
    try: return json.loads(path.read_text(encoding="utf-8"))
    except Exception: return None

def run_model(pil_image):
    """
    Supports either:
    1) models/agrivision_model.pt: TorchScript model returning class logits, OR
    2) models/vit_feature_extractor.pt + models/classifier.joblib:
       ViT feature extractor returns one feature vector; classifier predicts label.
    Preprocessing must match the exact training pipeline.
    """
    config=load_model_config()
    if config is None:
        return None, None, "The trained model is not connected yet. Your photo can still be saved as a field observation."
    labels=config.get("class_names",[])
    if not labels:
        return None,None,"Model class names are missing from models/model_config.json."
    try:
        import torch
        from torchvision import transforms
        size=int(config.get("image_size",224))
        mean=config.get("mean",[0.485,0.456,0.406])
        std=config.get("std",[0.229,0.224,0.225])
        transform=transforms.Compose([
            transforms.Resize((size,size)),
            transforms.ToTensor(),
            transforms.Normalize(mean,std)
        ])
        tensor=transform(pil_image.convert("RGB")).unsqueeze(0)
        end_to_end=MODEL_DIR/"agrivision_model.pt"
        if end_to_end.exists():
            model=torch.jit.load(str(end_to_end),map_location="cpu")
            model.eval()
            with torch.no_grad(): output=model(tensor)
            if isinstance(output,(tuple,list)): output=output[0]
            probs=torch.softmax(output,dim=1)[0]
            idx=int(torch.argmax(probs).item())
            return labels[idx],float(probs[idx].item()),None
        extractor_path=MODEL_DIR/"vit_feature_extractor.pt"
        classifier_path=MODEL_DIR/"classifier.joblib"
        if extractor_path.exists() and classifier_path.exists():
            import joblib
            extractor=torch.jit.load(str(extractor_path),map_location="cpu")
            extractor.eval()
            with torch.no_grad(): features=extractor(tensor)
            if isinstance(features,(tuple,list)): features=features[0]
            features=features.detach().cpu().numpy().reshape(1,-1)
            classifier=joblib.load(classifier_path)
            pred=classifier.predict(features)[0]
            label=str(pred)
            confidence=None
            if hasattr(classifier,"predict_proba"):
                try:
                    p=classifier.predict_proba(features)[0]
                    confidence=float(max(p))
                except Exception: pass
            return label,confidence,None
        return None,None,"Model files are incomplete. Add either the TorchScript model or both the ViT feature extractor and ML classifier."
    except Exception as exc:
        return None,None,f"Model loading or prediction failed: {exc}"

def stat(label,value):
    st.markdown(f'<div class="stat"><div class="stat-number">{value}</div><div class="stat-label">{label}</div></div>',unsafe_allow_html=True)

# -------------------- Sidebar / navigation --------------------
def go_to_scan():
    st.session_state["nav_page"] = "Scan Your Leaf"

p=profile()
with st.sidebar:
    st.markdown("<div style='font-family:Manrope;font-size:1.55rem;font-weight:800'>🌿 AgriVision</div><div style='font-size:.68rem;letter-spacing:.14em;color:#d4e5cc'>SMART FARMING · HEALTHY CROPS</div>",unsafe_allow_html=True)
    st.markdown("---")
    page=st.radio("YOUR FARM",[
        "Welcome","Scan Your Leaf","Field Records","My Farm","Crop & Disease Guide","Seasonal Care","About AgriVision"
    ],label_visibility="visible", key="nav_page")
    st.markdown("---")
    st.markdown(f"**{p[0] if p[0] else 'Welcome, farmer'}**")
    st.caption("Your field companion")
    st.markdown("---")
    st.caption("A screening and record-keeping prototype — not a replacement for expert diagnosis.")

# -------------------- Welcome page --------------------
if page=="Welcome":
    st.markdown("""
    <section class="hero"><div class="hero-copy">
      <div class="hero-kicker">A little care today. A healthier harvest tomorrow.</div>
      <h1>Know your crop.<br>Care for your harvest.</h1>
      <p>AgriVision helps you keep an eye on crop health. Add a leaf photo, record what you notice, and review your field observations in one simple place.</p>
      <span class="tag">Made around the farmer's field</span>
      <div class="hero-note">From leaf image → AI insight → farmer-friendly result</div>
    </div></section>
    """,unsafe_allow_html=True)
    a,b=st.columns([1.25,.75],gap="large")
    with a:
        st.markdown('<div class="section-kicker">Start with one leaf</div>',unsafe_allow_html=True)
        st.markdown("## A simple way to check in on your crops")
        st.write("Take a clear photo of a leaf that concerns you. AgriVision can save the observation and, once your trained project model is connected, show its predicted class.")
        st.button("📷  Scan or add a leaf photo",use_container_width=True,on_click=go_to_scan)
    with b:
        st.markdown("""<div class="surface-soft"><div style="font-size:2rem">🌿</div>
        <h3 style="margin:.2rem 0">A helpful field habit</h3>
        <p class="muted">Check leaves regularly, especially after long periods of rain or humid weather. Photograph symptoms clearly and note which field they came from.</p>
        <b style="color:#24583b">Small observations can help you ask better questions.</b></div>""",unsafe_allow_html=True)
    st.markdown("### Your farm at a glance")
    data=records()
    total=len(data); ai=sum(1 for r in data if r[7]=="AI model")
    crops=len(set(r[1] for r in data if r[1]))
    c1,c2,c3=st.columns(3)
    with c1:stat("Field observations",total)
    with c2:stat("AI model results",ai)
    with c3:stat("Crop types recorded",crops)
    st.markdown("### What you can do with AgriVision")
    cards=st.columns(4)
    for col,icon,title,desc in [
        (cards[0],"📸","Add a leaf photo","Upload or take a picture of a leaf."),
        (cards[1],"🧠","Review model output","Use the project model when connected."),
        (cards[2],"🗒️","Keep field notes","Save crop, field and symptom observations."),
        (cards[3],"🌾","Learn and prepare","Browse crop notes and seasonal care tips.")]:
        with col:
            st.markdown(f'<div class="surface"><div style="font-size:1.7rem">{icon}</div><b>{title}</b><p class="muted">{desc}</p></div>',unsafe_allow_html=True)
    st.markdown("<p class='muted' style='margin-top:22px'>AgriVision is a student project prototype. Model predictions must be checked against real test results and local agricultural expertise.</p>",unsafe_allow_html=True)

# -------------------- Scan page --------------------
elif page=="Scan Your Leaf":
    st.markdown('<div class="section-kicker">CROP HEALTH CHECK</div>',unsafe_allow_html=True)
    st.title("Scan your leaf")
    st.write("Choose a photo from your phone or computer, or use your device camera. A clear, close-up image gives the model the best chance to interpret visible patterns.")
    left,right=st.columns([1.15,.85],gap="large")
    with left:
        method=st.radio("Choose image source",["Upload a photo","Use camera"],horizontal=True)
        file=None
        if method=="Upload a photo":
            file=st.file_uploader("Drop a leaf photo here or browse files",type=["jpg","jpeg","png"])
        else:
            file=st.camera_input("Take a leaf photo")
        crop=st.text_input("Crop name (if known)",placeholder="e.g. tomato, chilli, rice")
        field=st.text_input("Field / plot name (optional)",placeholder="e.g. North field")
        note=st.text_area("What did you notice? (optional)",placeholder="Describe spots, yellowing, curling, or when you first noticed it.",height=95)
        if file is not None:
            try:
                img=ImageOps.exif_transpose(Image.open(file)).convert("RGB")
                st.image(img,caption="Your selected leaf photo",use_container_width=True)
                st.caption(f"Image ready · {img.width} × {img.height} pixels")
                if st.button("Analyse with AgriVision model",type="primary",use_container_width=True):
                    label,confidence,error=run_model(img)
                    if error:
                        st.warning(error)
                        st.session_state["pending_observation"]=(crop or "Not specified",field,file.name,hashlib.sha256(file.getvalue()).hexdigest(),note)
                    else:
                        save_record(crop or "Model identified",field,file.name,hashlib.sha256(file.getvalue()).hexdigest(),note,label,confidence,"AI model")
                        st.session_state["latest_prediction"]=(label,confidence,crop or "Model identified")
                        st.success("Model prediction saved to Field Records.")
                if st.button("Save photo as field observation",use_container_width=True):
                    save_record(crop or "Not specified",field,file.name,hashlib.sha256(file.getvalue()).hexdigest(),note)
                    st.success("Your field observation has been saved.")
            except (UnidentifiedImageError,OSError,ValueError):
                st.error("We couldn't read this image. Please try a clear JPG or PNG photo.")
    with right:
        st.markdown("""<div class="surface"><div class="section-kicker">PHOTO TIPS</div><h3>Help us see the leaf clearly</h3>
        <p>☀️ Use natural daylight<br><br>🍃 Keep the whole leaf in focus<br><br>📷 Avoid blur and strong shadows<br><br>🪴 Use a simple background<br><br>🔎 Photograph one affected leaf at a time</p></div>""",unsafe_allow_html=True)
        st.markdown("""<div class="surface-soft" style="margin-top:16px"><b>Before taking action</b><p class="muted">Different problems can look alike. Do not apply a pesticide based only on an image result. Confirm uncertain cases with a local agriculture officer or qualified expert.</p></div>""",unsafe_allow_html=True)
        cfg=load_model_config()
        if cfg:
            st.success("Model configuration detected. The app will attempt to load the model files.")
        else:
            st.info("AI model setup is pending. Image upload, camera capture and field observation saving are available now.")
    if "latest_prediction" in st.session_state:
        label,confidence,crop_name=st.session_state["latest_prediction"]
        st.markdown("### Latest model result")
        st.markdown(f'<div class="surface"><span class="tag">MODEL OUTPUT</span><h2>{label}</h2><p class="muted">Crop: {crop_name}</p></div>',unsafe_allow_html=True)
        if confidence is not None:
            st.progress(max(0,min(1,float(confidence))),text=f"Model confidence: {confidence:.1%}")
        st.caption("Confidence is a model score, not a guarantee that the prediction is correct.")

# -------------------- Records --------------------
elif page=="Field Records":
    st.markdown('<div class="section-kicker">YOUR OBSERVATION BOOK</div>',unsafe_allow_html=True)
    st.title("Field records")
    st.write("Your saved leaf photos and notes, kept together for later review.")
    data=records()
    a,b,c=st.columns(3)
    with a:stat("Total records",len(data))
    with b:stat("AI predictions",sum(1 for r in data if r[7]=="AI model"))
    with c:stat("Different crops",len(set(r[1] for r in data if r[1])))
    if data:
        for r in data:
            date,crop,field,photo,note,result,confidence,kind=r
            with st.expander(f"{date}  ·  {crop}  ·  {kind}"):
                st.write(f"**Field:** {field or 'Not provided'}")
                st.write(f"**Photo:** {photo}")
                st.write(f"**Record:** {result}")
                if confidence is not None:st.write(f"**Model confidence:** {confidence:.1%}")
                if note:st.write(f"**Field note:** {note}")
        import pandas as pd
        export=pd.DataFrame([{"Date":r[0],"Crop":r[1],"Field":r[2],"Photo":r[3],"Note":r[4],"Result":r[5],"Confidence":r[6],"Record type":r[7]} for r in data])
        st.download_button("Download field records (CSV)",export.to_csv(index=False).encode("utf-8"),"agrivision_field_records.csv","text/csv")
        if st.button("Clear all field records"):
            delete_records();st.success("Records cleared.");st.rerun()
    else:st.info("No records yet. Add your first leaf photo from Scan Your Leaf.")

# -------------------- Farmer profile --------------------
elif page=="My Farm":
    st.markdown('<div class="section-kicker">YOUR FARM DETAILS</div>',unsafe_allow_html=True)
    st.title("My farm")
    st.write("Add only the details you want to keep with this prototype.")
    p=profile()
    with st.form("farmer_profile"):
        name=st.text_input("Your name",p[0])
        farm=st.text_input("Farm name",p[3])
        village=st.text_input("Village / town",p[1])
        district=st.text_input("District",p[2])
        language=st.selectbox("Preferred language",["English","मराठी","हिन्दी"],index=["English","मराठी","हिन्दी"].index(p[4]) if p[4] in ["English","मराठी","हिन्दी"] else 0)
        submit=st.form_submit_button("Save my farm details",use_container_width=True)
        if submit:
            save_profile(name.strip(),village.strip(),district.strip(),farm.strip(),language)
            st.success("Farm details saved on this device.")
            st.rerun()
    st.caption("Privacy: This starter version stores records in a local SQLite database beside the app. Do not enter sensitive information in a public demo.")

# -------------------- Crop / disease guide --------------------
elif page=="Crop & Disease Guide":
    st.markdown('<div class="section-kicker">LEARN FROM WHAT YOU SEE</div>',unsafe_allow_html=True)
    st.title("Crop & disease guide")
    st.write("Use these general observation prompts while examining a plant. The final crop and disease catalogue should be matched to your team's labelled dataset.")
    st.markdown("""<div class="surface"><h3>What to look for on a leaf</h3>
    <p>🟡 Yellowing or pale areas &nbsp; · &nbsp; 🟤 Brown or dark spots<br><br>
    🌀 Curling or distortion &nbsp; · &nbsp; ⚪ Powdery or unusual surface growth<br><br>
    💧 Water-soaked or soft patches &nbsp; · &nbsp; 🍂 Drying or dead tissue</p>
    <p class="muted">These are visual observations, not disease diagnoses. Similar signs may have different causes, including disease, insects, nutrient stress, or environmental conditions.</p></div>""",unsafe_allow_html=True)
    st.markdown("### A careful next step")
    st.markdown("1. Photograph the upper and lower sides of the leaf.\n2. Note the crop, field, and date.\n3. Check whether the symptoms are spreading to nearby plants.\n4. Compare with verified local crop advisories.\n5. Ask an agricultural expert if symptoms are severe or unclear.")

# -------------------- Seasonal care --------------------
elif page=="Seasonal Care":
    st.markdown('<div class="section-kicker">FIELD NOTES FOR THE SEASON</div>',unsafe_allow_html=True)
    st.title("Seasonal care")
    st.write("A simple planning checklist. This page does not provide a live weather forecast.")
    season=st.selectbox("Choose the current season",["Kharif / Monsoon","Rabi / Winter","Summer","Not sure"])
    area=st.text_input("Your district or nearest town (optional)",placeholder="Enter your area")
    if st.button("Prepare my checklist"):
        st.markdown("### Your field checklist")
        st.write(f"**Season:** {season}  ·  **Area:** {area or 'Not provided'}")
        st.markdown("- Check local rainfall, irrigation and crop advisories.\n- Inspect leaves regularly after wet or humid weather.\n- Keep field observations and photos dated.\n- Follow crop-specific advice from your local agriculture department.")
    st.markdown('<div class="surface-soft"><b>Need current weather?</b><p class="muted">A verified weather service must be connected before AgriVision can display live forecasts or rainfall alerts.</p></div>',unsafe_allow_html=True)

# -------------------- About --------------------
elif page=="About AgriVision":
    st.markdown('<div class="section-kicker">THE PROJECT</div>',unsafe_allow_html=True)
    st.title("AgriVision")
    st.write("A web-based AI prototype for multi-crop plant disease detection using Vision Transformer and Machine Learning.")
    st.markdown("### Project workflow")
    st.markdown("""<div class="surface">
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:center">
    <span class="tag">Leaf image</span> → <span class="tag">Preprocessing</span> → <span class="tag">ViT feature extraction</span> → <span class="tag">ML classifier</span> → <span class="tag">Prediction display</span>
    </div></div>""",unsafe_allow_html=True)
    st.markdown("### What this prototype is designed to do")
    st.markdown("- Accept an uploaded or camera-captured leaf image.\n- Prepare the image for model inference.\n- Display the predicted crop/disease class and confidence only when supported by the connected model.\n- Help users keep clear field observations.")
    st.markdown("### Project team")
    st.write("Samruddhi Kadam · Reshma Kumare · Priyanka Gawade · Pranjal Shelke")
    st.write("Department of Information Technology · MIT Academy of Engineering")
    st.markdown("### Important project note")
    st.warning("Your supplied Review 1 PPT describes a ViT feature-extraction plus machine-learning classifier pipeline. One project-report PDF describes a CNN-based current pipeline in its abstract and also notes that the implementation must be confirmed. Before final submission, make the title, report, diagrams and actual trained model consistent. This app is prepared for a ViT + ML classifier integration, but it does not claim that a trained model is already installed.")
    st.caption("AgriVision is a student prototype and decision-support aid, not a replacement for agricultural experts or laboratory diagnosis.")
