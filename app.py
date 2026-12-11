from datetime import date
from pathlib import Path
import base64
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "model.pkl"
METRICS_PATH = BASE / "model" / "metrics.json"
ASSETS = BASE / "assets"
HERO_IMAGE = ASSETS / "spiderdrive-bmw-hero.webp"
SPIDER_IMAGE = ASSETS / "scroll-spider.png"
YEAR_NOW = date.today().year
INR_TO_USD = 92.93

st.set_page_config(page_title="SPIDERDRIVE AI", page_icon="🚗", layout="wide")

def image_data_uri(path):
    if not path.exists():
        return ""
    mime = "image/webp" if path.suffix.lower() == ".webp" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"

hero_uri = image_data_uri(HERO_IMAGE)
spider_uri = image_data_uri(SPIDER_IMAGE)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
[data-testid="stAppViewContainer"]{{background:radial-gradient(ellipse at 8% 12%,rgba(153,8,31,.17),transparent 30%),radial-gradient(ellipse at 94% 45%,rgba(117,5,25,.13),transparent 32%),linear-gradient(180deg,#08090d,#0a090e 48%,#07080b);color:#f4f1f2;font-family:'DM Sans',sans-serif}}
[data-testid="stHeader"]{{background:rgba(7,8,11,.82)}}
.block-container{{max-width:1240px;padding-top:1.2rem;padding-bottom:2rem}}
h1,h2,h3{{font-family:'Space Grotesk',sans-serif!important}}
.topbar{{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #28242b;padding:12px 0 18px;margin-bottom:38px}}
.wordmark{{font:700 20px 'Space Grotesk';letter-spacing:.04em;color:white}}
.wordmark span,.accent{{color:#ff405b}}
.wordmark small{{display:block;color:#99939a;font:600 9px 'DM Sans';letter-spacing:.22em}}
.navtext{{color:#aaa4ac;font-size:11px;letter-spacing:.06em}}
.eyebrow,.kicker{{color:#ff6479;font-size:10px;font-weight:700;letter-spacing:.2em;text-transform:uppercase}}
.hero{{position:relative;overflow:hidden;border:1px solid rgba(255,80,105,.2);border-radius:22px;padding:clamp(28px,5vw,66px);background-image:linear-gradient(90deg,rgba(5,5,9,.98) 0%,rgba(5,5,9,.88) 38%,rgba(5,5,9,.18) 100%),url("{hero_uri}");background-size:cover;background-position:center 55%;box-shadow:0 30px 90px #0005;min-height:440px;display:flex;flex-direction:column;justify-content:center}}
.hero:after{{content:"";position:absolute;right:8%;top:20%;width:32%;height:58%;border:1px solid #ff506033;border-radius:50%;box-shadow:0 0 0 24px #ff325008,0 0 0 50px #ff325006;pointer-events:none}}
.spider-scroll{{position:fixed;z-index:999;left:22px;top:112px;width:88px;height:auto;max-height:330px;object-fit:contain;pointer-events:none;filter:drop-shadow(0 0 12px #ff183b88);transform-origin:50% 0;animation:spider-drop 1.1s cubic-bezier(.2,.8,.2,1) both,spider-sway 4.5s ease-in-out 1.1s infinite}}
.spider-thread{{position:fixed;z-index:998;left:65px;top:0;width:2px;height:120px;background:linear-gradient(#f8e9ee,#ff2448);box-shadow:0 0 9px #ff234a;pointer-events:none;animation:thread-in 1s ease-out both}}
@keyframes spider-drop{{from{{opacity:0;transform:translateY(-90px) rotate(-8deg)}}to{{opacity:1;transform:translateY(0) rotate(0)}}}}
@keyframes spider-sway{{0%,100%{{rotate:-2deg}}50%{{rotate:2deg}}}}
@keyframes thread-in{{from{{height:0}}to{{height:120px}}}}
@keyframes rise-in{{from{{opacity:0;transform:translateY(22px)}}to{{opacity:1;transform:translateY(0)}}}}
.hero,.panel,.metric,.result{{animation:rise-in .8s ease both}}
html{{scroll-behavior:smooth}}
.hero h1{{font-size:clamp(38px,5.6vw,68px);line-height:1.02;letter-spacing:-.055em;margin:14px 0}}
.hero h1 em{{color:#ff405b;font-style:normal}}
.hero p,.muted{{color:#aaa5ad;max-width:560px;font-size:14px;line-height:1.8}}
.hero-tag{{color:#ff8795;font-size:9px;letter-spacing:.18em;margin-top:28px}}
.section-title{{font:600 clamp(28px,3vw,40px) 'Space Grotesk';letter-spacing:-.04em;margin:0 0 8px;color:#f7f3f4}}
.panel{{background:linear-gradient(145deg,#17161df5,#0c0c11f5);border:1px solid #ffffff17;border-radius:17px;padding:24px;box-shadow:0 20px 60px #0003}}
.panel h3{{font-size:22px;margin:10px 0 4px}}
.panel-sub{{color:#96919a;font-size:12px;margin-bottom:20px}}
[data-testid="stNumberInput"] label,[data-testid="stSelectbox"] label{{color:#d6d0d5!important;font-size:12px!important}}
[data-testid="stNumberInput"] input,[data-testid="stSelectbox"] div[data-baseweb="select"]>div{{background:#101016!important;border-color:#ffffff22!important;color:#f5f1f3!important;border-radius:9px!important}}
[data-testid="stForm"]{{border:0;padding:0}}
[data-testid="stFormSubmitButton"] button{{background:linear-gradient(100deg,#a90f2b,#f12c4b)!important;color:white!important;border:1px solid #ff788a55!important;border-radius:9px!important;min-height:48px;font-weight:700!important;width:100%}}
.result,.metric{{border:1px solid #ffffff18;border-radius:13px;background:linear-gradient(145deg,#17151d,#0e0e14);padding:20px;margin-top:16px}}
.result{{border-color:#ff4b6460;background:radial-gradient(ellipse at 90% 0%,#dc14372b,transparent 50%),#111016}}
.result-label,.metric small{{color:#ff8795;font-size:9px;font-weight:700;letter-spacing:.17em}}
.result-price{{font:700 clamp(32px,4vw,48px) 'Space Grotesk';margin:8px 0;color:white}}
.metric strong{{display:block;font:600 27px 'Space Grotesk';margin-top:9px;color:white}}
.metric-note{{color:#928c95;font-size:11px}}
.bar-bg{{height:8px;background:#29232b;border-radius:99px;overflow:hidden;margin:8px 0 16px}}
.bar-fill{{height:100%;background:linear-gradient(90deg,#9f1028,#ff526b);border-radius:99px}}
.footer{{border-top:1px solid #ffffff17;margin-top:48px;padding:22px 0;color:#89838d;font-size:10px;letter-spacing:.1em}}
@media(max-width:700px){{.navtext{{display:none}}.hero:after{{opacity:.2}}.panel{{padding:17px}}
</style>
""", unsafe_allow_html=True)

st.markdown(f'''<div class="spider-thread"></div>{f'<img class="spider-scroll" src="{spider_uri}" alt="Spider-Man decoration">' if spider_uri else ''}<div class="topbar"><div class="wordmark">SPIDER<span>DRIVE</span><small>AI VALUATION LAB</small></div><div class="navtext"><a href="#overview">OVERVIEW</a>　 /　 <a href="#estimator">PRICE ESTIMATOR</a>　 /　 <a href="#intelligence">MODEL INTELLIGENCE</a></div></div>''', unsafe_allow_html=True)
st.markdown("""
<div class="hero" id="overview">
<div class="eyebrow">✦　AI-POWERED VEHICLE VALUATION</div>
<h1>Know the worth.<br><em>Own the drive.</em></h1>
<p>A sharper way to read the used-car market. Enter your vehicle details and let machine learning reveal an estimated value in seconds.</p>
<div class="hero-tag">01　 CHOOSE YOUR CAR　 ·　 02　 ADD DETAILS　 ·　 03　 REVEAL YOUR ESTIMATE</div>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)

def get_brands(pipeline):
    try:
        prep = pipeline.named_steps["preprocessor"]
        cat_pipe = prep.named_transformers_["cat"]
        encoder = cat_pipe.named_steps["encoder"]
        columns = list(prep.transformers_[1][2])
        idx = columns.index("brand_grouped")
        return sorted(str(x) for x in encoder.categories_[idx])
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return []

def make_frame(car, known_brands):
    lookup = {b.strip().lower(): b for b in known_brands}
    brand = lookup.get(car["brand"].strip().lower(), "Other")
    return pd.DataFrame([{
        "year": int(car["year"]),
        "km_driven_log": np.log1p(float(car["km_driven"])),
        "fuel": car["fuel"],
        "seller_type": car["seller_type"],
        "transmission": car["transmission"],
        "owner": car["owner"],
        "brand_grouped": brand,
    }])

def read_metrics():
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

def metric_num(data, *keys):
    for key in keys:
        try:
            v = float(data[key])
            if np.isfinite(v):
                return v
        except (KeyError, TypeError, ValueError):
            pass
    return None

def fmt(v):
    return "—" if v is None else f"{v:.3f}"

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.info("Make sure model/model.pkl is committed to your GitHub repository.")
    st.stop()

known_brands = get_brands(model)
brands = [b for b in known_brands if b != "Other"]
if "Other" in known_brands:
    brands.append("Other")
if not brands:
    brands = ["Other"]
fuel_types = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
seller_types = ["Individual", "Dealer", "Trustmark Dealer"]
transmissions = ["Manual", "Automatic"]
owners = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]

st.markdown('<div id="estimator"></div><div class="kicker" style="margin-top:42px">THE VALUATION ENGINE / 02</div><div class="section-title">Put your car in the spotlight.</div><p class="muted">Share a few details. Our trained model will calculate an estimated selling price based on the vehicle profile.</p>', unsafe_allow_html=True)
form_col, info_col = st.columns([1.35,.85], gap="large")
with form_col:
    st.markdown('<div class="panel"><div class="kicker">● VEHICLE DATA / 01</div><h3>Tell us about your car</h3><div class="panel-sub">All fields are required for an accurate estimate.</div>', unsafe_allow_html=True)
    with st.form("car_prediction_form"):
        a,b = st.columns(2)
        with a:
            brand = st.selectbox("Car brand", brands)
            year = st.number_input("Manufacturing year", min_value=1990, max_value=YEAR_NOW, value=min(2018,YEAR_NOW), step=1)
            km = st.number_input("Kilometers driven", min_value=0, max_value=1_000_000, value=45000, step=1000)
            fuel = st.selectbox("Fuel type", fuel_types)
        with b:
            seller = st.selectbox("Seller type", seller_types)
            transmission = st.selectbox("Transmission", transmissions)
            owner = st.selectbox("Previous owners", owners)
            st.markdown('<div style="color:#88818b;font-size:11px;padding-top:30px">7 vehicle details · Direct model prediction</div>', unsafe_allow_html=True)
        submitted = st.form_submit_button("Calculate estimated price　 ↗", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        if not 1990 <= int(year) <= YEAR_NOW:
            st.error(f"Manufacturing year must be between 1990 and {YEAR_NOW}.")
        elif not 0 <= km <= 1_000_000:
            st.error("Kilometers driven must be between 0 and 1,000,000.")
        else:
            car = {"brand":brand,"year":year,"km_driven":km,"fuel":fuel,"seller_type":seller,"transmission":transmission,"owner":owner}
            try:
                with st.spinner("Reading vehicle signals and calculating your estimate..."):
                    x = make_frame(car, known_brands)
                    log_price = float(model.predict(x)[0])
                    price_inr = round(max(float(np.expm1(log_price)),0.0),-3)
                    price_usd = price_inr / INR_TO_USD
                st.session_state["prediction"] = {"usd":price_usd,"inr":price_inr}
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.caption("Check that model.pkl and the scikit-learn version used to train it are compatible.")

    if "prediction" in st.session_state:
        p = st.session_state["prediction"]
        st.markdown(f'<div class="result"><div class="result-label">ESTIMATED SELLING PRICE　 ·　 COMPLETE</div><div class="result-price">${p["usd"]:,.0f}</div><div class="muted">Estimated price in US Dollars (USD), converted from the model result in INR.</div><div style="color:#b2aab3;font-size:12px;margin-top:12px">Approx. INR ₹{p["inr"]:,.0f}</div></div>', unsafe_allow_html=True)

with info_col:
    st.markdown("""
    <div class="panel" style="height:100%">
    <div class="kicker">INSIDE THE ENGINE</div>
    <div style="font-size:48px;color:#ff526b;margin:18px 0 8px">✳</div>
    <div style="font:600 23px 'Space Grotesk';line-height:1.2">More than a number.<br><span class="accent">A smarter perspective.</span></div>
    <p class="muted" style="margin-top:14px">SPIDERDRIVE AI uses a trained machine-learning pipeline to interpret your vehicle details and estimate its likely selling price.</p>
    <div style="border-top:1px solid #ffffff19;margin-top:20px;padding-top:16px;line-height:2.4;color:#d7d0d7;font-size:12px">✓　Brand-aware predictions<br>✓　Vehicle profile signals<br>✓　Instant model prediction</div>
    <div class="kicker" style="margin-top:22px">POWERED BY LINEAR REGRESSION</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div id="intelligence"></div><div class="kicker" style="margin-top:42px">UNDER THE HOOD / 03</div><div class="section-title">Model statistics.</div><p class="muted">A clear view of how the valuation model performs on its training and test data.</p>', unsafe_allow_html=True)
metrics = read_metrics()
if not metrics:
    st.info("Model metrics are not available. Add model/metrics.json to display real evaluation scores. No placeholder scores are shown.")
else:
    train_r2 = metric_num(metrics,"train_r2")
    test_r2 = metric_num(metrics,"test_r2")
    mae = metric_num(metrics,"test_mae","test_mae_log")
    rmse = metric_num(metrics,"test_rmse","test_rmse_log")
    train_rows = metric_num(metrics,"training_rows")
    test_rows = metric_num(metrics,"testing_rows")
    cols = st.columns(3)
    cards = [("TEST R² SCORE",test_r2,"How closely predictions match actual values"),("TEST MAE",mae,"Mean absolute error · log scale"),("TEST RMSE",rmse,"Root mean squared error · log scale")]
    for col,(label,value,note) in zip(cols,cards):
        with col:
            st.markdown(f'<div class="metric"><small>{label}</small><strong>{fmt(value)}</strong><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    r1,r2 = st.columns(2)
    for col,label,value in [(r1,"TRAINING ROWS",train_rows),(r2,"TESTING ROWS",test_rows)]:
        with col:
            shown = "—" if value is None else f"{int(value):,}"
            st.markdown(f'<div class="metric"><small>{label}</small><strong>{shown}</strong><div class="metric-note">Dataset records</div></div>',unsafe_allow_html=True)
    if train_r2 is not None or test_r2 is not None:
        st.markdown('<div class="panel" style="margin-top:18px"><div class="kicker">MODEL COMPARISON</div><h3>Training vs testing R²</h3><p class="muted">A closer match indicates more consistent performance.</p>',unsafe_allow_html=True)
        for label,value in [("Training",train_r2),("Testing",test_r2)]:
            if value is not None:
                width = max(0,min(100,value*100))
                st.markdown(f'<div style="font-size:12px">{label}　<b>{value:.3f}</b></div><div class="bar-bg"><div class="bar-fill" style="width:{width:.1f}%"></div></div>',unsafe_allow_html=True)
        st.markdown('<div class="metric-note">MAE and RMSE are reported on the log1p(selling_price) scale.</div></div>',unsafe_allow_html=True)

st.markdown('<div class="footer"><b style="color:#eee">SPIDER<span class="accent">DRIVE</span> AI</b><span style="float:right">CARDEKHO DATASET　 ·　 LINEAR REGRESSION　 ·　 STREAMLIT</span><div style="margin-top:10px;letter-spacing:normal">A machine-learning project that estimates used-car values from vehicle details. Estimates may differ from actual market prices.</div></div>',unsafe_allow_html=True)
