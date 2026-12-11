from __future__ import annotations

from datetime import date
from pathlib import Path
import base64
import html
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
ASSETS_DIR = BASE_DIR / "assets"
HERO_IMAGE = ASSETS_DIR / "spiderdrive-bmw-hero.webp"
SPIDER_IMAGE = ASSETS_DIR / "scroll-spider.png"

YEAR_NOW = date.today().year
INR_TO_USD = 92.93

FUEL_TYPES = ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = [
    "First Owner",
    "Second Owner",
    "Third Owner",
    "Fourth & Above Owner",
    "Test Drive Car",
]

st.set_page_config(
    page_title="SPIDERDRIVE AI — Know Your Car's Worth",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_model():
    """Load and cache the trained scikit-learn pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def read_metrics():
    """Load real model evaluation metrics from model/metrics.json."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@st.cache_data
def image_data_uri(path_str: str) -> str:
    """Encode a local image asset as a base64 data URI for CSS/HTML embedding."""
    path = Path(path_str)
    if not path.exists():
        return ""
    ext = path.suffix.lower()
    mime = "image/webp" if ext == ".webp" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def get_brands(pipeline) -> list[str]:
    """Extract the exact brand categories learned by the OneHotEncoder."""
    try:
        prep = pipeline.named_steps["preprocessor"]
        cat_pipe = prep.named_transformers_["cat"]
        encoder = cat_pipe.named_steps["encoder"]
        columns = list(prep.transformers_[1][2])
        idx = columns.index("brand_grouped")
        return sorted(str(x) for x in encoder.categories_[idx])
    except (KeyError, ValueError, AttributeError, IndexError, TypeError):
        return []


def build_brand_options(known_brands: list[str]) -> list[str]:
    """Order known brands alphabetically with 'Other' placed at the end."""
    brands = [b for b in known_brands if b != "Other"]
    if "Other" in known_brands or not brands:
        brands.append("Other")
    return brands


def make_frame(car: dict, known_brands: list[str]) -> pd.DataFrame:
    """Transform validated user inputs into the exact DataFrame expected by the pipeline."""
    lookup = {b.strip().lower(): b for b in known_brands}
    brand = lookup.get(car["brand"].strip().lower(), "Other")
    return pd.DataFrame(
        [
            {
                "year": int(car["year"]),
                "km_driven_log": np.log1p(float(car["km_driven"])),
                "fuel": car["fuel"],
                "seller_type": car["seller_type"],
                "transmission": car["transmission"],
                "owner": car["owner"],
                "brand_grouped": brand,
            }
        ]
    )


def validate_car_input(
    brand: str,
    year: int,
    km_driven: int,
    fuel: str,
    seller_type: str,
    transmission: str,
    owner: str,
) -> list[str]:
    """Validate form inputs against the model's expected domain and constraints."""
    errors = []
    if not brand:
        errors.append("Please select a car brand.")
    if not 1990 <= int(year) <= YEAR_NOW:
        errors.append(f"Manufacturing year must be between 1990 and {YEAR_NOW}.")
    if not 0 <= int(km_driven) <= 1_000_000:
        errors.append("Kilometers driven must be between 0 and 1,000,000.")
    if fuel not in FUEL_TYPES:
        errors.append("Please select a valid fuel type.")
    if seller_type not in SELLER_TYPES:
        errors.append("Please select a valid seller type.")
    if transmission not in TRANSMISSIONS:
        errors.append("Please select a valid transmission.")
    if owner not in OWNERS:
        errors.append("Please select a valid ownership history.")
    return errors


def predict_car_price(pipeline, car: dict, known_brands: list[str]) -> dict:
    """Run the trained ML pipeline and return formatted INR and USD estimates."""
    frame = make_frame(car, known_brands)
    log_price = float(pipeline.predict(frame)[0])
    price_inr = round(max(float(np.expm1(log_price)), 0.0), -3)
    price_usd = price_inr / INR_TO_USD
    return {
        "usd": price_usd,
        "inr": price_inr,
        "car": car,
    }


def metric_num(data: dict, *keys: str):
    """Safely extract a finite float metric from metrics.json."""
    for key in keys:
        try:
            value = float(data[key])
            if np.isfinite(value):
                return value
        except (KeyError, TypeError, ValueError):
            pass
    return None


def fmt_metric(value, digits: int = 3) -> str:
    """Format a float metric or return an em-dash when unavailable."""
    return "—" if value is None else f"{value:.{digits}f}"


def inject_styles(hero_uri: str) -> None:
    """Inject the complete dark automotive design system, animations, and responsive CSS."""
    hero_bg_css = (
        f'background-image: url("{hero_uri}");'
        if hero_uri
        else "background: radial-gradient(ellipse at 75% 45%, rgba(211, 18, 48, .25), transparent 55%), #090a0d;"
    )
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {{
  --sd-bg: #08090c;
  --sd-bg-soft: #0d0e12;
  --sd-panel: rgba(18, 19, 24, 0.94);
  --sd-red: #f3263f;
  --sd-red-bright: #ff3b50;
  --sd-red-deep: #a80d25;
  --sd-blue: #4f8cff;
  --sd-text: #f7f6f5;
  --sd-muted: #a5a4a8;
  --sd-muted-dark: #6c6d74;
  --sd-line: rgba(255, 255, 255, 0.09);
  --sd-font-body: 'DM Sans', sans-serif;
  --sd-font-display: 'Space Grotesk', sans-serif;
}}

html {{
  scroll-behavior: smooth;
}}

/* Hide default Streamlit chrome while keeping layout clean */
#MainMenu, header[data-testid="stHeader"], footer {{
  visibility: hidden;
  height: 0;
}}

[data-testid="stAppViewContainer"] {{
  background:
    radial-gradient(ellipse at 10% 10%, rgba(168, 13, 37, 0.16), transparent 34%),
    radial-gradient(ellipse at 92% 42%, rgba(79, 140, 255, 0.07), transparent 32%),
    radial-gradient(ellipse at 85% 82%, rgba(168, 13, 37, 0.11), transparent 36%),
    linear-gradient(180deg, #08090c 0%, #0a0b0f 52%, #07080b 100%);
  color: var(--sd-text);
  font-family: var(--sd-font-body);
  overflow-x: hidden;
}}

.block-container {{
  max-width: 1240px;
  padding-top: 0.75rem !important;
  padding-bottom: 2rem !important;
}}

h1, h2, h3, h4 {{
  font-family: var(--sd-font-display) !important;
}}

/* Non-blocking cinematic intro overlay (auto-fades via CSS) */
.sd-intro-loader {{
  position: fixed;
  inset: 0;
  z-index: 99999;
  display: grid;
  place-items: center;
  background: radial-gradient(ellipse at 50% 45%, rgba(147, 6, 32, 0.25), transparent 38%), #07080b;
  animation: sd-intro-exit 0.65s 1.05s ease forwards;
  pointer-events: none;
}}
.sd-intro-inner {{
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
}}
.sd-intro-mark {{
  display: grid;
  place-items: center;
  width: 72px;
  height: 72px;
  border-radius: 20px;
  color: #ff4056;
  border: 1px solid rgba(255, 55, 80, 0.38);
  background: linear-gradient(145deg, rgba(255, 42, 68, 0.16), rgba(255, 42, 68, 0.03));
  box-shadow: 0 0 48px rgba(236, 18, 53, 0.22);
  animation: sd-pop 0.7s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.sd-intro-wordmark {{
  margin-top: 16px;
  font-family: var(--sd-font-display);
  font-size: 18px;
  font-weight: 700;
  letter-spacing: 0.12em;
  color: #f7f5f6;
}}
.sd-intro-wordmark span {{
  color: #ff4056;
}}
.sd-intro-track {{
  width: 180px;
  height: 2px;
  margin-top: 18px;
  background: rgba(255, 255, 255, 0.12);
  overflow: hidden;
  border-radius: 99px;
}}
.sd-intro-track span {{
  display: block;
  width: 100%;
  height: 100%;
  background: linear-gradient(90deg, #a20c27, #ff455d);
  transform-origin: left;
  animation: sd-progress 0.95s 0.08s cubic-bezier(0.6, 0, 0.2, 1) forwards;
}}
.sd-intro-sub {{
  margin-top: 10px;
  color: #7b767e;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.2em;
}}

/* Scroll progress bar */
.sd-scroll-progress {{
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  z-index: 9999;
  background: rgba(255, 255, 255, 0.06);
  pointer-events: none;
}}
.sd-scroll-progress span {{
  display: block;
  width: 100%;
  height: 100%;
  background: linear-gradient(90deg, #9e0a26, #ff334f, #4f8cff);
  box-shadow: 0 0 12px rgba(255, 40, 67, 0.75);
  transform: scaleX(0);
  transform-origin: left center;
  transition: transform 0.08s linear;
}}

/* Sticky glassmorphic topbar */
.sd-topbar {{
  position: sticky;
  top: 0;
  z-index: 900;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 14px 20px;
  margin-bottom: 24px;
  border: 1px solid rgba(255, 255, 255, 0.075);
  border-radius: 14px;
  background: rgba(10, 11, 15, 0.84);
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  box-shadow: 0 16px 40px rgba(0, 0, 0, 0.28);
}}
.sd-brand {{
  display: inline-flex;
  align-items: center;
  gap: 11px;
  text-decoration: none;
  color: var(--sd-text);
}}
.sd-brand-icon {{
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  border-radius: 11px;
  color: var(--sd-red-bright);
  background: linear-gradient(145deg, rgba(243, 38, 63, 0.16), rgba(243, 38, 63, 0.03));
  border: 1px solid rgba(243, 38, 63, 0.36);
  transition: transform 0.3s ease, box-shadow 0.3s ease;
}}
.sd-brand:hover .sd-brand-icon {{
  transform: rotate(-8deg) scale(1.05);
  box-shadow: 0 0 24px rgba(243, 38, 63, 0.25);
}}
.sd-wordmark {{
  display: flex;
  flex-direction: column;
  line-height: 1.05;
  font-family: var(--sd-font-display);
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #fff;
}}
.sd-wordmark span {{
  color: var(--sd-red-bright);
}}
.sd-wordmark small {{
  margin-top: 4px;
  color: #82828b;
  font-family: var(--sd-font-body);
  font-size: 8px;
  font-weight: 700;
  letter-spacing: 0.22em;
}}
.sd-nav {{
  display: flex;
  align-items: center;
  gap: clamp(14px, 2.4vw, 34px);
  flex-wrap: wrap;
}}
.sd-nav-link {{
  position: relative;
  color: #a6a5ad;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
  text-decoration: none;
  padding: 6px 2px;
  transition: color 0.25s ease;
}}
.sd-nav-link::after {{
  content: "";
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 1.5px;
  background: var(--sd-red-bright);
  transform: scaleX(0);
  transform-origin: left;
  transition: transform 0.25s ease;
}}
.sd-nav-link:hover,
.sd-nav-link.active {{
  color: #ffffff;
}}
.sd-nav-link:hover::after,
.sd-nav-link.active::after {{
  transform: scaleX(1);
}}
.sd-nav-cta {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 10px 15px;
  border: 1px solid rgba(243, 38, 63, 0.42);
  border-radius: 7px;
  background: rgba(243, 38, 63, 0.1);
  color: #fff !important;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-decoration: none !important;
  transition: transform 0.25s ease, background 0.25s ease, border-color 0.25s ease;
}}
.sd-nav-cta:hover {{
  transform: translateY(-2px);
  background: rgba(243, 38, 63, 0.2);
  border-color: var(--sd-red-bright);
}}

/* Hero Section */
.sd-hero {{
  position: relative;
  isolation: isolate;
  overflow: hidden;
  min-height: 520px;
  border: 1px solid rgba(255, 80, 105, 0.2);
  border-radius: 20px;
  padding: clamp(32px, 5vw, 64px);
  display: flex;
  align-items: center;
  background: #090a0d;
  box-shadow: 0 32px 90px rgba(0, 0, 0, 0.45);
  animation: sd-rise-in 0.8s ease both;
}}
.sd-hero-bg {{
  position: absolute;
  inset: -2%;
  z-index: -2;
  {hero_bg_css}
  background-size: cover;
  background-position: center 54%;
  animation: sd-hero-camera 28s ease-in-out infinite alternate;
}}
.sd-hero-shade {{
  position: absolute;
  inset: 0;
  z-index: -1;
  background:
    linear-gradient(90deg, #08090c 0%, rgba(8, 9, 12, 0.95) 28%, rgba(8, 9, 12, 0.68) 54%, rgba(8, 9, 12, 0.25) 100%),
    linear-gradient(0deg, #08090c 0%, transparent 28%, rgba(8, 9, 12, 0.22) 100%);
}}
.sd-hero-hud {{
  position: absolute;
  right: 4%;
  top: 50%;
  transform: translateY(-50%);
  width: min(44%, 520px);
  height: 360px;
  border: 1px solid rgba(255, 93, 112, 0.2);
  border-radius: 16px;
  background:
    radial-gradient(ellipse at 50% 53%, rgba(211, 18, 48, 0.14), transparent 48%),
    linear-gradient(135deg, rgba(17, 16, 22, 0.72), rgba(8, 9, 13, 0.22));
  overflow: hidden;
  pointer-events: none;
  z-index: 1;
}}
.sd-hero-hud::after {{
  content: "";
  position: absolute;
  top: -20%;
  left: 10%;
  right: 10%;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255, 85, 105, 0.85), transparent);
  box-shadow: 0 0 18px rgba(255, 40, 68, 0.75);
  animation: sd-hud-scan 6s ease-in-out infinite;
}}
.sd-hud-orbit-outer {{
  position: absolute;
  top: 50%;
  left: 50%;
  width: 280px;
  height: 280px;
  margin: -140px 0 0 -140px;
  border-radius: 50%;
  border: 1px dashed rgba(255, 78, 99, 0.28);
  animation: sd-spin 36s linear infinite;
}}
.sd-hud-orbit-inner {{
  position: absolute;
  top: 50%;
  left: 50%;
  width: 200px;
  height: 200px;
  margin: -100px 0 0 -100px;
  border-radius: 50%;
  border: 1px solid rgba(79, 140, 255, 0.16);
  animation: sd-breathe 5s ease-in-out infinite;
}}
.sd-hud-car {{
  position: absolute;
  left: 50%;
  top: 50%;
  width: 84%;
  transform: translate(-50%, -48%);
  opacity: 0.9;
}}
.sd-hud-topline,
.sd-hud-bottomline {{
  position: absolute;
  left: 20px;
  right: 20px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 8px;
  font-weight: 700;
  letter-spacing: 0.16em;
  color: rgba(255, 255, 255, 0.55);
}}
.sd-hud-topline {{ top: 16px; }}
.sd-hud-bottomline {{ bottom: 16px; }}
.sd-live-dot {{
  display: inline-block;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #ff334b;
  box-shadow: 0 0 10px rgba(255, 51, 75, 0.9);
  margin-right: 6px;
  animation: sd-pulse-dot 2s ease-out infinite;
}}
.sd-hero-copy {{
  position: relative;
  z-index: 3;
  max-width: 590px;
}}
.sd-eyebrow {{
  display: inline-flex;
  align-items: center;
  gap: 10px;
  color: #ff6b7f;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.22em;
  text-transform: uppercase;
}}
.sd-eyebrow-line {{
  width: 24px;
  height: 1px;
  background: var(--sd-red-bright);
  box-shadow: 0 0 10px rgba(243, 38, 63, 0.7);
}}
.sd-hero h1 {{
  margin: 18px 0 16px;
  font-size: clamp(40px, 5.4vw, 72px);
  font-weight: 700;
  line-height: 1.01;
  letter-spacing: -0.05em;
  color: #ffffff;
}}
.sd-hero h1 em {{
  font-style: normal;
  color: var(--sd-red-bright);
}}
.sd-hero-desc {{
  max-width: 480px;
  color: #b7b5bc;
  font-size: 14px;
  line-height: 1.75;
}}
.sd-hero-actions {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 18px;
  margin-top: 28px;
}}
.sd-btn-primary {{
  display: inline-flex;
  align-items: center;
  gap: 14px;
  padding: 13px 22px;
  border-radius: 8px;
  border: 1px solid var(--sd-red);
  background: linear-gradient(110deg, #e51a35, #ae1029);
  color: #fff !important;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.03em;
  text-decoration: none !important;
  box-shadow: 0 12px 30px rgba(205, 18, 46, 0.26);
  transition: transform 0.25s ease, box-shadow 0.25s ease, filter 0.25s ease;
}}
.sd-btn-primary:hover {{
  transform: translateY(-2px);
  filter: brightness(1.1);
  box-shadow: 0 16px 36px rgba(205, 18, 46, 0.38);
}}
.sd-btn-secondary {{
  display: inline-flex;
  align-items: center;
  gap: 9px;
  padding: 12px 18px;
  border-radius: 8px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.04);
  color: #e4e2e7 !important;
  font-size: 12px;
  font-weight: 600;
  text-decoration: none !important;
  transition: border-color 0.25s ease, background 0.25s ease, transform 0.25s ease;
}}
.sd-btn-secondary:hover {{
  transform: translateY(-2px);
  border-color: rgba(79, 140, 255, 0.55);
  background: rgba(79, 140, 255, 0.09);
}}
.sd-hero-steps {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 18px;
  margin-top: 38px;
  padding-top: 20px;
  border-top: 1px solid rgba(255, 255, 255, 0.09);
}}
.sd-hero-step {{
  display: flex;
  align-items: center;
  gap: 9px;
  font-size: 11px;
  color: #a8a6ad;
}}
.sd-hero-step strong {{
  color: var(--sd-red-bright);
  font-family: var(--sd-font-display);
  font-size: 12px;
}}

/* Section Headers */
.sd-section-anchor {{
  scroll-margin-top: 90px;
  margin-top: 54px;
}}
.sd-section-title {{
  margin: 10px 0 8px;
  font-family: var(--sd-font-display);
  font-size: clamp(28px, 3.2vw, 42px);
  font-weight: 600;
  letter-spacing: -0.04em;
  color: #f7f4f5;
}}
.sd-section-title span {{
  color: var(--sd-red-bright);
}}
.sd-muted {{
  color: var(--sd-muted);
  max-width: 580px;
  font-size: 14px;
  line-height: 1.75;
}}

/* Form Styling (targets Streamlit's native form directly without broken div nesting) */
[data-testid="stForm"] {{
  background: linear-gradient(145deg, rgba(23, 24, 30, 0.95), rgba(12, 13, 17, 0.98));
  border: 1px solid rgba(255, 255, 255, 0.095) !important;
  border-radius: 16px !important;
  padding: 26px !important;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.35);
  animation: sd-rise-in 0.75s ease both;
}}
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label {{
  color: #dad8de !important;
  font-size: 12px !important;
  font-weight: 600 !important;
}}
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
  background: #101117 !important;
  border: 1px solid rgba(255, 255, 255, 0.13) !important;
  color: #f5f2f4 !important;
  border-radius: 9px !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}}
[data-testid="stNumberInput"] input:focus,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {{
  border-color: rgba(243, 38, 63, 0.8) !important;
  box-shadow: 0 0 0 3px rgba(243, 38, 63, 0.14) !important;
}}
[data-testid="stFormSubmitButton"] button {{
  background: linear-gradient(105deg, #e51b36, #b10e29) !important;
  color: #ffffff !important;
  border: 1px solid rgba(255, 120, 138, 0.45) !important;
  border-radius: 9px !important;
  min-height: 50px !important;
  font-weight: 700 !important;
  letter-spacing: 0.03em !important;
  box-shadow: 0 12px 30px rgba(201, 18, 46, 0.22) !important;
  transition: transform 0.22s ease, filter 0.22s ease, box-shadow 0.22s ease !important;
}}
[data-testid="stFormSubmitButton"] button:hover {{
  transform: translateY(-2px) !important;
  filter: brightness(1.1) !important;
  box-shadow: 0 16px 34px rgba(201, 18, 46, 0.34) !important;
}}

/* Cards & Panels */
.sd-panel {{
  background: linear-gradient(145deg, rgba(23, 24, 30, 0.94), rgba(12, 13, 17, 0.98));
  border: 1px solid var(--sd-line);
  border-radius: 16px;
  padding: 26px;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.28);
  animation: sd-rise-in 0.8s ease both;
}}
.sd-info-spider {{
  width: 84px;
  height: 84px;
  margin: 18px 0 14px;
  color: var(--sd-red-bright);
  filter: drop-shadow(0 0 18px rgba(243, 38, 63, 0.22));
  animation: sd-float 5s ease-in-out infinite;
}}
.sd-checklist {{
  border-top: 1px solid var(--sd-line);
  margin-top: 18px;
  padding-top: 14px;
}}
.sd-check-item {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 0;
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
  font-size: 12px;
  color: #dcd9e0;
}}
.sd-check-badge {{
  color: var(--sd-red-bright);
  font-family: var(--sd-font-display);
  font-size: 10px;
  font-weight: 700;
}}

/* Prediction Result Card */
.sd-result-card {{
  margin-top: 22px;
  padding: 24px;
  border-radius: 16px;
  border: 1px solid rgba(243, 38, 63, 0.48);
  background:
    radial-gradient(ellipse at 92% 0%, rgba(220, 20, 55, 0.24), transparent 52%),
    radial-gradient(ellipse at 10% 100%, rgba(79, 140, 255, 0.1), transparent 45%),
    linear-gradient(145deg, #17151e, #0e0f14);
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
  animation: sd-reveal-result 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.sd-result-topline {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
.sd-result-label {{
  color: #ff8e9c;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.18em;
}}
.sd-result-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 99px;
  border: 1px solid rgba(243, 38, 63, 0.4);
  background: rgba(243, 38, 63, 0.12);
  color: #ffc2ca;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.12em;
}}
.sd-result-price {{
  margin: 12px 0 4px;
  font-family: var(--sd-font-display);
  font-size: clamp(36px, 4.5vw, 54px);
  font-weight: 700;
  letter-spacing: -0.04em;
  color: #ffffff;
}}
.sd-result-inr {{
  color: #c8c3cc;
  font-size: 14px;
  font-weight: 600;
  margin-bottom: 14px;
}}
.sd-summary-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: 10px;
  margin-top: 16px;
  padding-top: 16px;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
}}
.sd-summary-item {{
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid rgba(255, 255, 255, 0.06);
  border-radius: 9px;
  padding: 9px 11px;
}}
.sd-summary-item small {{
  display: block;
  color: #8b8892;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}}
.sd-summary-item strong {{
  display: block;
  margin-top: 3px;
  color: #f4f1f3;
  font-size: 12px;
  font-weight: 600;
}}
.sd-disclaimer {{
  margin-top: 14px;
  color: #8f8a94;
  font-size: 11px;
  line-height: 1.5;
}}

/* Model Intelligence & Gauge */
.sd-stats-overview {{
  display: grid;
  grid-template-columns: minmax(250px, 0.85fr) minmax(0, 1.65fr);
  gap: 24px;
  padding: 26px;
  border: 1px solid var(--sd-line);
  border-radius: 16px;
  background:
    radial-gradient(ellipse at 16% 85%, rgba(190, 14, 43, 0.12), transparent 48%),
    linear-gradient(145deg, rgba(20, 20, 26, 0.97), rgba(10, 11, 15, 0.98));
  margin-top: 22px;
}}
.sd-gauge-side {{
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding-right: 20px;
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}}
.sd-gauge-wrap {{
  position: relative;
  width: min(100%, 240px);
  margin-top: 12px;
}}
.sd-gauge-value {{
  position: absolute;
  left: 0;
  right: 0;
  bottom: 4px;
  text-align: center;
}}
.sd-gauge-value strong {{
  display: block;
  font-family: var(--sd-font-display);
  font-size: 36px;
  font-weight: 700;
  color: #ffffff;
  line-height: 1;
}}
.sd-gauge-value span {{
  display: block;
  margin-top: 6px;
  color: #86848e;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.16em;
}}
.sd-metric-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin-top: 16px;
}}
.sd-metric-card {{
  padding: 18px 16px;
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 12px;
  background: linear-gradient(145deg, rgba(255, 255, 255, 0.035), rgba(255, 255, 255, 0.01));
  transition: transform 0.25s ease, border-color 0.25s ease, background 0.25s ease;
}}
.sd-metric-card:hover {{
  transform: translateY(-3px);
  border-color: rgba(255, 65, 91, 0.35);
  background: linear-gradient(145deg, rgba(255, 51, 79, 0.07), rgba(255, 255, 255, 0.015));
}}
.sd-metric-card small {{
  display: block;
  color: #a9a7b0;
  font-size: 9px;
  font-weight: 700;
  letter-spacing: 0.15em;
}}
.sd-metric-card strong {{
  display: block;
  margin-top: 10px;
  font-family: var(--sd-font-display);
  font-size: 28px;
  font-weight: 600;
  color: #ffffff;
}}
.sd-metric-note {{
  margin-top: 6px;
  color: #7c7a84;
  font-size: 11px;
}}
.sd-bar-bg {{
  height: 9px;
  background: rgba(255, 255, 255, 0.07);
  border-radius: 99px;
  overflow: hidden;
  margin: 8px 0 16px;
}}
.sd-bar-fill {{
  height: 100%;
  background: linear-gradient(90deg, #9f1028, #ff526b);
  border-radius: 99px;
  box-shadow: 0 0 16px rgba(243, 38, 63, 0.3);
  animation: sd-grow-bar 1.1s cubic-bezier(0.2, 0.8, 0.2, 1) both;
}}

/* About Grid */
.sd-about-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 14px;
  margin-top: 22px;
}}
.sd-about-card {{
  padding: 20px;
  border: 1px solid var(--sd-line);
  border-radius: 14px;
  background: linear-gradient(145deg, rgba(22, 23, 29, 0.94), rgba(12, 13, 17, 0.98));
  transition: transform 0.25s ease, border-color 0.25s ease;
}}
.sd-about-card:hover {{
  transform: translateY(-3px);
  border-color: rgba(79, 140, 255, 0.35);
}}
.sd-about-num {{
  color: var(--sd-red-bright);
  font-family: var(--sd-font-display);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.14em;
}}
.sd-about-card h4 {{
  margin: 10px 0 8px;
  font-size: 16px;
  color: #ffffff;
}}
.sd-about-card p {{
  margin: 0;
  color: #9e9ca4;
  font-size: 12px;
  line-height: 1.65;
}}

/* Footer */
.sd-footer {{
  margin-top: 56px;
  padding: 28px 0 14px;
  border-top: 1px solid var(--sd-line);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  color: #86838d;
  font-size: 11px;
}}
.sd-footer-links {{
  display: flex;
  flex-wrap: wrap;
  gap: 18px;
}}
.sd-footer-links a {{
  color: #b5b2bc;
  text-decoration: none;
  font-weight: 600;
  transition: color 0.2s ease;
}}
.sd-footer-links a:hover {{
  color: var(--sd-red-bright);
}}

/* Keyframes */
@keyframes sd-intro-exit {{
  to {{ opacity: 0; visibility: hidden; }}
}}
@keyframes sd-progress {{
  from {{ transform: scaleX(0); }}
  to {{ transform: scaleX(1); }}
}}
@keyframes sd-pop {{
  from {{ opacity: 0; transform: scale(0.84); }}
  to {{ opacity: 1; transform: scale(1); }}
}}
@keyframes sd-rise-in {{
  from {{ opacity: 0; transform: translateY(18px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes sd-reveal-result {{
  from {{ opacity: 0; transform: translateY(10px) scale(0.99); }}
  to {{ opacity: 1; transform: translateY(0) scale(1); }}
}}
@keyframes sd-hero-camera {{
  from {{ transform: scale(1.015) translate3d(0, 0, 0); }}
  to {{ transform: scale(1.09) translate3d(-1%, -0.4%, 0); }}
}}
@keyframes sd-hud-scan {{
  0% {{ top: -15%; opacity: 0; }}
  20% {{ opacity: 1; }}
  80% {{ opacity: 1; }}
  100% {{ top: 115%; opacity: 0; }}
}}
@keyframes sd-spin {{
  to {{ transform: rotate(360deg); }}
}}
@keyframes sd-breathe {{
  0%, 100% {{ transform: scale(0.97); opacity: 0.7; }}
  50% {{ transform: scale(1.03); opacity: 1; }}
}}
@keyframes sd-float {{
  0%, 100% {{ transform: translateY(0); }}
  50% {{ transform: translateY(-6px); }}
}}
@keyframes sd-pulse-dot {{
  0%, 100% {{ opacity: 1; transform: scale(1); }}
  50% {{ opacity: 0.55; transform: scale(1.3); }}
}}
@keyframes sd-grow-bar {{
  from {{ width: 0; }}
}}

/* Responsive Breakpoints */
@media (max-width: 980px) {{
  .sd-hero-hud {{ display: none; }}
  .sd-stats-overview {{ grid-template-columns: 1fr; }}
  .sd-gauge-side {{ padding-right: 0; padding-bottom: 20px; border-right: 0; border-bottom: 1px solid rgba(255, 255, 255, 0.08); }}
  .sd-about-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 700px) {{
  .sd-topbar {{ flex-wrap: wrap; padding: 12px 14px; gap: 10px; }}
  .sd-nav-cta {{ display: none; }}
  .sd-nav {{ width: 100%; justify-content: space-between; border-top: 1px solid rgba(255, 255, 255, 0.06); padding-top: 8px; }}
  .sd-metric-grid {{ grid-template-columns: 1fr; }}
  .sd-about-grid {{ grid-template-columns: 1fr; }}
  .sd-hero {{ min-height: 440px; padding: 26px 20px; }}
  .sd-intro-loader {{ display: none; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }}
}}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_intro_and_navbar() -> None:
    """Render the brief non-blocking startup overlay, scroll progress bar, and sticky navbar."""
    st.markdown(
        """
<div class="sd-intro-loader" aria-hidden="true">
  <div class="sd-intro-inner">
    <div class="sd-intro-mark">
      <svg width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M32 8v12M32 20c-7 0-10 8-10 17 0 11 4 18 10 18s10-7 10-18c0-9-3-17-10-17Z" fill="currentColor"/>
        <path d="m23 26-12-8-7 2 6 9 12 4M22 37l-13 3-5 9 12-1 10-7M26 48l-5 10 3 4 8-10M41 26l12-8 7 2-6 9-12 4M42 37l13 3 5 9-12-1-10-7M38 48l5 10-3 4-8-10" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </div>
    <div class="sd-intro-wordmark">SPIDER<span>DRIVE</span> AI</div>
    <div class="sd-intro-track"><span></span></div>
    <div class="sd-intro-sub">VEHICLE INTELLIGENCE INITIALIZING</div>
  </div>
</div>

<div class="sd-scroll-progress" aria-hidden="true"><span id="sd-scroll-bar"></span></div>

<header class="sd-topbar">
  <a class="sd-brand" href="#overview">
    <span class="sd-brand-icon" aria-hidden="true">
      <svg width="26" height="26" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M32 24.5c-4.7 0-7.2 5.2-7.2 11.6 0 7.6 3.2 12.9 7.2 12.9s7.2-5.3 7.2-12.9c0-6.4-2.5-11.6-7.2-11.6Z" fill="currentColor"/>
        <path d="m25.8 29.4-9.4-8.2-8.1 1.1 5.1 7.4 10 5.2M25.2 37.4l-10.7 2.2-5.1 7.3 9-.1 8.6-5.8M26.3 44.2l-6.2 8.9 1.4 6.1 6.3-5.2 3.7-6.3M38.2 29.4l9.4-8.2 8.1 1.1-5.1 7.4-10 5.2M38.8 37.4l10.7 2.2 5.1 7.3-9-.1-8.6-5.8M37.7 44.2l6.2 8.9-1.4 6.1-6.3-5.2-3.7-6.3" stroke="currentColor" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
    </span>
    <span class="sd-wordmark"><span>SPIDER<span style="color:#ff3b50">DRIVE</span></span><small>AI VALUATION LAB</small></span>
  </a>
  <nav class="sd-nav" aria-label="Primary navigation">
    <a class="sd-nav-link" href="#overview">Overview</a>
    <a class="sd-nav-link" href="#estimator">Price Estimator</a>
    <a class="sd-nav-link" href="#intelligence">Model Intelligence</a>
    <a class="sd-nav-link" href="#about">About</a>
  </nav>
  <a class="sd-nav-cta" href="#estimator">Launch Estimator <span>↗</span></a>
</header>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    """Render the dark automotive hero section with animated HUD schematic."""
    st.markdown(
        """
<section class="sd-hero" id="overview">
  <div class="sd-hero-bg" aria-hidden="true"></div>
  <div class="sd-hero-shade" aria-hidden="true"></div>

  <div class="sd-hero-hud" aria-hidden="true">
    <div class="sd-hud-topline">
      <span><i class="sd-live-dot"></i>SPIDERDRIVE / LIVE SYSTEM</span>
      <span>SD-AI.01</span>
    </div>
    <div class="sd-hud-orbit-outer"></div>
    <div class="sd-hud-orbit-inner"></div>
    <svg class="sd-hud-car" viewBox="0 0 720 340" fill="none" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="sd-car-stroke" x1="120" y1="120" x2="600" y2="280" gradientUnits="userSpaceOnUse">
          <stop stop-color="#ff8792"/>
          <stop offset="0.5" stop-color="#ff304e"/>
          <stop offset="1" stop-color="#4f8cff"/>
        </linearGradient>
      </defs>
      <path d="M95 244L119 218Q133 204 168 196L249 176L302 125Q324 105 360 104L472 115Q505 119 531 151L572 191L615 207Q635 214 642 236L638 255L582 263C578 229 554 207 523 207C490 207 466 231 463 264L260 264C257 231 233 208 201 208C169 208 145 231 142 264L108 260L95 244Z" fill="rgba(255,54,84,0.08)" stroke="url(#sd-car-stroke)" stroke-width="2.4"/>
      <path d="M251 176L307 130Q324 116 359 116L468 126Q492 129 516 153L546 190L219 190L251 176Z" stroke="#ff6479" stroke-opacity="0.7" stroke-width="1.5"/>
      <circle cx="201" cy="259" r="39" fill="#090a0e" stroke="#ff405b" stroke-width="2"/>
      <circle cx="201" cy="259" r="26" stroke="#ff8997" stroke-opacity="0.6" stroke-width="1.5" stroke-dasharray="3 6"/>
      <circle cx="523" cy="259" r="39" fill="#090a0e" stroke="#ff405b" stroke-width="2"/>
      <circle cx="523" cy="259" r="26" stroke="#ff8997" stroke-opacity="0.6" stroke-width="1.5" stroke-dasharray="3 6"/>
    </svg>
    <div class="sd-hud-bottomline">
      <span>VEHICLE PROFILE / READY</span>
      <span>PIPELINE: SCIKIT-LEARN</span>
    </div>
  </div>

  <div class="sd-hero-copy">
    <div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>AI-POWERED VEHICLE VALUATION</div>
    <h1>Know Your Car's<br><em>Worth.</em></h1>
    <p class="sd-hero-desc">A sharper way to read the used-car market. Enter your vehicle's specifications and let our trained Linear Regression pipeline estimate its fair selling value in seconds.</p>
    <div class="sd-hero-actions">
      <a class="sd-btn-primary" href="#estimator">Estimate Your Car <span>↗</span></a>
      <a class="sd-btn-secondary" href="#intelligence">Explore Model</a>
    </div>
    <div class="sd-hero-steps">
      <div class="sd-hero-step"><strong>01</strong><span>Choose your car</span></div>
      <div class="sd-hero-step"><strong>02</strong><span>Add vehicle details</span></div>
      <div class="sd-hero-step"><strong>03</strong><span>Reveal your estimate</span></div>
    </div>
  </div>
</section>
        """,
        unsafe_allow_html=True,
    )


def render_engine_info_card() -> None:
    """Render the companion engine info panel next to the prediction form."""
    st.markdown(
        """
<div class="sd-panel" style="height:100%">
  <div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>INSIDE THE ENGINE</div>
  <div class="sd-info-spider" aria-hidden="true">
    <svg viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
      <circle cx="60" cy="60" r="54" stroke="currentColor" stroke-opacity="0.22" stroke-dasharray="2 6"/>
      <circle cx="60" cy="60" r="40" stroke="currentColor" stroke-opacity="0.45"/>
      <path d="M60 36c-6 0-9 6.5-9 14.5 0 9.5 4 16 9 16s9-6.5 9-16c0-8-3-14.5-9-14.5Z" fill="currentColor"/>
      <path d="m52 43-12-10-10 1 6 9 13 6M51 53l-14 3-6 9 11 0 11-7M53 62l-8 11 2 7 8-6 4-8M68 43l12-10 10 1-6 9-13 6M69 53l14 3 6 9-11 0-11-7M67 62l8 11-2 7-8-6-4-8" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
  </div>
  <h3 style="font-size:24px;line-height:1.2;margin:0 0 10px;color:#fff">More than a number.<br><span style="color:#ff3b50">A smarter perspective.</span></h3>
  <p class="sd-muted" style="font-size:13px">SPIDERDRIVE AI uses a trained scikit-learn preprocessing and regression pipeline to interpret your vehicle profile and estimate its selling price.</p>
  <div class="sd-checklist">
    <div class="sd-check-item"><span>✓ Brand-aware One-Hot encoding</span><span class="sd-check-badge">18 BRANDS</span></div>
    <div class="sd-check-item"><span>✓ Log-scaled mileage &amp; target</span><span class="sd-check-badge">LOG1P</span></div>
    <div class="sd-check-item"><span>✓ Real-time pipeline inference</span><span class="sd-check-badge">INSTANT</span></div>
  </div>
  <div class="sd-eyebrow" style="margin-top:20px;color:#8e8b95">POWERED BY LINEAR REGRESSION</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result(prediction: dict) -> None:
    """Render the animated prediction result card with currency formatting and vehicle summary."""
    car = prediction["car"]
    usd_val = prediction["usd"]
    inr_val = prediction["inr"]
    safe_brand = html.escape(str(car["brand"]))
    safe_fuel = html.escape(str(car["fuel"]))
    safe_seller = html.escape(str(car["seller_type"]))
    safe_trans = html.escape(str(car["transmission"]))
    safe_owner = html.escape(str(car["owner"]))

    st.markdown(
        f"""
<div class="sd-result-card" id="prediction-result">
  <div class="sd-result-topline">
    <span class="sd-result-label">ESTIMATED SELLING PRICE</span>
    <span class="sd-result-badge"><span class="sd-live-dot" style="margin-right:2px"></span>COMPLETE</span>
  </div>
  <div class="sd-result-price" data-count-target="{usd_val:.0f}" data-count-prefix="$" data-count-decimals="0">${usd_val:,.0f}</div>
  <div class="sd-result-inr">Approx. INR ₹{inr_val:,.0f} <span style="color:#7e7b86;font-weight:400">(converted at ₹{INR_TO_USD:.2f} / USD)</span></div>

  <div class="sd-summary-grid">
    <div class="sd-summary-item"><small>Brand</small><strong>{safe_brand}</strong></div>
    <div class="sd-summary-item"><small>Year</small><strong>{int(car["year"])}</strong></div>
    <div class="sd-summary-item"><small>Mileage</small><strong>{int(car["km_driven"]):,} km</strong></div>
    <div class="sd-summary-item"><small>Fuel</small><strong>{safe_fuel}</strong></div>
    <div class="sd-summary-item"><small>Transmission</small><strong>{safe_trans}</strong></div>
    <div class="sd-summary-item"><small>Seller</small><strong>{safe_seller}</strong></div>
    <div class="sd-summary-item"><small>Ownership</small><strong>{safe_owner}</strong></div>
  </div>

  <div class="sd-disclaimer">
    ⓘ <strong>Estimate Disclaimer:</strong> This valuation is generated by our trained Linear Regression model on historical CarDekho listings. Actual market or dealer prices may vary based on vehicle condition, trim, location, and market demand.
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_model_intelligence(metrics: dict | None) -> None:
    """Render the Model Intelligence section using actual metrics from model/metrics.json."""
    st.markdown(
        """
<div id="intelligence" class="sd-section-anchor"></div>
<div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>UNDER THE HOOD / 03</div>
<div class="sd-section-title">Model <span>Intelligence.</span></div>
<p class="sd-muted">Transparent evaluation metrics read directly from <code>model/metrics.json</code> — no placeholder or synthetic numbers.</p>
        """,
        unsafe_allow_html=True,
    )

    if not metrics:
        st.info(
            "Model metrics are not available. Ensure `model/metrics.json` is present to display real evaluation scores."
        )
        return

    train_r2 = metric_num(metrics, "train_r2")
    test_r2 = metric_num(metrics, "test_r2")
    mae = metric_num(metrics, "test_mae", "test_mae_log")
    rmse = metric_num(metrics, "test_rmse", "test_rmse_log")
    train_rows = metric_num(metrics, "training_rows")
    test_rows = metric_num(metrics, "testing_rows")

    r2_clamped = 0.0 if test_r2 is None else max(0.0, min(1.0, test_r2))
    dash_offset = 308.0 * (1.0 - r2_clamped)
    train_rows_str = "—" if train_rows is None else f"{int(train_rows):,}"
    test_rows_str = "—" if test_rows is None else f"{int(test_rows):,}"
    total_rows_str = (
        "—"
        if (train_rows is None or test_rows is None)
        else f"{int(train_rows + test_rows):,}"
    )

    st.markdown(
        f"""
<div class="sd-stats-overview">
  <div class="sd-gauge-side">
    <div style="width:100%;display:flex;justify-content:space-between;color:#8f8d96;font-size:9px;font-weight:700;letter-spacing:0.16em">
      <span>ACCURACY GAUGE</span><span>01 / 03</span>
    </div>
    <div class="sd-gauge-wrap">
      <svg viewBox="0 0 240 135" fill="none" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto">
        <defs>
          <linearGradient id="sd-gauge-grad" x1="22" y1="119" x2="218" y2="119" gradientUnits="userSpaceOnUse">
            <stop stop-color="#a80d25"/>
            <stop offset="0.6" stop-color="#ff3b50"/>
            <stop offset="1" stop-color="#4f8cff"/>
          </linearGradient>
        </defs>
        <path d="M22 119 A98 98 0 0 1 218 119" stroke="rgba(255,255,255,0.1)" stroke-width="10" stroke-linecap="round"/>
        <path d="M22 119 A98 98 0 0 1 218 119" stroke="url(#sd-gauge-grad)" stroke-width="10" stroke-linecap="round"
              stroke-dasharray="308" stroke-dashoffset="{dash_offset:.2f}"/>
      </svg>
      <div class="sd-gauge-value">
        <strong data-count-target="{r2_clamped:.3f}" data-count-decimals="3">{fmt_metric(test_r2)}</strong>
        <span>TEST R² SCORE</span>
      </div>
    </div>
    <div style="display:flex;justify-content:space-between;width:82%;color:#777680;font-size:10px;margin-top:4px">
      <span>0.0</span><span>0.5</span><span>1.0</span>
    </div>
    <div class="sd-metric-note" style="text-align:center;margin-top:10px">Explained variance on unseen test data</div>
  </div>

  <div>
    <div style="display:flex;justify-content:space-between;color:#8f8d96;font-size:9px;font-weight:700;letter-spacing:0.16em">
      <span>EVALUATION METRICS</span><span>02 / 03</span>
    </div>
    <div class="sd-metric-grid">
      <div class="sd-metric-card">
        <small>TEST MAE</small>
        <strong data-count-target="{0 if mae is None else mae:.3f}" data-count-decimals="3">{fmt_metric(mae)}</strong>
        <div class="sd-metric-note">Mean absolute error · log1p scale</div>
      </div>
      <div class="sd-metric-card">
        <small>TEST RMSE</small>
        <strong data-count-target="{0 if rmse is None else rmse:.3f}" data-count-decimals="3">{fmt_metric(rmse)}</strong>
        <div class="sd-metric-note">Root mean squared error · log1p scale</div>
      </div>
      <div class="sd-metric-card">
        <small>TRAINING DATASET</small>
        <strong>{train_rows_str}</strong>
        <div class="sd-metric-note">Train rows · {test_rows_str} test ({total_rows_str} total)</div>
      </div>
    </div>
    <div class="sd-metric-note" style="margin-top:16px">
      <span class="sd-live-dot"></span> Metrics loaded from <code>model/metrics.json</code> (80/20 train-test split, random_state=42).
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    if train_r2 is not None or test_r2 is not None:
        train_w = 0.0 if train_r2 is None else max(0.0, min(100.0, train_r2 * 100.0))
        test_w = 0.0 if test_r2 is None else max(0.0, min(100.0, test_r2 * 100.0))
        st.markdown(
            f"""
<div class="sd-panel" style="margin-top:18px">
  <div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>MODEL COMPARISON · 03 / 03</div>
  <h3 style="margin:10px 0 4px;color:#fff">Training vs Testing R²</h3>
  <p class="sd-muted" style="font-size:13px;margin-bottom:18px">A close alignment between training ({fmt_metric(train_r2)}) and testing ({fmt_metric(test_r2)}) indicates strong generalization without overfitting.</p>
  <div style="display:flex;justify-content:space-between;font-size:12px;color:#dcd9e0">
    <span>Training Set ({train_rows_str} records)</span><b>{fmt_metric(train_r2)}</b>
  </div>
  <div class="sd-bar-bg"><div class="sd-bar-fill" style="width:{train_w:.1f}%"></div></div>
  <div style="display:flex;justify-content:space-between;font-size:12px;color:#dcd9e0">
    <span>Testing Set ({test_rows_str} records)</span><b>{fmt_metric(test_r2)}</b>
  </div>
  <div class="sd-bar-bg"><div class="sd-bar-fill" style="width:{test_w:.1f}%"></div></div>
  <div class="sd-metric-note">MAE and RMSE are reported on the <code>log1p(selling_price)</code> target scale.</div>
</div>
            """,
            unsafe_allow_html=True,
        )


def render_about_section() -> None:
    """Render the About the Project section detailing dataset, algorithm, and pipeline."""
    st.markdown(
        """
<div id="about" class="sd-section-anchor"></div>
<div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>PROJECT ARCHITECTURE / 04</div>
<div class="sd-section-title">About the <span>Project.</span></div>
<p class="sd-muted">How SPIDERDRIVE AI transforms raw automotive records into real-time price estimates.</p>

<div class="sd-about-grid">
  <div class="sd-about-card">
    <div class="sd-about-num">01 / PURPOSE</div>
    <h4>Used-Car Valuation</h4>
    <p>Estimates fair resale value from 7 core vehicle attributes: brand, year, kilometers driven, fuel type, seller type, transmission, and ownership history.</p>
  </div>
  <div class="sd-about-card">
    <div class="sd-about-num">02 / DATASET</div>
    <h4>CarDekho Records</h4>
    <p>Trained on the CarDekho used-car dataset (4,340 raw rows deduplicated to 3,577 unique listings; split 80/20 into 2,861 training and 716 test rows).</p>
  </div>
  <div class="sd-about-card">
    <div class="sd-about-num">03 / ALGORITHM</div>
    <h4>Linear Regression</h4>
    <p>Models <code>log1p(selling_price)</code> against <code>log1p(km_driven)</code>, year, and encoded categories, then inverts predictions with <code>expm1</code>.</p>
  </div>
  <div class="sd-about-card">
    <div class="sd-about-num">04 / PIPELINE</div>
    <h4>Scikit-Learn ColumnTransformer</h4>
    <p>Applies median imputation + <code>StandardScaler</code> to numeric features and mode imputation + <code>OneHotEncoder</code> to categorical features.</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render the project footer."""
    st.markdown(
        f"""
<footer class="sd-footer">
  <div>
    <strong style="color:#fff;font-family:'Space Grotesk',sans-serif;letter-spacing:0.06em">SPIDER<span style="color:#ff3b50">DRIVE</span> AI</strong>
    <span style="margin-left:10px">· © {YEAR_NOW} SPIDERDRIVE AI. Built with Python, Streamlit &amp; scikit-learn.</span>
  </div>
  <div class="sd-footer-links">
    <a href="#overview">Overview</a>
    <a href="#estimator">Price Estimator</a>
    <a href="#intelligence">Model Intelligence</a>
    <a href="#about">About</a>
  </div>
</footer>
        """,
        unsafe_allow_html=True,
    )


def inject_interactions_js() -> None:
    """Add lightweight scroll-progress, active nav highlighting, and number counter animations."""
    components.html(
        """
<script>
(function() {
  const doc = window.parent.document;
  const win = window.parent;
  if (!doc || !win) return;

  // Scroll progress bar
  const updateProgress = () => {
    const bar = doc.getElementById("sd-scroll-bar");
    if (!bar) return;
    const root = doc.documentElement;
    const maxScroll = Math.max(1, root.scrollHeight - win.innerHeight);
    const progress = Math.min(1, Math.max(0, win.scrollY / maxScroll));
    bar.style.transform = "scaleX(" + progress + ")";
  };
  win.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  // Animated number counters for metrics and predicted price
  const animateCounter = (el) => {
    if (el.dataset.animated === "1") return;
    const target = parseFloat(el.dataset.countTarget);
    if (!Number.isFinite(target)) return;
    el.dataset.animated = "1";
    const prefix = el.dataset.countPrefix || "";
    const decimals = parseInt(el.dataset.countDecimals || "0", 10);
    const duration = 650;
    const start = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = target * eased;
      el.textContent = prefix + val.toLocaleString("en-US", {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals
      });
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  const counters = doc.querySelectorAll("[data-count-target]");
  if ("IntersectionObserver" in win) {
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          animateCounter(entry.target);
          obs.unobserve(entry.target);
        }
      });
    }, { threshold: 0.2 });
    counters.forEach((el) => obs.observe(el));
  } else {
    counters.forEach(animateCounter);
  }
})();
</script>
        """,
        height=0,
    )


def main() -> None:
    hero_uri = image_data_uri(str(HERO_IMAGE))
    inject_styles(hero_uri)
    render_intro_and_navbar()
    render_hero()

    try:
        model = load_model()
    except Exception as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.info("Make sure `model/model.pkl` is present in the project directory.")
        st.stop()

    known_brands = get_brands(model)
    brands = build_brand_options(known_brands)

    st.markdown(
        """
<div id="estimator" class="sd-section-anchor"></div>
<div class="sd-eyebrow"><span class="sd-eyebrow-line"></span>THE VALUATION ENGINE / 02</div>
<div class="sd-section-title">Put your car in the <span>spotlight.</span></div>
<p class="sd-muted">Share your vehicle's exact details. Our trained model will validate your inputs and calculate an estimated selling price.</p>
        """,
        unsafe_allow_html=True,
    )

    form_col, info_col = st.columns([1.35, 0.85], gap="large")

    with form_col:
        with st.form("car_prediction_form"):
            st.markdown(
                '<div class="sd-eyebrow" style="margin-bottom:4px">● VEHICLE DATA / 01</div>'
                '<h3 style="margin:4px 0 2px;color:#fff">Tell us about your car</h3>'
                '<div style="color:#8f8c96;font-size:12px;margin-bottom:18px">All 7 vehicle fields are required for an accurate estimate.</div>',
                unsafe_allow_html=True,
            )
            col_a, col_b = st.columns(2)
            with col_a:
                brand = st.selectbox("Car brand", brands)
                year = st.number_input(
                    "Manufacturing year",
                    min_value=1990,
                    max_value=YEAR_NOW,
                    value=min(2018, YEAR_NOW),
                    step=1,
                )
                km_driven = st.number_input(
                    "Kilometers driven",
                    min_value=0,
                    max_value=1_000_000,
                    value=45000,
                    step=1000,
                )
                fuel = st.selectbox("Fuel type", FUEL_TYPES)
            with col_b:
                seller_type = st.selectbox("Seller type", SELLER_TYPES)
                transmission = st.selectbox("Transmission", TRANSMISSIONS)
                owner = st.selectbox("Previous owners", OWNERS)
                st.markdown(
                    '<div style="color:#88818b;font-size:11px;padding-top:28px">7 vehicle features · Direct scikit-learn pipeline</div>',
                    unsafe_allow_html=True,
                )

            submitted = st.form_submit_button(
                "Calculate Estimated Price ↗", use_container_width=True
            )

        if submitted:
            errors = validate_car_input(
                brand=brand,
                year=int(year),
                km_driven=int(km_driven),
                fuel=fuel,
                seller_type=seller_type,
                transmission=transmission,
                owner=owner,
            )
            if errors:
                for err in errors:
                    st.error(err)
            else:
                car_payload = {
                    "brand": brand,
                    "year": int(year),
                    "km_driven": int(km_driven),
                    "fuel": fuel,
                    "seller_type": seller_type,
                    "transmission": transmission,
                    "owner": owner,
                }
                try:
                    with st.spinner("Reading vehicle signals and calculating your estimate..."):
                        st.session_state["prediction"] = predict_car_price(
                            model, car_payload, known_brands
                        )
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.caption(
                        "Check that `model/model.pkl` and the installed `scikit-learn` version are compatible."
                    )

        if "prediction" in st.session_state:
            render_prediction_result(st.session_state["prediction"])

    with info_col:
        render_engine_info_card()

    metrics = read_metrics()
    render_model_intelligence(metrics)
    render_about_section()
    render_footer()
    inject_interactions_js()


if __name__ == "__main__":
    main()
