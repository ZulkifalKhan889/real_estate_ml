"""
SECTION 8: DEPLOYMENT — Streamlit Web App
Real Estate Price Category Predictor (Pakistan)
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
import os
import sys

# ── Page config ──────────────────────────────────────────
st.set_page_config(
    page_title="Pakistan Property Price Checker",
    page_icon="🏠",
    layout="centered"
)

# ── Load model & preprocessing objects ──────────────────
@st.cache_resource
def load_artifacts():
    base = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base, "models")

    model  = joblib.load(os.path.join(model_dir, "final_model.pkl"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))

    with open(os.path.join(model_dir, "preprocessing_meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    return model, scaler, meta

def city_tier_label(tier):
    return {1: "Tier-1 major", 2: "Tier-2 mid-size", 3: "Tier-3 smaller"}.get(tier, "")

try:
    model, scaler, meta = load_artifacts()
    FEATURES = meta["consensus_features"]
    CITY_FREQ = meta["city_freq"]
except Exception as e:
    st.error(f"⚠️ Could not load model files: {e}\nMake sure you ran all pipeline scripts first.")
    st.stop()

# city_tier lookup
CITY_TIER = {
    "Karachi": 1, "Lahore": 1, "Islamabad": 1,
    "Rawalpindi": 2, "Faisalabad": 2, "Peshawar": 2,
    "Multan": 2, "Hyderabad": 3, "Gujranwala": 3,
    "Quetta": 3, "Sialkot": 3
}

# ── UI ────────────────────────────────────────────────────
st.title("🏠 Pakistan Property Price Checker")
st.markdown(
    "**Is this listing fairly priced or overpriced?**  \n"
    "Enter property details below to get an instant ML-powered verdict."
)
st.divider()

# ── Input form ────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    city = st.selectbox("City", sorted(CITY_TIER.keys()))
    property_type = st.selectbox(
        "Property Type",
        ["House", "Apartment", "Upper Portion", "Lower Portion", "Flat", "Plot"]
    )
    bedrooms  = st.slider("Bedrooms",  1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1, 8,  2)

with col2:
    area_sqft   = st.number_input("Area (sq ft)", min_value=200, max_value=20000,
                                   value=1200, step=50)
    price_pkr   = st.number_input("Listed Price (PKR)", min_value=100000,
                                   max_value=500000000, value=8000000, step=100000)
    days_listed = st.slider("Days Listed", 1, 365, 30)
    floors      = st.selectbox("Floors", [1, 2, 3, 4], index=0)

st.divider()

# ── Input validation ─────────────────────────────────────
errors = []
if bathrooms > bedrooms + 2:
    errors.append("⚠️ Bathrooms seem too high relative to bedrooms.")
if area_sqft < 300 and bedrooms > 4:
    errors.append("⚠️ Too many bedrooms for such a small area.")
if price_pkr < 500000:
    errors.append("⚠️ Price seems unusually low (under 5 Lakh PKR).")
if price_pkr > 200000000:
    errors.append("⚠️ Price over 20 Crore PKR — double check the value.")

for err in errors:
    st.warning(err)

# ── Predict ──────────────────────────────────────────────
if st.button("🔍 Check Price Category", use_container_width=True, type="primary"):
    if errors:
        st.error("Please fix the warnings above before predicting.")
    else:
        # --- feature engineering (mirrors 3_preprocessing.py) ---
        price_per_sqft   = price_pkr / max(area_sqft, 1)
        log_price_pkr    = np.log1p(price_pkr)
        log_price_per_sqft = np.log1p(price_per_sqft)
        city_tier        = CITY_TIER.get(city, 2)
        city_freq        = CITY_FREQ.get(city, 0.05)
        price_per_bed    = price_pkr / max(bedrooms, 1)
        tier_ppsf_interaction = city_tier * log_price_per_sqft

        # build feature vector in the same order as FEATURES list
        feat_map = {
            "log_price_pkr":          log_price_pkr,
            "log_area_sqft":          np.log1p(area_sqft),
            "bedrooms":               bedrooms,
            "bathrooms":              bathrooms,
            "log_price_per_sqft":     log_price_per_sqft,
            "floors":                 floors,
            "garage":                 1 if property_type == "House" else 0,
            "days_listed":            days_listed,
            "city_tier":              city_tier,
            "property_type_enc":      ["House","Apartment","Upper Portion",
                                       "Lower Portion","Flat","Plot"].index(property_type),
            "city_freq":              city_freq,
            "source_enc":             1,
            "beds_to_baths":          bedrooms / max(bathrooms, 0.5),
            "price_per_bed":          price_per_bed,
            "luxury_score":           int(area_sqft > 2000) + int(bedrooms >= 5) + int(floors >= 2),
            "freshness_score":        1 / (days_listed + 1),
            "area_category":          0 if area_sqft < 800 else (1 if area_sqft < 1800 else 2),
            "tier_ppsf_interaction":  tier_ppsf_interaction,
            "long_listed":            int(days_listed > 90),
        }

        row = np.array([[feat_map.get(f, 0) for f in FEATURES]])

        # scale
        row_sc = scaler.transform(row)

        # predict
        pred      = model.predict(row_sc)[0]
        prob      = model.predict_proba(row_sc)[0]
        confidence = prob[pred] * 100

        # ── Display result ───────────────────────────────
        st.divider()
        if pred == 1:
            st.error(
                f"## 🚨 OVERPRICED\n"
                f"**Confidence: {confidence:.1f}%**\n\n"
                f"This listing appears to be priced significantly above the fair market "
                f"value for **{city}** ({city_tier_label(city_tier)} city). "
                f"Consider negotiating or looking for alternatives."
            )
        else:
            st.success(
                f"## ✅ FAIRLY PRICED\n"
                f"**Confidence: {confidence:.1f}%**\n\n"
                f"This listing is within the expected price range for **{city}**. "
                f"The price per sq ft aligns with market benchmarks."
            )

        # probability bar
        st.markdown("**Prediction Probability:**")
        col_a, col_b = st.columns(2)
        col_a.metric("Fairly Priced (0)", f"{prob[0]*100:.1f}%")
        col_b.metric("Overpriced (1)",    f"{prob[1]*100:.1f}%")
        st.progress(float(prob[1]))

        # summary table
        st.markdown("**Input Summary:**")
        st.table(pd.DataFrame({
            "Feature": ["City", "Type", "Area (sqft)", "Price (PKR)",
                        "Beds", "Baths", "Price/sqft", "Days Listed"],
            "Value": [city, property_type, f"{area_sqft:,}", f"₨ {price_pkr:,}",
                      bedrooms, bathrooms, f"₨ {price_per_sqft:,.0f}", days_listed]
        }))


# ── Footer ────────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Random Forest (tuned) | CV AUC: 0.997 | "
    "Data: Scraped from Zameen.com + OLX.com.pk | "
    "ML Pipeline Project — Real Estate Price Classifier"
)
