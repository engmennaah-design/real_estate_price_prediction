"""Luxury Real Estate AI Web Application (Function-Based, No OOP)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bonus import explain_single_record_shap
from src.config import (
    DATA_SAMPLES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROPERTY_TYPE_LABELS,
    RESULTS_DIR,
)
from src.data_loader import prepare_inference_features
from src.models import compute_classification_metrics

st.set_page_config(
    page_title="PropValuate AI · Melbourne Real Estate",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SEGMENT_NAMES = {
    0: "Suburban Family Estates",
    1: "Inner-City Compact Units",
    2: "Mid-Ring Urban Homes",
}

SEGMENT_DESCRIPTIONS = {
    0: "Spacious houses (~3.8 rooms, ~632 m² land) in outer/bayside rings (~16 km from CBD).",
    1: "Compact city apartments (~1.9 rooms, ~71 m² floor area) right near Melbourne CBD (~6 km).",
    2: "Balanced urban homes (~2.7 rooms, ~385 m² land) across inner-to-middle suburbs (~9 km).",
}

PRESET_EXAMPLES = {
    "family_house": {
        "label": "🏡 Richmond Family House",
        "Suburb": "Richmond",
        "Type": "h",
        "Rooms": 3,
        "Distance": 4.5,
        "Bedroom2": "3",
        "Bathroom": "2",
        "Car": "1",
        "Landsize": "420",
        "BuildingArea": "165",
        "YearBuilt": "1995",
        "Regionname": "Northern Metropolitan",
        "CouncilArea": "Yarra City Council",
        "SellerG": "Jellis",
        "Postcode": "3121",
        "Propertycount": "14949",
        "Lattitude": "-37.818",
        "Longtitude": "144.998",
    },
    "city_apartment": {
        "label": "🏢 Melbourne CBD Unit",
        "Suburb": "Melbourne",
        "Type": "u",
        "Rooms": 2,
        "Distance": 1.8,
        "Bedroom2": "2",
        "Bathroom": "1",
        "Car": "1",
        "Landsize": "0",
        "BuildingArea": "68",
        "YearBuilt": "2014",
        "Regionname": "Northern Metropolitan",
        "CouncilArea": "Melbourne City Council",
        "SellerG": "Nelson",
        "Postcode": "3000",
        "Propertycount": "17496",
        "Lattitude": "-37.810",
        "Longtitude": "144.962",
    },
    "luxury_estate": {
        "label": "🏰 Brighton Luxury Villa",
        "Suburb": "Brighton",
        "Type": "h",
        "Rooms": 5,
        "Distance": 11.2,
        "Bedroom2": "5",
        "Bathroom": "3",
        "Car": "2",
        "Landsize": "780",
        "BuildingArea": "340",
        "YearBuilt": "2012",
        "Regionname": "Southern Metropolitan",
        "CouncilArea": "Bayside City Council",
        "SellerG": "Marshall",
        "Postcode": "3186",
        "Propertycount": "10579",
        "Lattitude": "-37.906",
        "Longtitude": "145.002",
    },
}

PLOT_TAKEAWAYS = {
    "1. Price Trend Over Time (Line)": (
        "eda_01_line_price_trend",
        "Houses trade at nearly double the median price of apartments, climbing through 2016–2017 before softening slightly in early 2018.",
    ),
    "2. Sales Volume by Region (Area)": (
        "eda_02_area_volume_region",
        "Southern and Northern Metropolitan corridors drive the highest transaction volume with strong seasonal peaks.",
    ),
    "3. Sale Price Distribution (Histogram)": (
        "eda_03_hist_price_dist",
        "Most homes cluster between $500k and $1.3M; properties above the $1.25M dashed cutoff form the Premium market tier (27.3%).",
    ),
    "4. Median Price by Region (Bar)": (
        "eda_04_bar_region_price",
        "Southern and Eastern Metropolitan regions lead in both median sale value and concentration of Premium homes.",
    ),
    "5. Property Types Mix (Pie)": (
        "eda_05_pie_type_share",
        "Roughly 68% of listings are standalone houses, 22% are apartments/units, and 10% are townhouses.",
    ),
    "6. Price by Number of Rooms (Box)": (
        "eda_06_box_price_rooms",
        "Additional rooms add substantial value, with a much steeper price jump for standalone houses than apartments.",
    ),
    "7. Distance from City vs Price (Scatter)": (
        "eda_07_scatter_dist_price",
        "Proximity to Melbourne CBD (0–10 km) commands a sharp location premium over outer-ring suburbs (20+ km).",
    ),
    "8. Suburb Market Map (Bubble)": (
        "eda_08_bubble_suburb_market",
        "Each bubble represents a suburb (size = sales volume): affluent inner suburbs top-left, high-liquidity affordable hubs bottom-right.",
    ),
    "9. Feature Correlations (Heatmap)": (
        "eda_09_corr_heatmap",
        "Rooms, BuildingArea, and Bathrooms correlate positively with Price, while Distance from CBD correlates negatively.",
    ),
}


def inject_luxury_css() -> None:
    """Apply clean SaaS fintech typography, glassmorphism header, and polished card UI."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
        }
        #MainMenu, footer {visibility: hidden;}
        .stDeployButton {display: none;}

        .main .block-container {
            padding-top: 1.2rem;
            padding-bottom: 3rem;
            max-width: 1240px;
        }

        /* Top Brand Strip */
        .top-brand-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 0.85rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }
        .brand-title {
            font-size: 1.25rem;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.02em;
        }
        .brand-pill {
            background: linear-gradient(135deg, #0f766e, #0ea5e9);
            color: #ffffff;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }

        /* Luxury Hero Banner */
        .hero-panel {
            background: radial-gradient(circle at top right, rgba(20, 184, 166, 0.28), transparent 42%),
                        linear-gradient(135deg, #0b1120 0%, #172554 52%, #0f4c5c 100%);
            color: #ffffff;
            border-radius: 22px;
            padding: 2.2rem 2.4rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.16);
        }
        .hero-kicker {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #99f6e4;
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.8rem;
        }
        .hero-panel h1 {
            color: #ffffff;
            font-size: 2.15rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.65rem 0;
            letter-spacing: -0.02em;
        }
        .hero-panel p {
            color: #cbd5e1;
            font-size: 1.02rem;
            line-height: 1.6;
            max-width: 780px;
            margin: 0;
        }

        /* Custom KPI Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            border-top: 4px solid #0f766e;
        }
        .kpi-card.blue { border-top-color: #2563eb; }
        .kpi-card.amber { border-top-color: #d97706; }
        .kpi-card.violet { border-top-color: #7c3aed; }
        .kpi-label {
            color: #64748b;
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-value {
            color: #0f172a;
            font-size: 1.75rem;
            font-weight: 800;
            margin: 0.25rem 0 0.15rem 0;
        }
        .kpi-sub {
            color: #0f766e;
            font-size: 0.82rem;
            font-weight: 600;
        }

        /* Feature Showcase Cards */
        .feature-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 16px;
            padding: 1.35rem 1.4rem;
            height: 100%;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }
        .feature-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: #ecfdf5;
            color: #0f766e;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            margin-bottom: 0.8rem;
        }
        .feature-card h4 {
            margin: 0 0 0.4rem 0;
            color: #0f172a;
            font-size: 1.05rem;
            font-weight: 700;
        }
        .feature-card p {
            margin: 0;
            color: #475569;
            font-size: 0.91rem;
            line-height: 1.55;
        }

        /* Valuation Output Card */
        .valuation-card {
            background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid #cbd5e1;
            border-radius: 18px;
            padding: 1.5rem 1.6rem;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.07);
            margin-bottom: 1.2rem;
        }
        .price-big {
            font-size: 2.35rem;
            font-weight: 800;
            color: #0f172a;
            letter-spacing: -0.03em;
            line-height: 1.1;
        }
        .tier-pill-prem {
            display: inline-block;
            background: linear-gradient(135deg, #fef3c7, #fde68a);
            color: #92400e;
            border: 1px solid #f59e0b;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.86rem;
        }
        .tier-pill-std {
            display: inline-block;
            background: #e0f2fe;
            color: #075985;
            border: 1px solid #38bdf8;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.86rem;
        }
        .segment-box {
            background: #f1f5f9;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-top: 1rem;
        }

        /* Arabic Helper Pill */
        .ar-guide {
            background: #fffbeb;
            border: 1px solid #fde68a;
            border-right: 5px solid #d97706;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin: 0.5rem 0 1.2rem 0;
            direction: rtl;
            text-align: right;
            color: #78350f;
            font-family: 'Cairo', sans-serif;
            font-size: 0.95rem;
            line-height: 1.65;
        }

        /* Rounded Buttons & Tabs */
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            font-weight: 600;
            transition: all 0.15s ease;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: #ffffff;
            padding: 0.45rem;
            border-radius: 14px;
            border: 1px solid #e2e8f0;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.45rem 1rem;
            font-weight: 600;
        }
        @media (max-width: 900px) {
            .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_arabic_hint(text: str, enabled: bool) -> None:
    if enabled:
        st.markdown(f"<div class='ar-guide'>💡 <strong>دليل سريع:</strong> {text}</div>", unsafe_allow_html=True)


@st.cache_resource
def load_saved_models():
    with open(MODELS_DIR / "model_registry.json", "r", encoding="utf-8") as file:
        model_registry = json.load(file)

    regression_models = {
        model_name: joblib.load(PROJECT_ROOT / rel_path)
        for model_name, rel_path in model_registry["model_paths"]["regression"].items()
    }
    classification_models = {
        model_name: joblib.load(PROJECT_ROOT / rel_path)
        for model_name, rel_path in model_registry["model_paths"]["classification"].items()
    }
    kmeans_pipeline = joblib.load(PROJECT_ROOT / model_registry["model_paths"]["clustering"]["K-Means++"])
    evaluation_bundle = joblib.load(MODELS_DIR / "app_eval_bundle.joblib")
    return model_registry, regression_models, classification_models, kmeans_pipeline, evaluation_bundle


@st.cache_data
def load_saved_results():
    with open(RESULTS_DIR / "cleaning_log.json", "r", encoding="utf-8") as file:
        cleaning_log = json.load(file)
    with open(RESULTS_DIR / "eda_summary.json", "r", encoding="utf-8") as file:
        eda_summary = json.load(file)
    with open(RESULTS_DIR / "tuning_and_clustering_summary.json", "r", encoding="utf-8") as file:
        tuning_summary = json.load(file)

    return {
        "cleaning_log": cleaning_log,
        "eda_summary": eda_summary,
        "tuning_summary": tuning_summary,
        "raw_missing": pd.read_csv(RESULTS_DIR / "raw_missing_audit.csv"),
        "price_method": pd.read_csv(RESULTS_DIR / "price_missing_by_method.csv"),
        "regression_comparison": pd.read_csv(RESULTS_DIR / "regression_model_comparison.csv"),
        "classification_comparison": pd.read_csv(RESULTS_DIR / "classification_model_comparison.csv"),
        "clustering_comparison": pd.read_csv(RESULTS_DIR / "clustering_comparison.csv"),
        "cluster_profiles": pd.read_csv(RESULTS_DIR / "cluster_profiles.csv"),
        "experiments": pd.read_csv(RESULTS_DIR / "experiments_e01_to_e09.csv"),
        "robustness": pd.read_csv(RESULTS_DIR / "bonus_robustness.csv"),
    }


def load_plotly_figure(figure_stem: str) -> go.Figure | None:
    json_path = FIGURES_DIR / f"{figure_stem}.json"
    if json_path.exists():
        return pio.read_json(str(json_path))
    return None


def render_home_tab(model_registry: dict, saved_results: dict, show_ar: bool) -> None:
    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-kicker">BENHA UNIVERSITY · FCAI · DATA SCIENCE (TEAM 2)</div>
            <h1>Smart Property Valuation & Market Intelligence</h1>
            <p>Predict accurate pre-listing prices across Melbourne, detect Premium ($1.25M+ AUD) listings,
            and uncover natural market segments — powered by leak-free scikit-learn pipelines and SHAP explainability.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    show_arabic_hint(
        "أهلاً بيكي في الواجهة الجديدة! هنا تقدري تبدأي مباشرة من التبويبات اللي فوق: "
        "(Predict Property) لتقييم أي عقار وشرح أسباب السعر، "
        "(Batch CSV) لرفع ملف عقارات مرة واحدة، "
        "(Market Insights) لاستعراض الرسومات الـ 8، و(Models & Bonus) لمقارنة الموديلات وتجارب E01–E09.",
        show_ar,
    )

    raw_rows = saved_results["cleaning_log"]["raw_rows"]
    clean_rows = saved_results["cleaning_log"]["labeled_rows"]
    best_r2 = model_registry["selected_models"]["regression"]["Test_R2"] * 100
    best_auc = model_registry["selected_models"]["classification"]["Test_ROC_AUC"] * 100

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Raw Property Records</div>
                <div class="kpi-value">{raw_rows:,}</div>
                <div class="kpi-sub">21 raw features audited</div>
            </div>
            <div class="kpi-card blue">
                <div class="kpi-label">Clean Labeled Sales</div>
                <div class="kpi-value">{clean_rows:,}</div>
                <div class="kpi-sub">Zero post-auction leakage</div>
            </div>
            <div class="kpi-card amber">
                <div class="kpi-label">Price Accuracy (R²)</div>
                <div class="kpi-value">{best_r2:.1f}%</div>
                <div class="kpi-sub">Log-Target Linear Reg</div>
            </div>
            <div class="kpi-card violet">
                <div class="kpi-label">Tier Classifier (AUC)</div>
                <div class="kpi-value">{best_auc:.1f}%</div>
                <div class="kpi-sub">Tuned Logistic Regression</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">💎</div>
                <h4>Instant Property Appraisal</h4>
                <p>Use one-click property presets or enter custom specs to get predicted price,
                Premium probability, market segment, and a live SHAP price breakdown chart.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📂</div>
                <h4>Resilient Batch CSV Scoring</h4>
                <p>Upload any CSV — even with reordered columns, missing attributes, or unseen suburbs.
                Valid properties are scored and invalid rows are flagged clearly.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🧪</div>
                <h4>Full Experimental Rigor</h4>
                <p>Includes all 6 algorithms, controlled ablations E01–E09, K-Means++ vs Hierarchical clustering,
                plus SHAP XAI, Robustness Stress Tests, and Dynamic Threshold tuning.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_predict_tab(
    active_reg_model,
    active_cls_model,
    shap_tree_model,
    kmeans_pipeline,
    selected_reg_name: str,
    selected_cls_name: str,
    decision_threshold: float,
    evaluation_bundle: dict,
    saved_results: dict,
    show_ar: bool,
) -> None:
    show_arabic_hint(
        "اختاري مثال جاهز من الأزرار التلاتة (أو عدّلي البيانات)، وبعدين اضغطي (Estimate Value). هيظهرلك كارت النتيجة على اليمين مع رسم يوضح إيه اللي رفع السعر وإيه اللي نزله.",
        show_ar,
    )

    if "preset" not in st.session_state:
        st.session_state["preset"] = PRESET_EXAMPLES["family_house"]

    st.markdown("**Quick Presets (One-Click Demo):**")
    b1, b2, b3 = st.columns(3)
    if b1.button(PRESET_EXAMPLES["family_house"]["label"], width="stretch"):
        st.session_state["preset"] = PRESET_EXAMPLES["family_house"]
    if b2.button(PRESET_EXAMPLES["city_apartment"]["label"], width="stretch"):
        st.session_state["preset"] = PRESET_EXAMPLES["city_apartment"]
    if b3.button(PRESET_EXAMPLES["luxury_estate"]["label"], width="stretch"):
        st.session_state["preset"] = PRESET_EXAMPLES["luxury_estate"]

    preset = st.session_state["preset"]
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        with st.form("luxury_predict_form"):
            st.subheader("🏡 Property Specifications")
            f1, f2 = st.columns(2)
            with f1:
                suburb = st.text_input("Suburb", value=preset["Suburb"])
                property_type = st.selectbox(
                    "Dwelling Type",
                    ["h", "u", "t"],
                    index=["h", "u", "t"].index(preset["Type"]),
                    format_func=lambda code: PROPERTY_TYPE_LABELS[code],
                )
                rooms = st.number_input("Rooms", min_value=-5, max_value=30, value=int(preset["Rooms"]), step=1)
            with f2:
                distance_km = st.number_input("Distance to CBD (km)", min_value=-10.0, max_value=120.0, value=float(preset["Distance"]), step=0.5)
                landsize = st.text_input("Land Size (m²)", value=preset["Landsize"])
                building_area = st.text_input("Building Area (m²)", value=preset["BuildingArea"])

            with st.expander("Additional Optional Attributes"):
                o1, o2 = st.columns(2)
                with o1:
                    bedroom2 = st.text_input("Bedrooms", value=preset["Bedroom2"])
                    bathroom = st.text_input("Bathrooms", value=preset["Bathroom"])
                    car_spaces = st.text_input("Car Spaces", value=preset["Car"])
                    year_built = st.text_input("Year Built", value=preset["YearBuilt"])
                    postcode = st.text_input("Postcode", value=preset["Postcode"])
                with o2:
                    region_options = ["(Missing / Unknown)"] + evaluation_bundle["region_options"]
                    reg_idx = region_options.index(preset["Regionname"]) if preset["Regionname"] in region_options else 0
                    region = st.selectbox("Region", region_options, index=reg_idx)
                    council_area = st.text_input("Council Area", value=preset["CouncilArea"])
                    seller_agency = st.text_input("Agency (SellerG)", value=preset["SellerG"])
                    property_count = st.text_input("Suburb Property Count", value=preset["Propertycount"])
                    latitude = st.text_input("Latitude", value=preset["Lattitude"])
                    longitude = st.text_input("Longitude", value=preset["Longtitude"])
                sale_year = st.selectbox("Appraisal Year", [2016, 2017, 2018], index=2)
                sale_month = st.slider("Appraisal Month", 1, 12, 3)

            submitted = st.form_submit_button("✨ Estimate Value & Segment", type="primary", width="stretch")

    user_record_df = pd.DataFrame([{
        "Suburb": suburb if suburb.strip() else np.nan,
        "Type": property_type,
        "Rooms": rooms,
        "Bedroom2": bedroom2 if bedroom2.strip() else np.nan,
        "Bathroom": bathroom if bathroom.strip() else np.nan,
        "Car": car_spaces if car_spaces.strip() else np.nan,
        "Distance": distance_km,
        "Landsize": landsize if landsize.strip() else np.nan,
        "BuildingArea": building_area if building_area.strip() else np.nan,
        "YearBuilt": year_built if year_built.strip() else np.nan,
        "Postcode": postcode if postcode.strip() else np.nan,
        "Propertycount": property_count if property_count.strip() else np.nan,
        "Regionname": np.nan if region == "(Missing / Unknown)" else region,
        "CouncilArea": council_area if council_area.strip() else np.nan,
        "SellerG": seller_agency if seller_agency.strip() else np.nan,
        "Lattitude": latitude if latitude.strip() else np.nan,
        "Longtitude": longitude if longitude.strip() else np.nan,
        "SaleYear": sale_year,
        "SaleMonth": sale_month,
        "SaleQuarter": (sale_month - 1) // 3 + 1,
    }])

    with right_col:
        valid_df, validation_report, schema_warnings = prepare_inference_features(user_record_df)
        if not validation_report.loc[0, "is_valid"]:
            st.error(f"⚠️ Validation Error: {validation_report.loc[0, 'errors']}")
            return

        for warning_text in schema_warnings:
            st.warning(warning_text)

        predicted_price = float(active_reg_model.predict(valid_df)[0])
        premium_probability = float(active_cls_model.predict_proba(valid_df)[0, 1])
        is_premium = premium_probability >= decision_threshold
        segment_id = int(kmeans_pipeline.predict(valid_df)[0])

        pill_html = (
            "<span class='tier-pill-prem'>⭐ Premium Tier ($1.25M+ AUD)</span>"
            if is_premium
            else "<span class='tier-pill-std'>🏠 Standard Tier (<$1.25M AUD)</span>"
        )

        st.markdown(
            f"""
            <div class="valuation-card">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:12px;">
                    <div>
                        <div style="color:#64748b; font-size:0.85rem; font-weight:600; text-transform:uppercase;">Estimated Pre-Listing Value</div>
                        <div class="price-big">${predicted_price:,.0f} <span style="font-size:1.1rem; color:#64748b;">AUD</span></div>
                    </div>
                    <div style="text-align:right;">
                        {pill_html}
                        <div style="color:#475569; font-size:0.85rem; margin-top:0.4rem;">
                            Premium Prob: <strong>{premium_probability*100:.1f}%</strong> (cutoff {decision_threshold*100:.0f}%)
                        </div>
                    </div>
                </div>
                <div class="segment-box">
                    <div style="font-weight:700; color:#0f172a; font-size:0.95rem;">📌 {SEGMENT_NAMES.get(segment_id, f'Segment {segment_id}')}</div>
                    <div style="color:#475569; font-size:0.86rem; margin-top:0.2rem;">{SEGMENT_DESCRIPTIONS.get(segment_id, '')}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        base_price_aud, shap_contributions_df = explain_single_record_shap(shap_tree_model, valid_df, top_n=8)
        shap_plot_df = shap_contributions_df.iloc[::-1].copy()
        shap_plot_df["Direction"] = np.where(shap_plot_df["Contribution_AUD"] > 0, "Pushes Price Up", "Pulls Price Down")
        st.markdown(f"**Why This Price?** *(SHAP Impact vs. `${base_price_aud:,.0f}` Market Baseline)*")
        shap_fig = px.bar(
            shap_plot_df,
            x="Contribution_AUD",
            y="Feature",
            color="Direction",
            orientation="h",
            color_discrete_map={"Pushes Price Up": "#0f766e", "Pulls Price Down": "#e11d48"},
            labels={"Contribution_AUD": "AUD Impact", "Feature": ""},
        )
        shap_fig.update_layout(
            template="plotly_white",
            height=320,
            margin=dict(l=10, r=10, t=36, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            legend_title_text="",
        )
        st.plotly_chart(shap_fig, width="stretch")

        if submitted:
            st.caption(f"Scored with `{selected_reg_name}` & `{selected_cls_name}`.")


def render_batch_tab(
    active_reg_model,
    active_cls_model,
    kmeans_pipeline,
    decision_threshold: float,
    show_ar: bool,
) -> None:
    show_arabic_hint(
        "ارفعي ملف CSV فيه عدة عقارات أو اضغطي على زر (Edge-Case Test) لتجربة قدرة النظام على رفض الصفوف غير الصالحة والتعامل مع الأعمدة المترتبة غلط والقيم المفقودة.",
        show_ar,
    )

    c1, c2 = st.columns(2)
    if c1.button("📄 Load Clean Sample (15 Properties)", width="stretch"):
        st.session_state["batch_df"] = pd.read_csv(DATA_SAMPLES_DIR / "sample_clean_properties.csv")
    if c2.button("🧪 Load Edge-Case Test CSV (Missing, Unknown, Reordered & Invalid)", width="stretch"):
        st.session_state["batch_df"] = pd.read_csv(DATA_SAMPLES_DIR / "sample_live_test_edge_cases.csv")

    uploaded_csv = st.file_uploader("Upload CSV File", type=["csv"])
    if uploaded_csv is not None:
        st.session_state["batch_df"] = pd.read_csv(uploaded_csv)

    if "batch_df" not in st.session_state:
        st.info("Select a sample CSV button above or upload your own file.")
        return

    raw_batch_df = st.session_state["batch_df"]
    valid_df, validation_report, schema_warnings = prepare_inference_features(raw_batch_df)

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Rows", len(raw_batch_df))
    k2.metric("Valid Rows Scored", int(validation_report["is_valid"].sum()))
    k3.metric("Invalid Rows Rejected", int((~validation_report["is_valid"]).sum()))

    for warning_text in schema_warnings:
        st.warning(warning_text)

    invalid_rows_df = validation_report[~validation_report["is_valid"]]
    if len(invalid_rows_df) > 0:
        st.error(f"Excluded {len(invalid_rows_df)} invalid row(s):")
        st.dataframe(invalid_rows_df, width="stretch", hide_index=True)

    if len(valid_df) > 0:
        predicted_prices = active_reg_model.predict(valid_df)
        predicted_probs = active_cls_model.predict_proba(valid_df)[:, 1]
        predicted_tiers = np.where(predicted_probs >= decision_threshold, "Premium ($1.25M+)", "Standard (<$1.25M)")
        predicted_clusters = kmeans_pipeline.predict(valid_df)

        out_df = raw_batch_df.iloc[valid_df.index].copy()
        out_df.insert(0, "Predicted_Price_AUD", np.round(predicted_prices, 0))
        out_df.insert(1, "Predicted_Tier", predicted_tiers)
        out_df.insert(2, "Premium_Prob_Pct", np.round(predicted_probs * 100, 1))
        out_df.insert(3, "Market_Segment", [SEGMENT_NAMES.get(int(c), str(c)) for c in predicted_clusters])

        st.dataframe(out_df, width="stretch")
        st.download_button(
            "⬇️ Download Scored CSV",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="real_estate_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def render_eda_tab(saved_results: dict, show_ar: bool) -> None:
    show_arabic_hint(
        "اختاري أي رسمة من الـ 8 أنواع المطلوبة في المشروع لمشاهدة التحليل التفاعلي وملخص النتيجة فوقها.",
        show_ar,
    )

    sub1, sub2, sub3 = st.tabs(["Interactive Market Charts (8 Types)", "12 Analytical Q&As & Insights", "Data Cleaning Audit"])

    with sub1:
        chosen_label = st.selectbox("Select Visualization", list(PLOT_TAKEAWAYS.keys()))
        figure_stem, takeaway_text = PLOT_TAKEAWAYS[chosen_label]
        st.info(f"**Insight:** {takeaway_text}")
        fig = load_plotly_figure(figure_stem)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        else:
            st.image(str(FIGURES_DIR / f"{figure_stem}.png"))

        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "eda_03_hist_price_dist.png"), caption="Before vs After Log Transform")
        c2.image(str(FIGURES_DIR / "eda_06_box_price_rooms.png"), caption="Before vs After 1.5x IQR Capping")

    with sub2:
        for insight_text in saved_results["eda_summary"]["insights"]:
            st.success(insight_text)
        for qa_item in saved_results["eda_summary"]["questions_answers"]:
            with st.expander(f"{qa_item['id']}: {qa_item['question']}"):
                st.write(qa_item["answer"])

    with sub3:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Missing Values Audit")
            st.dataframe(saved_results["raw_missing"], width="stretch", hide_index=True)
        with c2:
            st.subheader("Price Missingness by Sale Method")
            st.dataframe(saved_results["price_method"], width="stretch", hide_index=True)


def render_models_bonus_tab(
    model_registry: dict,
    saved_results: dict,
    evaluation_bundle: dict,
    selected_cls_name: str,
    decision_threshold: float,
    show_ar: bool,
) -> None:
    show_arabic_hint(
        "هنا مقارنة أداء الـ 6 خوارزميات، وتجارب E01–E09، والشرائح العقارية الـ 3، بالإضافة لميزات البونص الأربعة.",
        show_ar,
    )

    m1, m2, m3, m4 = st.tabs(["Model Leaderboard", "Market Segments", "Experiments E01–E09", "Bonus Suite"])

    with m1:
        reg_display = saved_results["regression_comparison"][["Model", "CV_RMSE", "Test_RMSE", "Test_MAE", "Test_R2", "Train_Time_s"]].copy()
        for col in ["CV_RMSE", "Test_RMSE", "Test_MAE"]:
            reg_display[col] = reg_display[col].map(lambda v: f"${v:,.0f}")
        reg_display["Test_R2"] = reg_display["Test_R2"].round(4)
        st.subheader("Regression Leaderboard")
        st.dataframe(reg_display, width="stretch", hide_index=True)

        cls_display = saved_results["classification_comparison"][["Model", "CV_ROC_AUC", "Test_ROC_AUC", "Test_F1", "Test_Accuracy", "Train_Time_s"]].copy()
        for col in ["CV_ROC_AUC", "Test_ROC_AUC", "Test_F1", "Test_Accuracy"]:
            cls_display[col] = cls_display[col].round(4)
        st.subheader("Classification Leaderboard")
        st.dataframe(cls_display, width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.image(str(FIGURES_DIR / "model_regression_diagnostics.png"))
        d2.image(str(FIGURES_DIR / "model_classification_diagnostics.png"))

    with m2:
        profiles_df = saved_results["cluster_profiles"].copy()
        profiles_df["Segment Name"] = profiles_df["Cluster"].map(SEGMENT_NAMES)
        st.dataframe(
            profiles_df[["Segment Name", "Count", "Share_Pct", "Mean_Rooms", "Mean_Distance_km", "Median_Landsize", "PostHoc_Median_Price"]],
            width="stretch",
            hide_index=True,
        )
        cfig = load_plotly_figure("model_clusters_pca2d")
        if cfig is not None:
            st.plotly_chart(cfig, width="stretch")
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "model_kmeans_elbow_silhouette.png"))
        c2.image(str(FIGURES_DIR / "model_hierarchical_dendrogram.png"))

    with m3:
        selected_exps = st.multiselect(
            "Filter Experiments",
            saved_results["experiments"]["Experiment"].unique().tolist(),
            default=saved_results["experiments"]["Experiment"].unique().tolist(),
        )
        st.dataframe(
            saved_results["experiments"][saved_results["experiments"]["Experiment"].isin(selected_exps)],
            width="stretch",
            hide_index=True,
        )
        e1, e2 = st.columns(2)
        e1.image(str(FIGURES_DIR / "model_dt_overfitting.png"))
        e2.image(str(FIGURES_DIR / "model_adaboost_sensitivity.png"))

    with m4:
        b1, b2, b3 = st.tabs(["Dynamic Threshold", "Robustness Stress Test", "SHAP & Registry"])
        with b1:
            probs = evaluation_bundle["cls_probs"][selected_cls_name]
            y_true = evaluation_bundle["y_test_cls"]
            tau = st.slider("Decision Cutoff (τ)", 0.05, 0.95, float(decision_threshold), 0.01)
            tm = compute_classification_metrics(y_true, probs, threshold=tau)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision", f"{tm['Precision']*100:.1f}%")
            c2.metric("Recall", f"{tm['Recall']*100:.1f}%")
            c3.metric("F1 Score", f"{tm['F1']*100:.1f}%")
            c4.metric("Accuracy", f"{tm['Accuracy']*100:.1f}%")
            st.image(str(FIGURES_DIR / "bonus_dynamic_threshold.png"))
        with b2:
            st.dataframe(saved_results["robustness"], width="stretch", hide_index=True)
            st.image(str(FIGURES_DIR / "bonus_robustness.png"))
        with b3:
            st.image(str(FIGURES_DIR / "bonus_shap_global.png"))
            with st.expander("Model Registry JSON"):
                st.json(model_registry)


def main() -> None:
    inject_luxury_css()

    if not (MODELS_DIR / "model_registry.json").exists():
        st.error("Trained model artifacts not found. Run `python src/train_pipeline.py` first.")
        return

    model_registry, regression_models, classification_models, kmeans_pipeline, evaluation_bundle = load_saved_models()
    saved_results = load_saved_results()

    # Clean Top Brand Header (no cluttered sidebar required)
    st.markdown(
        """
        <div class="top-brand-bar">
            <div class="brand-title">🏛️ PropValuate AI <span style="font-weight:500; color:#64748b; font-size:0.95rem;">· Melbourne Housing Intelligence</span></div>
            <div class="brand-pill">Team 2 · Data Science Project</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact settings inside collapsed sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        show_arabic_mode = st.toggle("💡 شرح مبسط بالعربي", value=True)
        default_reg_name = model_registry["selected_models"]["regression"]["winner"]
        default_cls_name = model_registry["selected_models"]["classification"]["winner"]
        reg_names = list(regression_models.keys())
        cls_names = list(classification_models.keys())

        selected_reg_name = st.selectbox(
            "Regression Model",
            reg_names,
            index=reg_names.index(default_reg_name) if default_reg_name in reg_names else 0,
        )
        selected_cls_name = st.selectbox(
            "Classification Model",
            cls_names,
            index=cls_names.index(default_cls_name) if default_cls_name in cls_names else 0,
        )
        decision_threshold = st.slider("Premium Threshold (τ)", 0.10, 0.90, 0.50, 0.05)

    active_reg_model = regression_models[selected_reg_name]
    active_cls_model = classification_models[selected_cls_name]
    shap_tree_model = regression_models.get("Decision Tree Regressor (Tuned)", active_reg_model)

    # Sleek Horizontal Top Navigation Tabs
    tab_home, tab_predict, tab_batch, tab_eda, tab_models = st.tabs([
        "🏠 Overview",
        "💎 Predict Property",
        "📂 Batch CSV",
        "📊 Market Insights (EDA)",
        "🧪 Models & Bonus",
    ])

    with tab_home:
        render_home_tab(model_registry, saved_results, show_arabic_mode)
    with tab_predict:
        render_predict_tab(
            active_reg_model,
            active_cls_model,
            shap_tree_model,
            kmeans_pipeline,
            selected_reg_name,
            selected_cls_name,
            decision_threshold,
            evaluation_bundle,
            saved_results,
            show_arabic_mode,
        )
    with tab_batch:
        render_batch_tab(active_reg_model, active_cls_model, kmeans_pipeline, decision_threshold, show_arabic_mode)
    with tab_eda:
        render_eda_tab(saved_results, show_arabic_mode)
    with tab_models:
        render_models_bonus_tab(
            model_registry,
            saved_results,
            evaluation_bundle,
            selected_cls_name,
            decision_threshold,
            show_arabic_mode,
        )


if __name__ == "__main__":
    main()
