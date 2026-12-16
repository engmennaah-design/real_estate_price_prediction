"""Streamlit Web Application for the Real Estate Price Prediction & Segmentation System."""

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
    DATA_PROCESSED_DIR,
    DATA_SAMPLES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PROPERTY_TYPE_LABELS,
    RESULTS_DIR,
)
from src.data_loader import prepare_inference_features
from src.models import compute_classification_metrics

st.set_page_config(
    page_title="Melbourne Real Estate ML System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_saved_models():
    """Load pre-trained models, registry, and evaluation bundle once without retraining."""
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
    kmeans_pca2d = joblib.load(PROJECT_ROOT / model_registry["model_paths"]["clustering"]["PCA2D"])
    evaluation_bundle = joblib.load(MODELS_DIR / "app_eval_bundle.joblib")
    return model_registry, regression_models, classification_models, kmeans_pipeline, kmeans_pca2d, evaluation_bundle


@st.cache_data
def load_saved_results():
    """Load saved EDA summaries, experiment tables, and bonus evaluations."""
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
        "threshold_sweep": pd.read_csv(RESULTS_DIR / "bonus_threshold_sweep.csv"),
        "shap_global_reg": pd.read_csv(RESULTS_DIR / "bonus_shap_global_regression.csv"),
        "shap_global_cls": pd.read_csv(RESULTS_DIR / "bonus_shap_global_classification.csv"),
        "clean_sample": pd.read_csv(DATA_PROCESSED_DIR / "melbourne_clean.csv", nrows=5000),
    }


def load_plotly_figure(figure_stem: str) -> go.Figure | None:
    json_path = FIGURES_DIR / f"{figure_stem}.json"
    if json_path.exists():
        return pio.read_json(str(json_path))
    return None


def main() -> None:
    if not (MODELS_DIR / "model_registry.json").exists():
        st.error("Trained model artifacts not found. Run `python src/train_pipeline.py` first.")
        return

    model_registry, regression_models, classification_models, kmeans_pipeline, _, evaluation_bundle = load_saved_models()
    saved_results = load_saved_results()

    st.sidebar.title("🏠 Real Estate ML System")
    st.sidebar.caption("Benha University · FCAI · Team 2")

    selected_page = st.sidebar.radio(
        "Navigation",
        [
            "1. Project Overview & EDA",
            "2. Single Property Appraisal",
            "3. Batch CSV Prediction",
            "4. Models & Experiments (E01–E09)",
            "5. Clustering & Segments",
            "6. Bonus Challenges (XAI, Robustness, Threshold)",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Active Inference Models")
    default_reg_name = model_registry["selected_models"]["regression"]["winner"]
    default_cls_name = model_registry["selected_models"]["classification"]["winner"]

    reg_model_names = list(regression_models.keys())
    cls_model_names = list(classification_models.keys())

    selected_reg_name = st.sidebar.selectbox(
        "Regression Model (Price)",
        reg_model_names,
        index=reg_model_names.index(default_reg_name) if default_reg_name in reg_model_names else 0,
    )
    selected_cls_name = st.sidebar.selectbox(
        "Classification Model (Premium Tier)",
        cls_model_names,
        index=cls_model_names.index(default_cls_name) if default_cls_name in cls_model_names else 0,
    )
    decision_threshold = st.sidebar.slider(
        "Classification Decision Threshold (τ)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Properties with P(IsPremium=1) >= τ are classified as Premium (>= $1.25M AUD).",
    )
    st.sidebar.info("Clustering assignment uses **K-Means++** (Hierarchical Agglomerative clustering does not support out-of-sample assignment).")

    active_reg_model = regression_models[selected_reg_name]
    active_cls_model = classification_models[selected_cls_name]
    shap_tree_model = regression_models.get("Decision Tree Regressor (Tuned)", active_reg_model)

    # PAGE 1: OVERVIEW & EDA
    if selected_page == "1. Project Overview & EDA":
        st.title("Melbourne Real Estate Price Prediction & Market Segmentation")
        st.markdown(
            "An end-to-end machine learning system supporting **Regression** (`Price` in AUD), "
            "**Binary Classification** (`IsPremium >= $1,250,000 AUD`), and **Unsupervised Clustering** "
            "(`Property Segments`) at **Pre-Listing Appraisal Time** without target leakage."
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Raw Dataset Rows", f"{saved_results['cleaning_log']['raw_rows']:,}", "21 raw columns")
        col2.metric("Labeled Clean Rows", f"{saved_results['cleaning_log']['labeled_rows']:,}", f"-{saved_results['cleaning_log']['rows_dropped_missing_price']:,} undisclosed Price")
        col3.metric("Premium Share (>=$1.25M)", f"{saved_results['cleaning_log']['premium_positive_rate']*100:.1f}%", "~1:2.66 balance")
        col4.metric("Best CV / Test R²", f"{model_registry['selected_models']['regression']['Test_R2']:.3f}", default_reg_name)

        tab_audit, tab_plots, tab_qa = st.tabs(["Data Quality & Leakage Audit", "Interactive EDA (8 Plot Types)", "Analytical Q&A & Insights"])

        with tab_audit:
            col_left, col_right = st.columns(2)
            with col_left:
                st.subheader("Raw Missingness Audit")
                st.dataframe(saved_results["raw_missing"], use_container_width=True, hide_index=True)
            with col_right:
                st.subheader("Why Price Is Missing (Sale Method Leakage Check)")
                st.dataframe(saved_results["price_method"], use_container_width=True, hide_index=True)
                st.warning(
                    "`Method` is a post-outcome auction/sale status (e.g., `PN`/`SN`/`SS`/`W` have 100% missing Price). "
                    "It is strictly excluded from model inputs to prevent post-outcome target leakage."
                )
            st.subheader("Invalid Records Sanitized During Preprocessing")
            st.json(saved_results["cleaning_log"]["anomalies_to_nan"])

        with tab_plots:
            plot_options = {
                "1. Line — Monthly Median Price Trend": "eda_01_line_price_trend",
                "2. Area — Quarterly Listing Volume by Region": "eda_02_area_volume_region",
                "3. Histogram — Sale Price Distribution": "eda_03_hist_price_dist",
                "4. Bar — Median Price & Premium Share by Region": "eda_04_bar_region_price",
                "5. Pie — Dwelling Type Composition": "eda_05_pie_type_share",
                "6. Box — Price by Rooms & Property Type": "eda_06_box_price_rooms",
                "7. Scatter — Distance from CBD vs. Price": "eda_07_scatter_dist_price",
                "8. Bubble — Suburb Market Landscape": "eda_08_bubble_suburb_market",
                "9. Heatmap — Numeric Feature Correlations": "eda_09_corr_heatmap",
            }
            chosen_plot_label = st.selectbox("Select EDA Visualization", list(plot_options.keys()))
            plotly_fig = load_plotly_figure(plot_options[chosen_plot_label])
            if plotly_fig is not None:
                st.plotly_chart(plotly_fig, use_container_width=True)
            else:
                st.image(str(FIGURES_DIR / f"{plot_options[chosen_plot_label]}.png"))

            st.subheader("Before vs. After Preprocessing (Outlier Capping & Log-Transform)")
            col_before, col_after = st.columns(2)
            col_before.image(str(FIGURES_DIR / "eda_03_hist_price_dist.png"), caption="Skewed Raw Price vs. Log-Transformed Price")
            col_after.image(str(FIGURES_DIR / "eda_06_box_price_rooms.png"), caption="Price by Rooms & Landsize Before/After 3x IQR Capping")

        with tab_qa:
            st.subheader("6 Actionable Domain Insights")
            for insight_item in saved_results["eda_summary"]["insights"]:
                st.success(insight_item)
            st.subheader("12 Analytical Questions & Data-Backed Answers")
            for qa_item in saved_results["eda_summary"]["questions_answers"]:
                with st.expander(f"{qa_item['id']}: {qa_item['question']}"):
                    st.write(qa_item["answer"])

    # PAGE 2: MANUAL SINGLE PROPERTY APPRAISAL
    elif selected_page == "2. Single Property Appraisal":
        st.title("Single Property Appraisal & Segment Assignment")
        st.markdown(f"Active Models: **{selected_reg_name}** | **{selected_cls_name}** (τ = `{decision_threshold:.2f}`) | **K-Means++**")

        with st.form("manual_property_form"):
            form_col1, form_col2, form_col3 = st.columns(3)
            with form_col1:
                suburb = st.text_input("Suburb (type any or unknown)", value="Richmond")
                property_type = st.selectbox("Property Type", ["h", "u", "t"], format_func=lambda code: f"{code} — {PROPERTY_TYPE_LABELS[code]}")
                rooms = st.number_input("Rooms", min_value=-5, max_value=30, value=3, step=1)
                bedroom2 = st.text_input("Bedrooms (leave blank if unknown)", value="3")
                bathroom = st.text_input("Bathrooms (leave blank if unknown)", value="2")
                car_spaces = st.text_input("Car Spaces (leave blank if unknown)", value="1")
            with form_col2:
                distance_km = st.number_input("Distance from CBD (km)", min_value=-10.0, max_value=120.0, value=4.5, step=0.5)
                landsize = st.text_input("Landsize (m², leave blank if unknown)", value="420")
                building_area = st.text_input("Building Area (m², leave blank if unknown)", value="165")
                year_built = st.text_input("Year Built (leave blank if unknown)", value="1995")
                postcode = st.text_input("Postcode", value="3121")
                property_count = st.text_input("Suburb Property Count", value="14949")
            with form_col3:
                region = st.selectbox("Region", ["(Missing / Unknown)"] + evaluation_bundle["region_options"], index=6)
                council_area = st.text_input("Council Area (leave blank if unknown)", value="Yarra City Council")
                seller_agency = st.text_input("Listing Agency (SellerG)", value="Jellis")
                latitude = st.text_input("Latitude", value="-37.818")
                longitude = st.text_input("Longitude", value="144.998")
                sale_year = st.selectbox("Target Appraisal Year", [2016, 2017, 2018], index=2)
                sale_month = st.slider("Target Appraisal Month", 1, 12, 3)

            submitted = st.form_submit_button("Predict Price, Tier & Segment", type="primary")

        if submitted:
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

            valid_df, validation_report, schema_warnings = prepare_inference_features(user_record_df)
            if not validation_report.loc[0, "is_valid"]:
                st.error(f"Input Validation Error: {validation_report.loc[0, 'errors']}")
            else:
                for warning_text in schema_warnings:
                    st.warning(warning_text)

                predicted_price = float(active_reg_model.predict(valid_df)[0])
                premium_probability = float(active_cls_model.predict_proba(valid_df)[0, 1])
                predicted_tier = "Premium (>=$1.25M)" if premium_probability >= decision_threshold else "Standard (<$1.25M)"
                segment_id = int(kmeans_pipeline.predict(valid_df)[0])

                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
                metric_col1.metric("Predicted Sale Price", f"${predicted_price:,.0f} AUD")
                metric_col2.metric("Price Tier Classification", predicted_tier, f"P(Premium) = {premium_probability*100:.1f}%")
                metric_col3.metric("K-Means++ Property Segment", f"Segment {segment_id}")
                metric_col4.metric("Active Threshold (τ)", f"{decision_threshold:.2f}")

                st.subheader(f"Assigned Segment Profile (K-Means++ Segment {segment_id})")
                segment_profile_row = saved_results["cluster_profiles"][saved_results["cluster_profiles"]["Cluster"] == segment_id]
                st.dataframe(segment_profile_row, use_container_width=True, hide_index=True)

                st.subheader("Bonus Explainable AI: Local SHAP Price Breakdown (TreeExplainer)")
                base_price_aud, shap_contributions_df = explain_single_record_shap(shap_tree_model, valid_df, top_n=10)
                st.caption(f"TreeExplainer Expected Baseline: ${base_price_aud:,.0f} AUD | Top 10 feature contributions pushing prediction up/down:")
                shap_bar_fig = px.bar(
                    shap_contributions_df.iloc[::-1],
                    x="Contribution_AUD",
                    y="Feature",
                    orientation="h",
                    color=shap_contributions_df.iloc[::-1]["Contribution_AUD"] > 0,
                    color_discrete_map={True: "#16a34a", False: "#dc2626"},
                    title="Local Feature Contributions (AUD)",
                )
                shap_bar_fig.update_layout(showlegend=False, template="plotly_white")
                st.plotly_chart(shap_bar_fig, use_container_width=True)

    # PAGE 3: BATCH CSV PREDICTION
    elif selected_page == "3. Batch CSV Prediction":
        st.title("Batch Property Valuation via CSV Upload")
        st.markdown(
            "Upload any CSV file containing property records. The system automatically handles **reordered columns**, "
            "**missing values**, **unknown categories**, and **row-level validation**, and exports a downloadable CSV."
        )

        btn_col1, btn_col2 = st.columns(2)
        if btn_col1.button("Load Clean Sample CSV (15 properties)"):
            st.session_state["batch_df"] = pd.read_csv(DATA_SAMPLES_DIR / "sample_clean_properties.csv")
        if btn_col2.button("Load Live Edge-Case Test CSV (missing, unknown, reordered, invalid)"):
            st.session_state["batch_df"] = pd.read_csv(DATA_SAMPLES_DIR / "sample_live_test_edge_cases.csv")

        uploaded_csv = st.file_uploader("Or upload your own CSV file", type=["csv"])
        if uploaded_csv is not None:
            st.session_state["batch_df"] = pd.read_csv(uploaded_csv)

        if "batch_df" in st.session_state:
            raw_batch_df = st.session_state["batch_df"]
            st.subheader(f"Uploaded Preview ({len(raw_batch_df)} rows, {raw_batch_df.shape[1]} columns)")
            st.dataframe(raw_batch_df.head(10), use_container_width=True)

            valid_df, validation_report, schema_warnings = prepare_inference_features(raw_batch_df)
            for warning_text in schema_warnings:
                st.warning(warning_text)

            invalid_rows_df = validation_report[~validation_report["is_valid"]]
            if len(invalid_rows_df) > 0:
                st.error(f"{len(invalid_rows_df)} row(s) failed validation and were excluded from predictions:")
                st.dataframe(invalid_rows_df, use_container_width=True, hide_index=True)

            if len(valid_df) > 0:
                predicted_prices = active_reg_model.predict(valid_df)
                predicted_probs = active_cls_model.predict_proba(valid_df)[:, 1]
                predicted_tiers = np.where(predicted_probs >= decision_threshold, "Premium (>=$1.25M)", "Standard (<$1.25M)")
                predicted_clusters = kmeans_pipeline.predict(valid_df)

                results_output_df = raw_batch_df.iloc[valid_df.index].copy()
                results_output_df["Predicted_Price_AUD"] = np.round(predicted_prices, 0)
                results_output_df["Premium_Probability"] = np.round(predicted_probs, 4)
                results_output_df["Predicted_Tier"] = predicted_tiers
                results_output_df["KMeans_Segment"] = predicted_clusters
                results_output_df["Reg_Model_Used"] = selected_reg_name
                results_output_df["Cls_Model_Used"] = f"{selected_cls_name} (tau={decision_threshold:.2f})"

                st.success(f"Successfully scored {len(results_output_df)} valid rows!")
                st.dataframe(results_output_df, use_container_width=True)
                st.download_button(
                    label="Download Batch Predictions CSV",
                    data=results_output_df.to_csv(index=False).encode("utf-8"),
                    file_name="real_estate_batch_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )

    # PAGE 4: MODELS & EXPERIMENTS (E01-E09)
    elif selected_page == "4. Models & Experiments (E01–E09)":
        st.title("Model Comparison & Controlled Experiments (E01–E09)")
        tab_benchmarks, tab_experiments, tab_diagnostics = st.tabs(["Supervised Benchmarks", "Controlled Experiments (E01–E09)", "Algorithm Diagnostics"])

        with tab_benchmarks:
            st.subheader("Regression Models (5-Fold CV & Held-Out Test)")
            st.dataframe(saved_results["regression_comparison"], use_container_width=True, hide_index=True)
            st.subheader("Classification Models (5-Fold CV & Held-Out Test)")
            st.dataframe(saved_results["classification_comparison"], use_container_width=True, hide_index=True)

        with tab_experiments:
            st.subheader("Controlled Ablation Experiments E01–E09")
            selected_exps = st.multiselect(
                "Filter Experiments",
                saved_results["experiments"]["Experiment"].unique().tolist(),
                default=saved_results["experiments"]["Experiment"].unique().tolist(),
            )
            filtered_exp_df = saved_results["experiments"][saved_results["experiments"]["Experiment"].isin(selected_exps)]
            st.dataframe(filtered_exp_df, use_container_width=True, hide_index=True)

        with tab_diagnostics:
            st.image(str(FIGURES_DIR / "model_regression_diagnostics.png"), caption="Linear Regression & Best Regressor: Predicted vs Actual and Residuals")
            st.image(str(FIGURES_DIR / "model_classification_diagnostics.png"), caption="ROC Curves, Logistic Probability Histogram & Confusion Matrix")
            diag_col1, diag_col2 = st.columns(2)
            diag_col1.image(str(FIGURES_DIR / "model_dt_overfitting.png"), caption="Decision Tree Depth vs Overfitting (Train vs CV)")
            diag_col2.image(str(FIGURES_DIR / "model_adaboost_sensitivity.png"), caption="AdaBoost Sensitivity (n_estimators x learning_rate)")
            st.image(str(FIGURES_DIR / "model_dt_representative_tree.png"), caption="Representative Pruned Decision Tree (depth=3)")

    # PAGE 5: CLUSTERING & SEGMENTS
    elif selected_page == "5. Clustering & Segments":
        st.title("Unsupervised Property Segmentation (K-Means++ & Hierarchical)")
        st.info("Clustering strictly excludes `Price` and `IsPremium`. Post-hoc median prices are computed afterward solely for interpretation.")

        st.subheader("K-Means++ vs. Hierarchical Agglomerative Clustering (Comparable Stratified Sample)")
        st.dataframe(saved_results["clustering_comparison"], use_container_width=True, hide_index=True)

        st.subheader(f"Discovered Property Segment Profiles (K-Means++, k={saved_results['tuning_summary']['KMeans_selected_k']})")
        st.dataframe(saved_results["cluster_profiles"], use_container_width=True, hide_index=True)

        cluster_fig = load_plotly_figure("model_clusters_pca2d")
        if cluster_fig is not None:
            st.plotly_chart(cluster_fig, use_container_width=True)

        clust_col1, clust_col2 = st.columns(2)
        clust_col1.image(str(FIGURES_DIR / "model_kmeans_elbow_silhouette.png"), caption="K-Means++ Elbow & Silhouette Selection")
        clust_col2.image(str(FIGURES_DIR / "model_hierarchical_dendrogram.png"), caption="Agglomerative Hierarchical Dendrogram (Ward Linkage)")

    # PAGE 6: BONUS CHALLENGES
    elif selected_page == "6. Bonus Challenges (XAI, Robustness, Threshold)":
        st.title("Optional Advanced Bonus Challenges")
        tab_shap, tab_auto_select, tab_robustness, tab_threshold = st.tabs(
            ["1. Explainable AI (SHAP)", "2. Automatic Model Selection", "3. Robustness Testing", "4. Dynamic Decision Threshold"]
        )

        with tab_shap:
            st.subheader("Global SHAP Feature Importances")
            st.image(str(FIGURES_DIR / "bonus_shap_global.png"))
            shap_col1, shap_col2 = st.columns(2)
            shap_col1.dataframe(saved_results["shap_global_reg"], use_container_width=True, hide_index=True)
            shap_col2.dataframe(saved_results["shap_global_cls"], use_container_width=True, hide_index=True)
            st.subheader("Sample Local Prediction Explanation")
            st.image(str(FIGURES_DIR / "bonus_shap_local.png"))

        with tab_auto_select:
            st.subheader("Automated Validation-Driven Model Registry (`models/model_registry.json`)")
            st.json(model_registry)

        with tab_robustness:
            st.subheader("Controlled Stress Tests (10%, 25%, 50% Corruption Severity)")
            st.dataframe(saved_results["robustness"], use_container_width=True, hide_index=True)
            st.image(str(FIGURES_DIR / "bonus_robustness.png"))

        with tab_threshold:
            st.subheader(f"Interactive Dynamic Decision Threshold Explorer ({selected_cls_name})")
            model_probs = evaluation_bundle["cls_probs"][selected_cls_name]
            true_labels = evaluation_bundle["y_test_cls"]
            live_threshold = st.slider("Explore Threshold τ on Labeled Test Set", 0.05, 0.95, float(decision_threshold), 0.01)
            threshold_metrics = compute_classification_metrics(true_labels, model_probs, threshold=live_threshold)

            kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
            kpi1.metric("Precision", f"{threshold_metrics['Precision']:.3f}")
            kpi2.metric("Recall (Sensitivity)", f"{threshold_metrics['Recall']:.3f}")
            kpi3.metric("Specificity", f"{threshold_metrics['Specificity']:.3f}")
            kpi4.metric("F1 Score", f"{threshold_metrics['F1']:.3f}")
            kpi5.metric("Accuracy", f"{threshold_metrics['Accuracy']:.3f}")

            confusion_df = pd.DataFrame(
                [[threshold_metrics["TN"], threshold_metrics["FP"]], [threshold_metrics["FN"], threshold_metrics["TP"]]],
                index=["Actual Standard (0)", "Actual Premium (1)"],
                columns=["Pred Standard (0)", "Pred Premium (1)"],
            )
            st.subheader("Live Confusion Matrix")
            st.dataframe(confusion_df, use_container_width=True)
            st.image(str(FIGURES_DIR / "bonus_dynamic_threshold.png"), caption="Full Threshold Sweep Curve")


if __name__ == "__main__":
    main()
