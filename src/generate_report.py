"""Generate the PDF Technical Report using simple functions (no OOP) and team2 member details."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from fpdf import FPDF, XPos, YPos

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, MODELS_DIR, REPORT_DIR, RESULTS_DIR

TEAM2_MEMBERS = [
    ["Mina Boulos Massoud", "5", "23100618", ""],
    ["Ziad Taha Hosny", "2", "23100290", ""],
    ["Salman Raafat Salman", "2", "23100302", ""],
    ["Abdelrahman Ahmed Mohamed", "2", "23100360", ""],
    ["Mazen Ayman Magdy", "4", "23100458", ""],
    ["Omar Ahmed Kassem", "3", "23100411", ""],
    ["Mennatullah Hassan Mohamed", "5", "23100608", ""],
    ["Nourhan Mohamed Abdelrahman", "5", "23100638", ""],
]


def to_latin1_safe(text: str) -> str:
    """Convert Unicode punctuation/symbols to Latin-1 safe text for standard Helvetica PDF fonts."""
    replacements = {
        "—": "--",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "≥": ">=",
        "≤": "<=",
        "τ": "tau",
        "²": "^2",
        "·": "-",
        "→": "->",
        "±": "+/-",
    }
    for old_char, new_char in replacements.items():
        text = text.replace(old_char, new_char)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def add_section_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 55, 115)
    pdf.cell(0, 8, to_latin1_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(20, 55, 115)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_text_color(25, 25, 25)


def add_subsection_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(40, 75, 130)
    pdf.cell(0, 6, to_latin1_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(25, 25, 25)


def add_paragraph(pdf: FPDF, text: str) -> None:
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5, to_latin1_safe(text))
    pdf.ln(1.5)


def add_styled_table(
    pdf: FPDF,
    headers: list[str],
    rows: list[list[str]],
    column_widths: list[float],
    font_size: float = 8.0,
) -> None:
    pdf.set_font("Helvetica", "B", font_size)
    pdf.set_fill_color(24, 60, 120)
    pdf.set_text_color(255, 255, 255)
    for header_text, width in zip(headers, column_widths):
        pdf.cell(width, 7, to_latin1_safe(str(header_text)), border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", font_size)
    pdf.set_text_color(25, 25, 25)
    for row_index, row_values in enumerate(rows):
        should_fill = row_index % 2 == 1
        pdf.set_fill_color(242, 246, 252)
        for cell_value, width in zip(row_values, column_widths):
            pdf.cell(width, 6.2, to_latin1_safe(str(cell_value))[:45], border=1, fill=should_fill, align="C")
        pdf.ln()
    pdf.ln(3)


def add_figure_with_caption(pdf: FPDF, image_path: Path, caption: str, width: float = 175.0) -> None:
    if not image_path.exists():
        return
    if pdf.get_y() > 195:
        pdf.add_page()
    pdf.image(str(image_path), x=(pdf.w - width) / 2.0, w=width)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(80, 80, 80)
    pdf.multi_cell(0, 5, to_latin1_safe(caption), align="C")
    pdf.set_text_color(25, 25, 25)
    pdf.ln(3)


def generate_pdf_report() -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "cleaning_log.json", "r", encoding="utf-8") as file:
        cleaning_log = json.load(file)
    with open(RESULTS_DIR / "eda_summary.json", "r", encoding="utf-8") as file:
        eda_summary = json.load(file)
    with open(MODELS_DIR / "model_registry.json", "r", encoding="utf-8") as file:
        model_registry = json.load(file)

    regression_df = pd.read_csv(RESULTS_DIR / "regression_model_comparison.csv")
    classification_df = pd.read_csv(RESULTS_DIR / "classification_model_comparison.csv")
    clustering_df = pd.read_csv(RESULTS_DIR / "clustering_comparison.csv")
    cluster_profiles_df = pd.read_csv(RESULTS_DIR / "cluster_profiles.csv")
    experiments_df = pd.read_csv(RESULTS_DIR / "experiments_e01_to_e09.csv")
    robustness_df = pd.read_csv(RESULTS_DIR / "bonus_robustness.csv")
    threshold_df = pd.read_csv(RESULTS_DIR / "bonus_threshold_sweep.csv")

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)

    # COVER PAGE
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 55, 115)
    pdf.cell(0, 9, "BENHA UNIVERSITY", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 7, "Faculty of Computers & Artificial Intelligence", new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(
        0,
        6,
        "Fourth Year | Scientific Computing Department | Course: Data Science (Team 2)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        align="C",
    )
    pdf.ln(8)

    pdf.set_fill_color(235, 242, 252)
    pdf.set_draw_color(20, 55, 115)
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(15, 40, 90)
    pdf.multi_cell(
        0,
        10,
        to_latin1_safe("Real Estate Price Prediction & Market Segmentation System\n(End-to-End Machine Learning System: From Raw Data to Deployment)"),
        border=1,
        align="C",
        fill=True,
    )
    pdf.ln(7)

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(25, 25, 25)
    pdf.cell(0, 7, "Team 2 Members (Grade left blank for oral discussion)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    add_styled_table(
        pdf,
        ["Student Name", "Section", "Student Code", "Grade"],
        TEAM2_MEMBERS,
        [85, 30, 45, 30],
        font_size=9.0,
    )

    pdf.set_font("Helvetica", "B", 10.5)
    pdf.cell(0, 7, "Team Role Distribution Across Project Modules", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    role_rows = [
        ["Mina Boulos Massoud", "Problem Definition, Dataset Sourcing & Raw Data Audit"],
        ["Ziad Taha Hosny", "Data Cleaning, Date Feature Extraction & Anti-Leakage Guard"],
        ["Salman Raafat Salman", "Preprocessing Pipelines, Feature Engineering & IQR Capping"],
        ["Abdelrahman Ahmed Mohamed", "Exploratory Data Analysis (12 Q&As, 6 Insights, 8 Plots)"],
        ["Mazen Ayman Magdy", "Regression & Classification Models (Linear/Logistic, Trees)"],
        ["Omar Ahmed Kassem", "AdaBoost Ensembles, Hyperparameter Tuning & E01-E07 Experiments"],
        ["Mennatullah Hassan Mohamed", "Clustering (K-Means++, Hierarchical), E08-E09 & Segment Profiles"],
        ["Nourhan Mohamed Abdelrahman", "Streamlit App, Bonus Challenges (SHAP, Robustness, Threshold) & PDF"],
    ]
    add_styled_table(pdf, ["Student Name", "Assigned Project Role & Deliverables"], role_rows, [68, 122], font_size=7.8)
    add_paragraph(pdf, "Technologies Used: Python 3.13, pandas, NumPy, scikit-learn, SciPy, Plotly, Matplotlib/Seaborn, SHAP, Streamlit, joblib, fpdf2.")

    # SECTION 1 & 2
    pdf.add_page()
    add_section_heading(pdf, "1. Problem Definition, Tasks & Dataset Audit")
    add_paragraph(
        pdf,
        "Objective & Practical Value: Homebuyers, real estate agents, property valuers, and investors need reliable pre-listing price "
        "appraisals and neighborhood segment profiles before an auction or private sale takes place. Using the open Melbourne Housing Market "
        "dataset (Melbourne_housing_FULL.csv, sourced from Domain.com.au / Kaggle), we built a reproducible end-to-end ML system.",
    )
    add_paragraph(
        pdf,
        f"Dataset Scale & Quality Issues: Raw size is {cleaning_log['raw_rows']:,} rows x {cleaning_log['raw_cols']} columns (numerical + categorical). "
        f"Auditing uncovered {cleaning_log['duplicates_removed']} exact duplicate, {cleaning_log['rows_dropped_missing_price']:,} undisclosed Price records "
        f"(100% missing for PN/SN/SS/W auction outcomes), and physically impossible entries: {cleaning_log['anomalies_to_nan']['YearBuilt_invalid']} invalid YearBuilt "
        f"(e.g., 1196, 1820, 2019, 2106), {cleaning_log['anomalies_to_nan']['BuildingArea_invalid']} invalid BuildingArea (0 or >5000 m^2), "
        f"{cleaning_log['anomalies_to_nan']['Landsize_invalid']} invalid House Landsize values, and {cleaning_log['anomalies_to_nan']['Bedroom2_gt_15']} Bedroom2 > 15.",
    )
    add_paragraph(
        pdf,
        "Prediction Time & Target Definitions (Zero Target Leakage): All predictions operate at Pre-Listing Appraisal Time. "
        "Therefore, `Method` (post-outcome auction status) and `Address` (unique street ID) are strictly excluded. "
        f"(1) Regression Target: `Price` (AUD). (2) Classification Target: `IsPremium = 1` if `Price >= $1,250,000 AUD` "
        f"({cleaning_log['premium_positive_rate']*100:.2f}% positive class). (3) Clustering: Physical & spatial features only (excluding `Price` & `IsPremium`).",
    )

    add_section_heading(pdf, "2. Advanced Preprocessing & Feature Engineering")
    add_paragraph(
        pdf,
        "All preprocessing steps are encapsulated in simple, function-based scikit-learn Pipelines + ColumnTransformer fit ONLY on the 80% training split "
        f"({int(cleaning_log['labeled_rows']*0.8):,} train / {cleaning_log['labeled_rows'] - int(cleaning_log['labeled_rows']*0.8):,} held-out test rows). "
        "Domain engineering adds PropertyAge, RoomsPerBath, BuildingToLandRatio, Haversine GeoDistCBD (km), IsUnitOrTownhouse, "
        "and missingness indicators (HasBuildingAreaInfo, HasYearBuiltInfo). Rare suburbs/agencies (<40 training listings) are grouped via OneHotEncoder min_frequency, "
        "and numeric outliers are winsorized via training-fit 1.5x IQR bounds rather than deleting valid luxury estates.",
    )
    add_figure_with_caption(pdf, FIGURES_DIR / "eda_03_hist_price_dist.png", "Figure 1: Raw skewed Price vs. variance-stabilized log1p(Price) distribution.")

    # SECTION 3
    add_section_heading(pdf, "3. Exploratory Data Analysis & Domain Insights")
    add_subsection_heading(pdf, "Key Actionable Insights")
    for idx, insight_text in enumerate(eda_summary["insights"], 1):
        add_paragraph(pdf, f"{idx}. {insight_text}")

    add_subsection_heading(pdf, "Selected Analytical Questions & Answers (All 12 Q&As in App/Notebook)")
    for qa in eda_summary["questions_answers"][:6]:
        add_paragraph(pdf, f"{qa['id']}: {qa['question']} -> {qa['answer']}")

    add_figure_with_caption(pdf, FIGURES_DIR / "eda_01_line_price_trend.png", "Figure 2 (Line): Monthly Median Price Trend by Property Type (2016-2018).")
    add_figure_with_caption(pdf, FIGURES_DIR / "eda_04_bar_region_price.png", "Figure 3 (Bar): Feature Missingness Audit & Median Price by Region.")
    add_figure_with_caption(pdf, FIGURES_DIR / "eda_06_box_price_rooms.png", "Figure 4 (Box): Price by Rooms/Type & Landsize Before/After 1.5x IQR Capping.")
    add_figure_with_caption(pdf, FIGURES_DIR / "eda_08_bubble_suburb_market.png", "Figure 5 (Bubble): Suburb Distance vs. Median Price (Size = Listing Count).")

    # SECTION 4
    pdf.add_page()
    add_section_heading(pdf, "4. Machine Learning Models & Comparative Analysis")

    add_subsection_heading(pdf, "4.1 Regression Model Comparison (5-Fold CV Selection & Held-Out Test)")
    reg_rows = [
        [
            row["Model"][:32],
            f"${row['CV_RMSE']:,.0f}",
            f"{row['CV_R2']:.4f}",
            f"${row['Test_RMSE']:,.0f}",
            f"${row['Test_MAE']:,.0f}",
            f"{row['Test_R2']:.4f}",
            f"{row['Train_Time_s']}s / {row['Model_Size_KB']}KB",
        ]
        for _, row in regression_df.iterrows()
    ]
    add_styled_table(pdf, ["Model", "CV RMSE", "CV R^2", "Test RMSE", "Test MAE", "Test R^2", "Time / Size"], reg_rows, [48, 22, 16, 22, 22, 18, 42], font_size=7.5)

    add_subsection_heading(pdf, "4.2 Classification Model Comparison (5-Fold CV Selection & Held-Out Test)")
    cls_rows = [
        [
            row["Model"][:30],
            f"{row['CV_ROC_AUC']:.4f}",
            f"{row['CV_F1']:.4f}",
            f"{row['Test_ROC_AUC']:.4f}",
            f"{row['Test_F1']:.4f}",
            f"{row['Test_Precision']:.3f} / {row['Test_Recall']:.3f}",
            f"{row['Test_Specificity']:.3f}",
        ]
        for _, row in classification_df.iterrows()
    ]
    add_styled_table(pdf, ["Model", "CV AUC", "CV F1", "Test AUC", "Test F1", "Prec / Rec", "Spec"], cls_rows, [48, 19, 18, 19, 18, 36, 32], font_size=7.5)

    add_paragraph(
        pdf,
        f"Who Performs Better & Why: For Regression, {model_registry['selected_models']['regression']['winner']} achieved the lowest CV & Test RMSE "
        f"(${model_registry['selected_models']['regression']['Test_RMSE']:,.0f}, R^2={model_registry['selected_models']['regression']['Test_R2']:.4f}), "
        "substantially outperforming Raw-Target OLS because log1p(Price) stabilizes variance across $85k-$11.2M properties. For Classification, "
        f"{model_registry['selected_models']['classification']['winner']} achieved the highest ROC-AUC ({model_registry['selected_models']['classification']['Test_ROC_AUC']:.4f}), "
        "while AdaBoost Classifier outperformed a single Decision Tree on both ROC-AUC and Accuracy.",
    )
    add_figure_with_caption(pdf, FIGURES_DIR / "model_regression_diagnostics.png", "Figure 6: Linear Regression (Log-OLS) & Best Regressor Predicted vs Actual & Residuals.")
    add_figure_with_caption(pdf, FIGURES_DIR / "model_classification_diagnostics.png", "Figure 7: Classification ROC Curves, Logistic Probability Separation & Confusion Matrix.")
    add_figure_with_caption(pdf, FIGURES_DIR / "model_dt_overfitting.png", "Figure 8: Decision Tree Depth vs Overfitting (Train vs 5-Fold CV).")
    add_figure_with_caption(pdf, FIGURES_DIR / "model_adaboost_sensitivity.png", "Figure 9: AdaBoost Sensitivity to n_estimators and learning_rate.")

    add_subsection_heading(pdf, "4.3 Clustering Comparison: K-Means++ vs. Hierarchical Agglomerative")
    clust_rows = [
        [row["Algorithm"], f"{row['Silhouette']:.4f}", f"{row['DaviesBouldin']:.4f}", f"{row['CalinskiHarabasz']:.1f}", f"{row['Train_Time_s']}s"]
        for _, row in clustering_df.iterrows()
    ]
    add_styled_table(pdf, ["Algorithm (n=2500 Subset)", "Silhouette", "Davies-Bouldin", "Calinski-Harabasz", "Time"], clust_rows, [65, 30, 35, 35, 25], font_size=8.0)
    add_figure_with_caption(pdf, FIGURES_DIR / "model_kmeans_elbow_silhouette.png", "Figure 10: K-Means++ Elbow & Silhouette Cluster Count Selection.")
    add_figure_with_caption(pdf, FIGURES_DIR / "model_hierarchical_dendrogram.png", "Figure 11: Ward Linkage Hierarchical Dendrogram (Truncated Last 30 Merges).")

    profile_rows = [
        [str(int(row["Cluster"])), str(int(row["Count"])), f"{row['Mean_Rooms']:.1f}", f"{row['Mean_Distance_km']:.1f}km", row["Dominant_Type"], f"${row['PostHoc_Median_Price']:,.0f}"]
        for _, row in cluster_profiles_df.iterrows()
    ]
    add_styled_table(pdf, ["Seg", "Count", "Mean Rooms", "Mean Dist", "Dom Type", "Post-Hoc Med Price"], profile_rows, [16, 24, 28, 28, 28, 66], font_size=8.0)

    # SECTION 5
    pdf.add_page()
    add_section_heading(pdf, "5. Controlled Experimental Analysis (E01-E09) & Limitations")
    exp_rows = []
    for _, row in experiments_df.iterrows():
        reg_metric = f"${row['CV_RMSE']:,.0f}" if pd.notna(row.get("CV_RMSE")) else (f"Iner={row['Inertia_Mean']:.0f}" if pd.notna(row.get("Inertia_Mean")) else "-")
        r2_metric = f"{row['CV_R2']:.4f}" if pd.notna(row.get("CV_R2")) else "-"
        cls_metric = f"{row['CV_ROC_AUC']:.4f}" if pd.notna(row.get("CV_ROC_AUC")) else (f"Sil={row['Silhouette']:.4f}" if pd.notna(row.get("Silhouette")) else "-")
        exp_rows.append([str(row["Experiment"]), str(row["Variant"])[:30], reg_metric, r2_metric, cls_metric, f"{row['CV_Time_s']}s"])
    add_styled_table(pdf, ["Experiment", "Variant", "Reg RMSE / Inertia", "Reg R^2", "Cls AUC / Sil", "Time"], exp_rows, [34, 52, 34, 20, 32, 18], font_size=7.3)

    add_paragraph(
        pdf,
        "Key Experimental Findings: (E01) Missingness indicators improve accuracy over plain median imputation and run ~26x faster than KNN. "
        "(E02) 1.5x IQR capping protects Linear Regression from extreme Landsize outliers without dropping valid luxury properties. "
        "(E03) Scaling is vital for Logistic Regression convergence (unscaled hits iteration limits). "
        "(E04) Engineered features (GeoDistCBD, PropertyAge, BuildingToLandRatio) outperform raw-only inputs. "
        "(E05) PCA compresses dimensionality cleanly at slight accuracy cost. (E06-E07) GridSearchCV tuning & AdaBoost Classifier improve over default trees. "
        "(E08-E09) K-Means++ converges faster with lower inertia variance than random init and scales cleanly to all 21k+ records.",
    )
    add_paragraph(
        pdf,
        "System Limitations: Data covers Jan 2016 - Mar 2018 in Melbourne only; ~60% missingness in BuildingArea/YearBuilt limits precision on undocumented homes.",
    )

    # SECTION 6 & 7
    add_section_heading(pdf, "6. Deployment & Live Testing Workflow")
    add_paragraph(
        pdf,
        "Delivered via an interactive Streamlit Web Application (`app/app.py`) loading pre-trained .joblib pipelines without retraining. "
        "Supports interactive EDA (8 plot types + Q&As), manual single-property prediction with validation & SHAP breakdown, "
        "and batch CSV upload handling reordered columns, unknown categories, missing values, invalid row reporting, and CSV export.",
    )

    add_section_heading(pdf, "7. Optional Bonus Challenges Completed (4 Distinct Challenges)")
    add_paragraph(
        pdf,
        "1. Explainable AI (SHAP): TreeExplainer & LinearExplainer explain global drivers and individual predictions.\n"
        "2. Automatic Model Selection: 5-fold CV validation selector saves winners to `models/model_registry.json`.\n"
        "3. Robustness Testing: Stress tests at 10%, 25%, and 50% missingness, Gaussian noise, and extreme/unseen corruption.\n"
        "4. Dynamic Decision Threshold: Interactive threshold sweep (0.10 to 0.90) showing live Precision, Recall, Specificity, F1, and Confusion Matrix.",
    )
    add_figure_with_caption(pdf, FIGURES_DIR / "bonus_shap_global.png", "Figure 12 (Bonus 1): Global SHAP Feature Importance for Regression & Classification.")
    add_figure_with_caption(pdf, FIGURES_DIR / "bonus_robustness.png", "Figure 13 (Bonus 3): Model Robustness Under 10%, 25%, and 50% Corruption Severity.")
    add_figure_with_caption(pdf, FIGURES_DIR / "bonus_dynamic_threshold.png", "Figure 14 (Bonus 4): Dynamic Decision Threshold Trade-off Curve.")

    rob_rows = [
        [row["Perturbation"][:28], f"{int(row['Severity_Pct'])}%", f"${row['RMSE']:,.0f}", f"{row['R2']:.4f}", f"{row['ROC_AUC']:.4f}", f"{row['F1']:.4f}"]
        for _, row in robustness_df.iterrows()
    ]
    add_styled_table(pdf, ["Stress Scenario", "Severity", "Test RMSE", "Test R^2", "ROC-AUC", "F1"], rob_rows, [58, 20, 32, 26, 27, 27], font_size=7.8)

    threshold_subset = threshold_df[threshold_df["threshold"].isin([0.2, 0.35, 0.5, 0.65, 0.8])]
    threshold_rows = [
        [f"{row['threshold']:.2f}", f"{row['Precision']:.3f}", f"{row['Recall']:.3f}", f"{row['Specificity']:.3f}", f"{row['F1']:.3f}", f"{int(row['TP'])}/{int(row['FP'])}/{int(row['FN'])}"]
        for _, row in threshold_subset.iterrows()
    ]
    add_styled_table(pdf, ["Threshold", "Precision", "Recall", "Specificity", "F1", "TP / FP / FN"], threshold_rows, [25, 28, 28, 28, 25, 56], font_size=8.0)

    output_pdf_path = REPORT_DIR / "Real_Estate_Project_Report.pdf"
    pdf.output(str(output_pdf_path))
    return output_pdf_path


if __name__ == "__main__":
    generated_path = generate_pdf_report()
    print(f"PDF Report generated successfully at: {generated_path}")
