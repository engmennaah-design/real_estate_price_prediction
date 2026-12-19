"""Exploratory Data Analysis: 12 analytical Q&As, 6 insights, and all 8 required plot types."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.config import FIGURES_DIR, PREMIUM_PRICE_THRESHOLD, PROPERTY_TYPE_LABELS, RESULTS_DIR
from src.data_loader import audit_raw_data
from src.preprocessing import (
    add_real_estate_features,
    cap_outliers_using_bounds,
    compute_iqr_outlier_bounds,
)


def save_plotly_figure(figure: go.Figure, file_stem: str, output_dir: Path) -> str:
    """Save an interactive Plotly figure to JSON."""
    output_path = output_dir / f"{file_stem}.json"
    figure.write_json(str(output_path))
    return str(output_path)


def run_eda(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run full EDA and save interactive Plotly charts, static PNGs, and Q&A summary JSON."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_audit = audit_raw_data(raw_df)
    enriched_df = add_real_estate_features(clean_df, enabled=True)

    raw_audit["missing_table"].to_csv(results_dir / "raw_missing_audit.csv", index=False)
    raw_audit["price_missing_by_method"].to_csv(results_dir / "price_missing_by_method.csv", index=False)

    # 1. LINE PLOT: Monthly median price trend by dwelling type
    trend_df = clean_df.copy()
    trend_df["YearMonth"] = pd.to_datetime(
        trend_df["SaleYear"].astype(str) + "-" + trend_df["SaleMonth"].astype(str).str.zfill(2) + "-01"
    )
    trend_df["TypeLabel"] = trend_df["Type"].map(PROPERTY_TYPE_LABELS)
    monthly_prices = (
        trend_df.groupby(["YearMonth", "TypeLabel"])["Price"]
        .agg(median_price="median", count="size")
        .reset_index()
        .sort_values("YearMonth")
    )
    monthly_prices = monthly_prices[monthly_prices["count"] >= 5]

    line_figure = px.line(
        monthly_prices,
        x="YearMonth",
        y="median_price",
        color="TypeLabel",
        markers=True,
        title="Monthly Median Property Price Trend by Dwelling Type (2016–2018)",
        labels={"YearMonth": "Sale Month", "median_price": "Median Price (AUD)", "TypeLabel": "Property Type"},
    )
    line_figure.update_layout(template="plotly_white", hovermode="x unified")
    save_plotly_figure(line_figure, "eda_01_line_price_trend", figures_dir)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for type_label, group_df in monthly_prices.groupby("TypeLabel"):
        ax.plot(group_df["YearMonth"], group_df["median_price"] / 1e6, marker="o", linewidth=2, label=type_label)
    ax.set_title("Monthly Median Property Price Trend by Dwelling Type (2016–2018)")
    ax.set_xlabel("Sale Month")
    ax.set_ylabel("Median Price (Million AUD)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_01_line_price_trend.png", dpi=160)
    plt.close(fig)

    # 2. AREA PLOT: Quarterly listing volume stacked by top 5 regions
    trend_df["YearQuarter"] = trend_df["SaleYear"].astype(str) + "-Q" + trend_df["SaleQuarter"].astype(str)
    top_regions = clean_df["Regionname"].value_counts().head(5).index.tolist()
    quarterly_volume_df = (
        trend_df[trend_df["Regionname"].isin(top_regions)]
        .groupby(["YearQuarter", "Regionname"])
        .size()
        .reset_index(name="Listings")
        .sort_values("YearQuarter")
    )

    area_figure = px.area(
        quarterly_volume_df,
        x="YearQuarter",
        y="Listings",
        color="Regionname",
        title="Quarterly Disclosed Listing Volume by Metropolitan Region",
        labels={"YearQuarter": "Quarter", "Listings": "Number of Sales", "Regionname": "Region"},
    )
    area_figure.update_layout(template="plotly_white")
    save_plotly_figure(area_figure, "eda_02_area_volume_region", figures_dir)

    area_pivot = quarterly_volume_df.pivot(index="YearQuarter", columns="Regionname", values="Listings").fillna(0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    area_pivot.plot.area(ax=ax, alpha=0.82)
    ax.set_title("Quarterly Disclosed Listing Volume by Metropolitan Region")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Number of Sales")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_02_area_volume_region.png", dpi=160)
    plt.close(fig)

    # 3. HISTOGRAM: Sale price distribution (raw vs log1p)
    hist_figure = px.histogram(
        clean_df,
        x="Price",
        color=clean_df["Type"].map(PROPERTY_TYPE_LABELS),
        nbins=60,
        barmode="overlay",
        opacity=0.65,
        title="Distribution of Property Sale Prices (AUD) by Dwelling Type",
        labels={"Price": "Sale Price (AUD)", "color": "Property Type"},
    )
    hist_figure.add_vline(
        x=PREMIUM_PRICE_THRESHOLD,
        line_dash="dash",
        line_color="black",
        annotation_text="Premium Threshold ($1.25M)",
    )
    hist_figure.update_layout(template="plotly_white")
    save_plotly_figure(hist_figure, "eda_03_hist_price_dist", figures_dir)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    sns.histplot(clean_df["Price"] / 1e6, bins=55, kde=True, ax=axes[0], color="#2563eb")
    axes[0].axvline(PREMIUM_PRICE_THRESHOLD / 1e6, color="crimson", linestyle="--", label="Premium ($1.25M)")
    axes[0].set_title("Raw Sale Price Distribution (Skewed)")
    axes[0].set_xlabel("Price (Million AUD)")
    axes[0].legend()
    sns.histplot(np.log1p(clean_df["Price"]), bins=50, kde=True, ax=axes[1], color="#059669")
    axes[1].set_title("Log-Transformed Price Distribution log1p(Price)")
    axes[1].set_xlabel("log1p(Price)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_03_hist_price_dist.png", dpi=160)
    plt.close(fig)

    # 4. BAR PLOT: Feature missingness & median price by region
    region_summary_df = (
        clean_df.groupby("Regionname", dropna=True)
        .agg(median_price=("Price", "median"), count=("Price", "size"), premium_rate=("IsPremium", "mean"))
        .reset_index()
        .sort_values("median_price", ascending=True)
    )
    bar_figure = px.bar(
        region_summary_df,
        x="median_price",
        y="Regionname",
        orientation="h",
        color="premium_rate",
        color_continuous_scale="Viridis",
        text=region_summary_df["median_price"].map(lambda val: f"${val/1e6:.2f}M"),
        title="Median Property Price & Premium Rate by Region",
        labels={"median_price": "Median Price (AUD)", "Regionname": "Region", "premium_rate": "Premium Share"},
    )
    bar_figure.update_layout(template="plotly_white")
    save_plotly_figure(bar_figure, "eda_04_bar_region_price", figures_dir)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    missing_rows = raw_audit["missing_table"][raw_audit["missing_table"]["missing_pct"] > 0].sort_values("missing_pct")
    axes[0].barh(missing_rows["column"], missing_rows["missing_pct"], color="#f59e0b")
    axes[0].set_title("Raw Dataset Missing Value Percentage by Feature")
    axes[0].set_xlabel("Missing (%)")
    axes[1].barh(region_summary_df["Regionname"], region_summary_df["median_price"] / 1e6, color="#1d4ed8")
    axes[1].set_title("Median Sale Price by Melbourne Region")
    axes[1].set_xlabel("Median Price (Million AUD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_04_bar_region_price.png", dpi=160)
    plt.close(fig)

    # 5. PIE CHART: Market mix by dwelling type & class balance
    type_counts_df = clean_df["Type"].map(PROPERTY_TYPE_LABELS).value_counts().reset_index()
    type_counts_df.columns = ["PropertyType", "Count"]
    pie_figure = px.pie(
        type_counts_df,
        names="PropertyType",
        values="Count",
        hole=0.42,
        title="Share of Labeled Properties by Dwelling Type",
    )
    pie_figure.update_layout(template="plotly_white")
    save_plotly_figure(pie_figure, "eda_05_pie_type_share", figures_dir)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].pie(type_counts_df["Count"], labels=type_counts_df["PropertyType"], autopct="%1.1f%%", startangle=140)
    axes[0].set_title("Dwelling Type Mix")
    premium_counts = clean_df["IsPremium"].map({0: "Standard (<$1.25M)", 1: "Premium (>=$1.25M)"}).value_counts()
    axes[1].pie(
        premium_counts.values,
        labels=premium_counts.index,
        autopct="%1.1f%%",
        colors=["#60a5fa", "#ef4444"],
        startangle=140,
    )
    axes[1].set_title("Classification Target Balance (IsPremium)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_05_pie_type_share.png", dpi=160)
    plt.close(fig)

    # 6. BOX PLOT: Price by rooms/type + Landsize before vs after IQR capping
    box_df = clean_df[clean_df["Rooms"].between(1, 6)].copy()
    box_df["TypeLabel"] = box_df["Type"].map(PROPERTY_TYPE_LABELS)
    box_figure = px.box(
        box_df,
        x="Rooms",
        y="Price",
        color="TypeLabel",
        title="Sale Price Distribution by Room Count and Property Type",
        labels={"Rooms": "Number of Rooms", "Price": "Sale Price (AUD)", "TypeLabel": "Property Type"},
    )
    box_figure.update_yaxes(range=[0, 4_500_000])
    box_figure.update_layout(template="plotly_white")
    save_plotly_figure(box_figure, "eda_06_box_price_rooms", figures_dir)

    outlier_bounds = compute_iqr_outlier_bounds(clean_df, columns=["Landsize", "BuildingArea"], iqr_multiplier=1.5)
    capped_df = cap_outliers_using_bounds(clean_df, outlier_bounds=outlier_bounds)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=box_df, x="Rooms", y="Price", hue="Type", ax=axes[0], showfliers=False)
    axes[0].set_title("Price by Rooms & Type (Outliers Hidden for Scale)")
    axes[0].set_ylabel("Price (AUD)")
    landsize_before = clean_df["Landsize"].dropna()
    landsize_after = capped_df["Landsize"].dropna()
    axes[1].boxplot([landsize_before[landsize_before < 10000], landsize_after], labels=["Before IQR Cap (<10k)", "After 1.5x IQR Cap"])
    axes[1].set_title("Landsize Before vs. After IQR Winsorization")
    axes[1].set_ylabel("Landsize (m²)")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_06_box_price_rooms.png", dpi=160)
    plt.close(fig)

    # 7. SCATTER PLOT: Distance vs Price & geospatial coordinates
    scatter_sample_df = enriched_df.sample(min(4000, len(enriched_df)), random_state=42).copy()
    scatter_sample_df["TypeLabel"] = scatter_sample_df["Type"].map(PROPERTY_TYPE_LABELS)
    scatter_figure = px.scatter(
        scatter_sample_df,
        x="Distance",
        y="Price",
        color="TypeLabel",
        opacity=0.55,
        title="Distance from Melbourne CBD (km) vs. Sale Price (AUD)",
        labels={"Distance": "Distance from CBD (km)", "Price": "Sale Price (AUD)", "TypeLabel": "Property Type"},
    )
    scatter_figure.update_yaxes(range=[0, 5_000_000])
    scatter_figure.update_layout(template="plotly_white")
    save_plotly_figure(scatter_figure, "eda_07_scatter_dist_price", figures_dir)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for type_code, type_label in PROPERTY_TYPE_LABELS.items():
        subset_df = scatter_sample_df[scatter_sample_df["Type"] == type_code]
        axes[0].scatter(subset_df["Distance"], subset_df["Price"] / 1e6, alpha=0.35, s=12, label=type_label)
    axes[0].set_ylim(0, 5.0)
    axes[0].set_title("Distance from CBD vs. Property Price")
    axes[0].set_xlabel("Distance from CBD (km)")
    axes[0].set_ylabel("Price (Million AUD)")
    axes[0].legend(fontsize=8)

    geo_df = scatter_sample_df.dropna(subset=["Lattitude", "Longtitude"])
    geo_scatter = axes[1].scatter(
        geo_df["Longtitude"],
        geo_df["Lattitude"],
        c=np.clip(geo_df["Price"] / 1e6, 0, 3.0),
        cmap="plasma",
        s=8,
        alpha=0.6,
    )
    plt.colorbar(geo_scatter, ax=axes[1], label="Price (M AUD, clipped at 3M)")
    axes[1].set_title("Geospatial Distribution of Melbourne Property Prices")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_07_scatter_dist_price.png", dpi=160)
    plt.close(fig)

    # 8. BUBBLE PLOT: Suburb market landscape
    suburb_summary_df = (
        clean_df.dropna(subset=["Regionname", "Distance"])
        .groupby(["Suburb", "Regionname"])
        .agg(
            mean_distance=("Distance", "mean"),
            median_price=("Price", "median"),
            listings=("Price", "size"),
            premium_rate=("IsPremium", "mean"),
        )
        .reset_index()
    )
    suburb_summary_df = suburb_summary_df[suburb_summary_df["listings"] >= 30]
    bubble_figure = px.scatter(
        suburb_summary_df,
        x="mean_distance",
        y="median_price",
        size="listings",
        color="Regionname",
        hover_name="Suburb",
        size_max=42,
        title="Suburb Market Landscape: Distance vs. Median Price (Bubble Size = Listings)",
        labels={
            "mean_distance": "Mean Distance from CBD (km)",
            "median_price": "Median Price (AUD)",
            "listings": "Disclosed Sales",
            "Regionname": "Region",
        },
    )
    bubble_figure.update_layout(template="plotly_white")
    save_plotly_figure(bubble_figure, "eda_08_bubble_suburb_market", figures_dir)

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for region_name, group_df in suburb_summary_df.groupby("Regionname"):
        ax.scatter(
            group_df["mean_distance"],
            group_df["median_price"] / 1e6,
            s=group_df["listings"] * 0.45,
            alpha=0.65,
            label=region_name,
            edgecolors="black",
            linewidth=0.4,
        )
    ax.set_title("Suburb Market Landscape (Bubble Size = Listing Volume)")
    ax.set_xlabel("Mean Distance from CBD (km)")
    ax.set_ylabel("Median Price (Million AUD)")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_08_bubble_suburb_market.png", dpi=160)
    plt.close(fig)

    # 9. CORRELATION HEATMAP
    correlation_columns = [
        "Price", "Rooms", "Distance", "Bathroom", "Car", "Landsize",
        "BuildingArea", "PropertyAge", "GeoDistCBD", "RoomsPerBath", "Propertycount",
    ]
    correlation_matrix = enriched_df[correlation_columns].corr(numeric_only=True).round(3)
    corr_figure = px.imshow(
        correlation_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pearson Correlation Matrix (Numeric & Engineered Features)",
    )
    corr_figure.update_layout(template="plotly_white")
    save_plotly_figure(corr_figure, "eda_09_corr_heatmap", figures_dir)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation Matrix: Numeric & Engineered Features")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_09_corr_heatmap.png", dpi=160)
    plt.close(fig)

    # Analytical Questions & Insights
    price_by_type = clean_df.groupby("Type")["Price"].agg(["count", "median", "mean"]).to_dict("index")
    price_by_region = clean_df.groupby("Regionname")["Price"].agg(["count", "median"]).sort_values("median", ascending=False)
    highest_region = price_by_region.index[0]
    lowest_region = price_by_region.index[-1]
    inner_median_price = clean_df[clean_df["Distance"] <= 10]["Price"].median()
    outer_median_price = clean_df[clean_df["Distance"] > 20]["Price"].median()
    corr_rooms = enriched_df["Price"].corr(enriched_df["Rooms"])
    corr_distance = enriched_df["Price"].corr(enriched_df["Distance"])
    corr_building = enriched_df["Price"].corr(enriched_df["BuildingArea"])
    heritage_median_price = enriched_df[enriched_df["PropertyAge"] >= 67]["Price"].median()
    modern_median_price = enriched_df[enriched_df["PropertyAge"] <= 18]["Price"].median()

    questions_answers = [
        {
            "id": "Q1",
            "question": "Why are 7,610 (21.8%) Price values missing in the raw dataset?",
            "answer": (
                "Missingness is structurally driven by the sale outcome (`Method`): 100% of records with "
                "undisclosed/withdrawn codes (`PN`, `SN`, `SS`, `W`) and 32.9% of Passed-In (`PI`) auctions "
                "lack a disclosed price, confirming that `Method` is post-outcome information that must not be "
                "used as a pre-listing predictor."
            ),
        },
        {
            "id": "Q2",
            "question": "What invalid or corrupted records exist before preprocessing?",
            "answer": (
                f"Audit uncovered {raw_audit['invalid_summary']['exact_duplicates']} exact duplicate, "
                f"{raw_audit['invalid_summary']['year_built_lt_1835_or_gt_2018']} impossible YearBuilt entries (e.g. 1196, 1820, 2019, 2106), "
                f"{raw_audit['invalid_summary']['building_area_zero']} zero-valued BuildingArea rows, "
                f"{raw_audit['invalid_summary']['landsize_gt_50000']} extreme Landsize > 50,000 m² entries, and "
                f"{raw_audit['invalid_summary']['bedroom2_gt_15']} Bedroom2 anomalies > 15."
            ),
        },
        {
            "id": "Q3",
            "question": "How is the target Price distributed, and why does that matter for modeling?",
            "answer": (
                f"Price is strongly right-skewed (skewness={clean_df['Price'].skew():.2f}, median=${clean_df['Price'].median():,.0f}, "
                f"mean=${clean_df['Price'].mean():,.0f}, max=${clean_df['Price'].max():,.0f}). Using log1p(Price) "
                "stabilizes variance for OLS regression and reduces disproportionate sensitivity to ultra-luxury mansions."
            ),
        },
        {
            "id": "Q4",
            "question": "How do property prices differ across Houses (h), Townhouses (t), and Units (u)?",
            "answer": (
                f"Houses command a median of ${price_by_type['h']['median']:,.0f}, Townhouses ${price_by_type['t']['median']:,.0f}, "
                f"and Units/Apartments ${price_by_type['u']['median']:,.0f}. Houses carry an 85%+ median premium over Units."
            ),
        },
        {
            "id": "Q5",
            "question": "Which Melbourne regions have the highest and lowest median property prices?",
            "answer": (
                f"{highest_region} leads with a median price of ${price_by_region.loc[highest_region, 'median']:,.0f}, while "
                f"{lowest_region} has the lowest median at ${price_by_region.loc[lowest_region, 'median']:,.0f}."
            ),
        },
        {
            "id": "Q6",
            "question": "How strongly does distance from Melbourne CBD affect property value?",
            "answer": (
                f"Properties within 10 km of the CBD have a median price of ${inner_median_price:,.0f} compared to "
                f"${outer_median_price:,.0f} beyond 20 km (Pearson r={corr_distance:.3f})."
            ),
        },
        {
            "id": "Q7",
            "question": "Which numerical features correlate most strongly with sale Price?",
            "answer": (
                f"Rooms (r={corr_rooms:.3f}), BuildingArea (r={corr_building:.3f}), and Bathroom count show the strongest "
                "positive linear correlations with Price, whereas Distance from CBD shows a negative correlation."
            ),
        },
        {
            "id": "Q8",
            "question": "How did prices and market volume evolve across 2016–2018?",
            "answer": (
                "House median prices climbed through 2016–2017 before softening slightly in early 2018, with strong "
                "spring/autumn listing peaks (Q4 and Q2/Q3) visible in the quarterly area chart."
            ),
        },
        {
            "id": "Q9",
            "question": "How does the binary classification target (IsPremium >= $1.25M) behave?",
            "answer": (
                f"Exactly {clean_df['IsPremium'].mean()*100:.2f}% of labeled sales are Premium (>= $1.25M AUD), "
                "creating a ~1:2.66 class imbalance that motivates evaluating balanced class weights and decision threshold tuning."
            ),
        },
        {
            "id": "Q10",
            "question": "Do heritage/older houses sell for more or less than modern builds?",
            "answer": (
                f"Older/heritage homes (age >= 67 yrs) command a median price of ${heritage_median_price:,.0f} vs. "
                f"${modern_median_price:,.0f} for newer builds (age <= 18 yrs), largely because older homes sit in prized inner-ring suburbs."
            ),
        },
        {
            "id": "Q11",
            "question": "Which suburbs combine high sales liquidity with high vs. affordable prices?",
            "answer": (
                "The suburb bubble plot reveals high-volume affordable hubs in northern/western corridors (e.g., Reservoir, "
                "Craigieburn, Werribee) versus affluent inner/bayside suburbs (e.g., Brighton, Kew, Toorak, Hawthorn)."
            ),
        },
        {
            "id": "Q12",
            "question": "What changed before vs. after preprocessing on outliers and missing values?",
            "answer": (
                "Sanitizing impossible values eliminated 1196/2106 year errors and 0 m² building areas without discarding "
                "valid luxury properties; 1.5x IQR capping tamed Landsize max from 433,014 m² down to realistic bounds while "
                "missingness indicators preserved the signal of whether BuildingArea/YearBuilt were disclosed."
            ),
        },
    ]

    insights = [
        "Location-Type Interaction Dominates Value: Inner-city houses (<10 km from CBD) command nearly double the median price of outer-ring homes, while apartments trade at steep discounts regardless of suburb.",
        "Missingness Is Informative, Not Noise: Missing BuildingArea (~61%) and YearBuilt (~56%) correlate with dwelling type and sale profile; adding binary missingness indicators improves tree and linear model performance.",
        "Preventing Post-Outcome Leakage Is Critical: `Method` encodes whether a property passed in or sold prior, and drives 100% of missing prices for undisclosed codes—excluding it ensures genuine pre-listing appraisal validity.",
        "Winsorization Outperforms Blind Row Deletion: Removing high-price/large-land outliers would erase legitimate luxury estates; training-fit IQR capping preserves all valid rows while stabilizing linear regression and K-Means centroids.",
        "Log-Target Stabilization Matters for Real Estate: Because housing prices span $85k to $11.2M with strong positive skew, fitting linear regression on log1p(Price) dramatically reduces heteroscedastic residual explosions.",
        "Class Imbalance Requires Threshold Awareness: At the $1.25M Premium cutoff (27.3% positive), default 0.50 probability thresholds under-predict premium homes unless calibrated via ROC/PR threshold tuning.",
    ]

    eda_summary = {
        "audit_invalid_summary": raw_audit["invalid_summary"],
        "questions_answers": questions_answers,
        "insights": insights,
        "n_suburbs_in_bubble": int(len(suburb_summary_df)),
    }
    with open(results_dir / "eda_summary.json", "w", encoding="utf-8") as file:
        json.dump(eda_summary, file, indent=2)

    return eda_summary
