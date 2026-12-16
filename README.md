# Real Estate Price Prediction & Market Segmentation System

**Benha University — Faculty of Computers & Artificial Intelligence (Fourth Year | Scientific Computing Department)**
**Course:** Data Science — End-to-End Machine Learning System: From Raw Data to Deployment

---

## 1. Project Overview
This project delivers a reproducible, leak-free end-to-end machine learning system for the **Melbourne Real Estate Market** supporting three integrated tasks at **Pre-Listing Appraisal Time**:
1. **Regression:** Predict continuous property sale price (`Price` in AUD).
2. **Classification:** Predict whether a property belongs to the **Premium Segment** (`IsPremium = 1` for `Price >= $1,250,000 AUD`, `0` otherwise).
3. **Clustering:** Unsupervised segmentation of residential properties (`K-Means++` & `Agglomerative Hierarchical Clustering`) using strictly physical and spatial features (excluding `Price` and `IsPremium`).

## 2. Dataset Access & Leakage Prevention
- **Dataset:** Melbourne Housing Market (`Melbourne_housing_FULL.csv`, sourced from Domain.com.au / Kaggle open real estate data).
- **Raw Size:** `34,857` rows x `21` columns (numerical + categorical features, genuine missingness, duplicates, and entry anomalies).
- **Prediction Time & Anti-Leakage:** Prediction is defined at **Pre-Listing Appraisal Time**. Post-outcome sale status (`Method`, which explains 100% of undisclosed prices in `PN`/`SN`/`SS`/`W`) and unique identifier (`Address`) are strictly excluded. All learned imputers, IQR outlier caps, rare-category groupers, scalers, and PCA are fit **only on the 80% training split** via `sklearn.pipeline.Pipeline` and `ColumnTransformer`.

## 3. Repository Structure
```text
real_estate_price_prediction/
├── app/
│   └── app.py                          # Interactive Streamlit Web Application
├── data/
│   ├── raw/Melbourne_housing_FULL.csv  # Raw public dataset (34,857 x 21)
│   ├── processed/                      # Cleaned dataset & logs
│   └── samples/                        # Clean & messy live-testing sample CSVs
├── models/                             # Saved .joblib pipelines & model_registry.json
├── notebooks/
│   └── Real_Estate_Price_Prediction_End_to_End.ipynb
├── report/
│   └── Real_Estate_Project_Report.pdf  # Full PDF technical report with team cover table
├── results/
│   ├── *.csv, *.json                   # Metrics, E01-E09 ablation tables, cluster profiles
│   └── figures/                        # Plotly JSONs & high-res PNG diagnostics
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── models.py
│   ├── experiments.py
│   ├── bonus.py
│   ├── train_pipeline.py
│   └── generate_report.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

## 4. Environment Setup & Installation
```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## 5. Training & Reproducing Experiments (E01–E09 + Bonus)
Run the master pipeline to execute data auditing, cleaning, EDA (all 8 plot types + 12 analytical Q&As), controlled experiments `E01–E09`, hyperparameter tuning, clustering, and all 4 bonus challenges (`Explainable AI (SHAP)`, `Automatic Model Selection`, `Robustness Testing`, `Dynamic Decision Threshold`):
```bash
python src/train_pipeline.py
```

Generate the PDF technical report from the saved experimental artifacts:
```bash
python src/generate_report.py
```

## 6. Launching the Application
Start the Streamlit web application (loads pre-trained models from `models/` without retraining):
```bash
streamlit run app/app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser.

### Live Testing Sample CSVs
- `data/samples/sample_clean_properties.csv`: 15 clean unseen properties for batch scoring.
- `data/samples/sample_live_test_edge_cases.csv`: Edge-case test file with **reordered columns, missing values, unknown suburbs/agencies, extreme values, and invalid rows** to verify live validation and error handling.

## 7. Running Automated Tests
```bash
python tests/test_pipeline.py
```
