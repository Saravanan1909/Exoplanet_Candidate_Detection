# 🌌 Exoplanet Detection & Analysis System

A full end-to-end machine learning pipeline for detecting and analysing exoplanet candidates using NASA's Kepler dataset, TESS light curve time-series, and JWST spectroscopy cross-referencing.

---

## 📋 Overview

| Component | Description |
|-----------|-------------|
| **Baseline classifier** | Random Forest + XGBoost on Kepler KOI tabular features |
| **1D CNN** | Convolutional network on raw TESS flux time-series |
| **LSTM** | Sequential modelling of light curve temporal patterns |
| **Anomaly detection** | Autoencoder-based unsupervised anomaly scoring |
| **Transfer learning** | Fine-tune Kepler-trained CNN on TESS data |
| **Dashboard** | Interactive Streamlit sky map and light curve viewer |
| **Pipeline** | End-to-end: ingest → preprocess → predict → report |

---

## 🗂️ Folder Structure

```
exoplanet-detection/
├── data/
│   ├── raw/          # Downloaded raw files (not committed)
│   ├── processed/    # Cleaned CSVs and .npy arrays
│   └── external/     # NASA exoplanet archive
├── notebooks/        # 01–08 numbered execution order
├── src/
│   ├── data/         # Loaders, preprocessors, fetchers
│   ├── models/       # Baseline, CNN, LSTM, anomaly
│   ├── pipeline/     # Ingest, predict, report
│   └── viz/          # Sky map, light curve plots
├── dashboard/        # Streamlit app
├── outputs/          # Models, figures, reports
└── tests/            # pytest test suite
```

---

## 🚀 Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle API (for Kepler dataset)
Place your `kaggle.json` credentials in `~/.kaggle/kaggle.json`.

### 3. Run the pipeline
```bash
# Ingest raw data
python -c "from src.pipeline.ingest import download_kepler_koi; download_kepler_koi()"

# Launch dashboard
streamlit run dashboard/app.py
```

---

## 📓 Notebook Execution Order

Run notebooks **in numbered order** — each saves outputs for the next:

| # | Notebook | Output |
|---|----------|--------|
| 01 | `01_eda_kepler.ipynb` | EDA figures |
| 02 | `02_preprocessing.ipynb` | `kepler_cleaned.csv`, `merged_catalog.csv` |
| 03 | `03_baseline_model.ipynb` | `rf_model.pkl`, `xgb_model.pkl` |
| 04 | `04_lightcurve_cnn.ipynb` | `cnn_model.keras` |
| 05 | `05_lstm_timeseries.ipynb` | `lstm_model.keras` |
| 06 | `06_anomaly_detection.ipynb` | `autoencoder.keras` |
| 07 | `07_tess_transfer.ipynb` | `cnn_transfer.keras` |
| 08 | `08_dashboard_demo.ipynb` | Dashboard prototype |

> **Note**: In Google Colab, add `sys.path.append('../src/')` at the top of each notebook before importing `src` modules.

---

## 🧰 Tech Stack

| Category | Libraries |
|----------|-----------|
| Data | `pandas`, `numpy`, `scipy` |
| Astronomy | `lightkurve`, `astropy`, `astroquery` |
| ML Baseline | `scikit-learn`, `xgboost` |
| Deep Learning | `tensorflow`, `keras` |
| Visualisation | `matplotlib`, `plotly`, `seaborn` |
| Dashboard | `streamlit` |
| Reporting | `fpdf2`, `json` |
| Testing | `pytest` |

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src
```

---

## 🗺️ End-to-End Pipeline Flow

```
Raw input (KIC / TIC star ID)
        ↓
src/pipeline/ingest.py       — fetch raw data
        ↓
src/data/preprocess.py       — normalise, impute, scale
        ↓
src/pipeline/predict.py      — CNN + LSTM ensemble score
        ↓
src/models/anomaly.py        — reconstruction error flag
        ↓
src/pipeline/report.py       — JSON / PDF candidate report
```

---

## 📊 Dashboard Features

- 🗺️ **Sky Map** — all Kepler candidates on RA/Dec chart, coloured by confidence
- 🔭 **Light Curve Viewer** — click any star for flux time-series with transit markers
- ⚠️ **Anomaly Tab** — high reconstruction-error observations
- 🔬 **JWST Cross-Ref** — candidates matching JWST follow-up targets
- 📄 **Report Generator** — download JSON or PDF prediction report

---

## 👥 Team

| Member | Owns |
|--------|------|
| Person 1 | `data/`, `src/data/`, notebooks 01–02 |
| Person 2 | `src/models/cnn_1d.py`, `src/models/lstm.py`, notebooks 04–05 |
| Person 3 | `src/models/anomaly.py`, `src/models/baseline.py`, notebooks 03, 06–07 |
| Person 4 | `src/pipeline/`, `dashboard/`, notebook 08 |
