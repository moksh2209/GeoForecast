# GeoForecast

GeoForecast is an advanced machine learning platform for spatiotemporal groundwater level forecasting in Maharashtra, India. It combines NASA GRACE satellite gravity data, ERA5-Land climate reanalysis, and historical observation well records to predict groundwater levels at both state and district resolutions.

## 1. Project Overview

GeoForecast addresses the critical need for proactive water resource management. By predicting groundwater levels up to 6 months in advance, it enables policymakers and agricultural stakeholders to anticipate water stress and plan interventions effectively.

## 2. Problem Statement

Maharashtra faces significant groundwater depletion due to erratic monsoons and excessive groundwater extraction for agriculture. Traditional monitoring approaches are largely reactive, meaning stakeholders often identify declining water levels only after depletion has occurred.

GeoForecast aims to shift this approach from reactive observation to proactive groundwater forecasting.

## 3. Objectives

- Forecast groundwater levels (m bgl – meters below ground level) at +1, +3, and +6 month horizons.
- Generate statewide aggregated forecasts and district-level forecasts.
- Evaluate tree-based and deep learning architectures for spatiotemporal forecasting.
- Develop an interactive and accessible dashboard for exploring groundwater predictions.

## 4. Dataset Sources

- **NASA/JPL GRACE/GRACE-FO Mascon TWS:** Terrestrial Water Storage anomalies for monitoring changes in water storage.
- **NOAA ONI:** Oceanic Niño Index for tracking El Niño and La Niña events.
- **NOAA MEI:** Multivariate ENSO Index.
- **ERA5-Land:** High-resolution precipitation and 2-meter temperature data.
- **Maharashtra Groundwater Well Records:** Historical monthly observations representing groundwater depth.

## 5. Data Preprocessing

- Geographic alignment of satellite grid points with Maharashtra district boundaries.
- Temporal interpolation and chronological alignment to a unified monthly frequency.
- Handling missing satellite observations, including GRACE data gaps, through median imputation and missing-indicator features.

## 6. ML Methodology

The project evaluated multiple machine learning architectures:

- Tree-based models: Random Forest and XGBoost.
- Sequential models: Long Short-Term Memory (LSTM).
- Spatiotemporal ensemble approaches.

A strict chronological data split was used:

- Training: 70%
- Validation: 15%
- Testing: 15%

This approach helped prevent future data leakage. Hyperparameter tuning was performed exclusively using the training and validation datasets.

## 7. Experiments

Eight experiments were conducted to evaluate model performance:

1. Baseline XGBoost and Random Forest implementations.
2. Imputation strategies for GRACE data gaps.
3. Feature selection and regularization.
4. Target formulation: absolute groundwater levels versus groundwater-level changes.
5. Deep learning evaluation using LSTM.
6. Spatiotemporal cross-validation strategies.
7. Ensemble evaluation using Random Forest and XGBoost.
8. District model optimization through temporal feature engineering, including lag features and rolling means.

## 8. Final Model Selection

Final model selection prioritized performance on the untouched test dataset and generalization capability.

- **Maharashtra State:** XGBoost demonstrated the strongest performance in capturing broad statewide climatic signals.
- **District Level:** Engineered temporal features combined with XGBoost significantly improved short-horizon predictions, while Random Forest provided the most stable performance at the six-month horizon.

## 9. Final Results

### Maharashtra State-Level Forecasting

| Forecast Horizon | Selected Model | Test R² | RMSE |
|---|---|---:|---:|
| +1 Month | XGBoost | 0.610 | 1.140 m |
| +3 Months | XGBoost | 0.550 | 1.310 m |
| +6 Months | Regularized XGBoost | 0.510 | 1.510 m |

### District-Level Forecasting

| Forecast Horizon | Selected Model | Test R² |
|---|---|---:|
| +1 Month | Optimized XGBoost | 0.5735 |
| +3 Months | Optimized XGBoost | 0.5071 |
| +6 Months | Random Forest | 0.5979 |

**Note:** State-level and district-level results come from different evaluation scopes and variance pools. Therefore, their performance metrics should not be directly compared.

## 10. System Architecture

GeoForecast follows a decoupled three-tier architecture:

1. **Data Processing and ML Pipeline (Offline):** Data preprocessing, feature engineering, model training, and evaluation.
2. **FastAPI Backend (Online):** REST API, database integration, and machine learning model serving.
3. **React Frontend:** Interactive dashboard for visualizing groundwater forecasts and model performance.

## 11. Backend Architecture

The backend is developed using FastAPI for high-performance API requests.

It utilizes a `PredictionService` that dynamically generates temporal features, including lag values and rolling averages, from historical database records before passing the required features to the trained machine learning models.

## 12. REST API

The application provides the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | System health status |
| GET | `/api/districts` | List of supported districts |
| GET | `/api/forecast/maharashtra?horizon={h}` | State-level groundwater forecast |
| GET | `/api/forecast/{district}?horizon={h}` | District-specific groundwater forecast |

## 13. PostgreSQL Database Schema

The PostgreSQL database contains the following primary tables:

- **districts:** Stores district geospatial metadata and boundaries.
- **monthly_observations:** Stores chronological features and groundwater observations for the state and individual districts.
- **model_metadata:** Stores selected features, hyperparameters, and model evaluation metrics.
- **forecasts:** Stores generated predictions for historical tracking and analysis.

## 14. Prediction Pipeline

The forecasting process follows these steps:

1. The client sends a forecast request to the backend.
2. The backend retrieves the latest historical observations from PostgreSQL.
3. The feature builder constructs the required chronological feature vector, including variables such as `Rainfall_Rolling_3M` and `Groundwater_Lag_1`.
4. The appropriate trained machine learning model generates the forecast.
5. The predicted groundwater level, expressed in meters below ground level (m bgl), is returned through the API.
6. The frontend displays the forecast to the user.

## 15. Frontend Architecture

The frontend is developed using React and styled with Tailwind CSS.

Key features include:

- Responsive, full-width overview dashboard.
- Interactive District Explorer with dynamic charts using Recharts.
- Interactive Leaflet and OpenStreetMap integration.
- Model Performance page displaying model evaluation metrics retrieved through the API.

## 16. Repository Structure

The repository is organized into two primary directories: `code/` and `documents/`.

```text
GeoForecast/
│
├── code/
│   ├── backend/             # FastAPI application and PostgreSQL integration
│   ├── frontend/            # React frontend application
│   ├── data/                # Raw and processed datasets
│   ├── models/              # Trained ML models and metadata
│   ├── notebooks/           # Exploratory data analysis notebooks
│   ├── reports/             # Experiment results and data quality logs
│   ├── src/                 # ML pipelines and feature engineering
│   ├── requirements.txt     # Python dependencies
│   ├── create_db.py         # Database initialization
│   ├── count_rows.py
│   ├── setup_final_models.py
│   ├── setup_production.py
│   ├── test_api.py
│   ├── validate_production.py
│   └── verify_db.py
│
├── documents/
│   ├── project_report.pdf
│   ├── research_paper.pdf
│   ├── literature_review.pdf
│   ├── presentation.pptx
│   └── other_project_documents/
│
├── .env.example
├── .gitignore
├── LICENSE
└── README.md
```

*Note: The files shown are representative. The actual repository structure may contain additional files and directories.*

## 17. Installation

### Prerequisites

- Python 3.10 or later (subject to project dependency compatibility).
- Node.js and npm.
- PostgreSQL.
- Git.

### Step 1: Clone the Repository

```bash
git clone https://github.com/moksh2209/GeoForecast.git
cd GeoForecast
```

### Step 2: Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Python Dependencies

```bash
pip install -r code/requirements.txt
```

### Step 4: Install Frontend Dependencies

```bash
cd code/frontend
npm install
```

## 18. Running Locally

### Step 1: Configure Environment Variables

Return to the repository root and configure the environment:

```bash
cd ../..
```

Copy `.env.example` to `.env` and configure the required PostgreSQL connection settings.

### Step 2: Initialize the Database

```bash
python code/create_db.py
```

### Step 3: Start the Backend

From the repository root:

```bash
python -m uvicorn backend.app.main:app --reload --app-dir code
```

### Step 4: Start the Frontend

Open a separate terminal:

```bash
cd code/frontend
npm run dev
```

The frontend and backend will be available at their respective development server addresses.

## 19. Scientific Assumptions

- Groundwater depth is measured in meters below ground level (m bgl). A higher value indicates deeper groundwater and therefore a lower water table.
- GRACE terrestrial water storage anomalies are assumed to have a linear or monotonic relationship with shallow aquifer changes in the study region.
- Historical observation well distributions are assumed to provide a representative sample of district-level groundwater conditions.

## 20. Limitations

- Unrecorded localized groundwater extraction, including unmonitored borewells, introduces uncertainty that cannot be fully captured through meteorological and satellite observations.
- Long-horizon (+6 month) predictions are constrained by the uncertainty associated with future monsoon conditions.
- Satellite observations have spatial and temporal resolution limitations that may affect localized groundwater estimates.
- Groundwater well observations may contain spatial sampling biases and missing records.

## 21. Future Scope

- Integration of high-resolution crop-sowing patterns and agricultural water demand.
- Real-time IoT sensor ingestion for continuous groundwater monitoring and forecast corrections.
- Expansion of the forecasting framework to neighboring Indian states.
- Integration of additional geospatial and hydrological datasets.
- Further optimization of district-level forecasting models.

## 22. Documentation

Project-related documentation, research materials, reports, and presentations are maintained separately in the `documents/` directory.

This separation keeps the source code organized while making technical and academic project materials easy to access.

## 23. License

This project is distributed under the license specified in the root-level `LICENSE` file.
