# Air Traffic Safety Data Pipeline Explanation

## Overview
This project implements a **rare event prediction system** for air traffic safety that predicts low-frequency, high-impact events (near-misses, severe turbulence, system anomalies) using flight telemetry and weather data.

---

## Data Pipeline Stages

### **Stage 1: Data Collection & Ingestion**

#### 1.1 Data Sources
The system can collect data from multiple sources:

**A. Synthetic Data Generation** (`src/air_safety/data/synthetic.py`)
- Generates realistic flight telemetry data for demonstration/testing
- Creates 8,000+ synthetic flights with:
  - Flight identifiers (flight_id, aircraft_type, aircraft_age)
  - Telemetry aggregates (altitude_std, speed_std, vertical_rate_max, engine_temp_max, fuel_flow_mean)
  - Weather features (turbulence_index, storm_severity, icing_risk, wind_shear)
  - Temporal features (departure_hour, is_night)
  - Target variable (event_flag) - ~2% rare event rate

**B. Real-time Data Sources** (`src/air_safety/data/sources.py`)
- **OpenSky Network API**: Fetches live aircraft states (position, altitude, velocity, heading)
- **METAR Weather Data**: Fetches airport weather reports from NOAA Aviation Weather Center
- Data is fetched via REST APIs and parsed into structured DataFrames

#### 1.2 Data Merging (`src/air_safety/data/ingest.py`)
- Combines telemetry and weather data sources
- Merges on common keys (e.g., flight_id, timestamp)
- Handles missing data with left joins

**Output**: Combined dataset with flight telemetry + weather features + target labels

---

### **Stage 2: Feature Engineering** (`src/air_safety/features/engineer.py`)

#### 2.1 Derived Features
Creates new features from existing ones:
- `altitude_std_per_km`: Normalized altitude variance by route length
- `speed_var_x_vert`: Interaction between speed variance and vertical rate
- `wx_combined`: Combined weather severity index

#### 2.2 Preprocessing Pipeline
Builds a `ColumnTransformer` that handles:
- **Numeric features**: StandardScaler (mean=0, std=1)
- **Binary features**: Pass-through (e.g., is_night)
- **Categorical features**: OneHotEncoder (e.g., aircraft_type → A320, B737, A350, B787)

**Output**: Preprocessed feature matrix ready for model training

---

### **Stage 3: Model Training** (`src/air_safety/models/train.py`)

#### 3.1 Data Preparation
- **Train/Test Split**: 80/20 split with stratification (preserves rare event distribution)
- **Feature Engineering**: Applies derived features
- **Preprocessing**: Fits preprocessor on training data, transforms both train/test

#### 3.2 Model Selection & Training
Supports multiple algorithms:

**A. XGBoost** (default)
- Gradient boosting for rare events
- Handles class imbalance via `scale_pos_weight` (auto-calculated)
- Hyperparameters: n_estimators=400, max_depth=5, learning_rate=0.05

**B. Logistic Regression**
- Class-weighted loss for imbalanced data
- L2 regularization

#### 3.3 Handling Imbalanced Data
- **Class Weighting**: Automatically balances positive/negative class weights
- **SMOTE** (optional): Synthetic Minority Oversampling Technique
- **Probability Calibration**: Uses Isotonic (XGBoost) or Sigmoid (LR) calibration to improve probability estimates

#### 3.4 Model Evaluation
- **Metrics**: Precision, Recall, F1-score, ROC-AUC, PR-AUC
- **Visualizations**: ROC curve, Precision-Recall curve, Calibration curve
- **Artifacts Saved**:
  - Trained model (model_xgb.json or pickle)
  - Preprocessor (preprocessor.pkl)
  - Feature metadata (feature_meta.json)

**Output**: Trained model + preprocessing pipeline saved to `artifacts/` directory

---

### **Stage 4: Real-time Scoring** (`src/air_safety/models/score.py`)

#### 4.1 Data Loading
- Loads trained model and preprocessor from artifacts
- Can score new flight data in batch mode

#### 4.2 Scoring Process
1. **Feature Engineering**: Applies same derived features as training
2. **Preprocessing**: Transforms new data using saved preprocessor
3. **Prediction**: Generates risk probabilities (0-1) for each flight
4. **Risk Classification**: 
   - High risk: ≥ 0.5 (configurable)
   - Medium risk: ≥ 0.2 (configurable)
   - Low risk: < 0.2

**Output**: Risk scores for each flight

---

### **Stage 5: Real-time Monitoring Dashboard** (`dashboard/app.py`)

#### 5.1 Data Fetching (Real-time)
- **Primary**: Fetches live data from OpenSky API (every 10 seconds)
- **Enrichment**: Optionally fetches METAR weather data for specific airports
- **Fallback**: Uses cached data or synthetic data if APIs unavailable

#### 5.2 Data Transformation for Scoring
- Maps OpenSky aircraft states to model feature schema:
  - Extracts: altitude, speed, vertical rate, position
  - Derives: departure_hour, is_night
  - Enriches with weather indices from METAR (if available)
  - Applies default values for missing features (aircraft_age, route_len, etc.)

#### 5.3 Scoring & Visualization
- **Scoring**: Applies trained model to live flight data
- **KPIs**: Displays high-risk flight count, mean risk, ROC-AUC, PR-AUC
- **Visualizations**:
  - Risk distribution histogram
  - Weather vs. turbulence scatter plot
  - Geographic map of flights colored by risk
  - Evaluation curves (if labels available)
  - Top 20 highest-risk flights table

#### 5.4 Data Persistence
- Saves latest scored data to `artifacts/live/latest_scored.csv`
- Saves top flights to `artifacts/live/top_flights.csv`
- Caches OpenSky states for fallback

**Output**: Interactive web dashboard at `http://127.0.0.1:8050`

---

## Complete Pipeline Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    DATA COLLECTION                          │
├─────────────────────────────────────────────────────────────┤
│  Synthetic Data  │  OpenSky API  │  METAR Weather          │
│  (Training)      │  (Real-time)   │  (Real-time)            │
└──────────┬──────────────┬──────────────┬────────────────────┘
           │              │              │
           └──────────────┴──────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                    DATA MERGING                             │
│  Combine telemetry + weather + labels                       │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                 FEATURE ENGINEERING                         │
│  • Derived features (ratios, interactions)                  │
│  • Preprocessing (scaling, encoding)                        │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    MODEL TRAINING                           │
│  • Train/Test Split (80/20)                                │
│  • XGBoost or Logistic Regression                           │
│  • Class weighting for imbalanced data                      │
│  • Probability calibration                                  │
│  • Evaluation metrics & curves                              │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    ARTIFACTS SAVED                          │
│  • model_xgb.json (trained model)                           │
│  • preprocessor.pkl (feature transformer)                    │
│  • feature_meta.json (feature metadata)                     │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  REAL-TIME SCORING                          │
│  • Fetch live OpenSky data                                  │
│  • Map to feature schema                                    │
│  • Apply preprocessing                                      │
│  • Generate risk scores                                     │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    DASHBOARD                                │
│  • Risk visualization                                       │
│  • Geographic map                                           │
│  • Top high-risk flights                                    │
│  • Real-time updates (10s intervals)                        │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Technical Concepts

### 1. **Rare Event Prediction**
- Target events occur ~2% of the time (highly imbalanced)
- Uses PR-AUC (Precision-Recall AUC) as primary metric (better than ROC-AUC for imbalanced data)
- Class weighting and SMOTE help model learn from rare positive examples

### 2. **Feature Engineering Strategy**
- **Aggregates**: Summarizes time-series telemetry (std, max, mean)
- **Derived Features**: Creates domain-relevant ratios and interactions
- **Weather Integration**: Combines multiple weather indices into risk signals

### 3. **Model Calibration**
- Raw model probabilities may not be well-calibrated
- Calibration ensures predicted probabilities match observed frequencies
- Critical for setting reliable risk thresholds

### 4. **Real-time Architecture**
- Batch scoring (not true streaming, but periodic updates)
- Designed to be streaming-ready (can be extended to Kafka/Spark Streaming)
- Fallback mechanisms ensure dashboard always has data

---

## Configuration (`config.yaml`)

The pipeline is configured via YAML:
- **Paths**: Where to save models, data, artifacts
- **Training**: Model type, hyperparameters, test split
- **Thresholds**: Risk classification cutoffs
- **Real-time**: OpenSky credentials, bounding box, METAR station

---

## Usage Workflow

1. **Generate Training Data**: `python scripts/train_model.py --generate_synthetic`
2. **Train Model**: `python scripts/train_model.py --model xgb`
3. **Run Dashboard**: `python scripts/run_dashboard.py`
4. **Collect Real Data** (optional): `python scripts/collect_data.py --opensky_user USER --opensky_pass PASS`

---

## Summary for Presentation

**"This project implements an end-to-end machine learning pipeline for predicting rare air traffic safety events. The pipeline:**
1. **Collects** flight telemetry and weather data (synthetic or real-time APIs)
2. **Engineers** features that capture flight anomalies and weather severity
3. **Trains** models (XGBoost/Logistic Regression) with special handling for imbalanced rare events
4. **Scores** live flights in real-time to identify high-risk situations
5. **Visualizes** results in an interactive dashboard for air traffic controllers

**The system is production-ready with proper preprocessing pipelines, model calibration, and real-time data integration."**

