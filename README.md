# Rare Event Prediction in Air Traffic Safety

This project predicts low-frequency, high-impact air traffic safety events (e.g., near-misses, severe turbulence, system anomalies) using historical telemetry and weather data, with support for real-time risk scoring and a dashboard.

## Features
- Data ingestion for flight telemetry and weather (with synthetic demo generator)
- Feature engineering (altitude variance, speed anomalies, weather severity, phase-of-flight)
- Rare event modeling (class-weighted Logistic Regression, XGBoost; optional Poisson for counts)
- Imbalanced learning support (class weighting, SMOTE)
- Evaluation (Precision/Recall/F1, ROC-AUC/PR-AUC, calibration, confusion matrix)
- Real-time-ish risk scoring module (batch now; streaming-ready)
- Plotly Dash dashboard for high-risk flights

## Quickstart

1) Create a virtual environment and install dependencies:
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Generate synthetic demo data:
```bash
python scripts/train_model.py --generate_synthetic
```

3) Train a model:
```bash
python scripts/train_model.py --model xgb --output_dir artifacts/
```

4) Run the dashboard:
```bash
python scripts/run_dashboard.py --artifacts_dir artifacts/
```
Open `http://127.0.0.1:8050` in your browser.

## Repository Layout
```
src/
  air_safety/
    config.py
    data/
      synthetic.py
      ingest.py
    features/
      engineer.py
    models/
      train.py
      score.py
    utils/
      metrics.py
dashboard/
  app.py
scripts/
  train_model.py
  run_dashboard.py
config.yaml
artifacts/           # created after training; stores model + encoders
data/                # optional: real data location; synthetic stored under artifacts/
```

## Configuration
Edit `config.yaml` to set default paths, model hyperparameters, and thresholds. CLI flags override config values.

## Notes on Rare Events
- Prefer PR-AUC and class-specific recall over accuracy.
- Use `scale_pos_weight` for XGBoost or class-weighted loss for linear models.
- Consider EVT for extreme-valued targets; for classification, EVT-derived thresholds can be explored as a post-processing step.

## License
MIT


