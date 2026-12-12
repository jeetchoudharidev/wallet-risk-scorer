# Member 3: AI/ML-Based Wallet Risk Scoring Engine

Risk scoring subsystem for a four-member automated cryptocurrency cyber-fraud tracing pipeline:
**Member 1** (Transaction Graph Analysis) → **Member 2** (Suspicious Intermediary Detection & Clustering) → **Member 3** (AI/ML Wallet Risk Scoring) → **Member 4** (Exchange/VASP Attribution).

## Architecture Overview
- **Elliptic++ Data Pipeline (`src/data_loader.py`, `src/synthetic_data.py`)**: Automatically loads real Elliptic++ CSVs from `data/raw/` (`wallets_features.csv` / `wallets_features_classes_combined.csv`, `wallets_classes.csv`, `AddrAddr_edgelist.csv`) or falls back to realistic synthetic Elliptic++-compatible CSVs in `data/synthetic/`. Enforces strict chronological splits (`train: 1–30`, `val: 31–39`, `test: 40–49`) and entity deduplication.
- **5-Family Feature Engineering (`src/feature_engineering.py`)**: Computes Volume & Value Flow, Activity & Counterparties, Temporal & Burstiness, Fee & Structuring, and Causal Graph Topology features with sentinel indicator flags, `log(x + 1)` transformation, and strictly train-only median imputation and `RobustScaler` fitting.
- **Model Tournament (`src/train_benchmark.py`)**: Benchmarks Logistic Regression (`LR`), Random Forest (`RF`), `XGBoost`, `LightGBM`, and a causal pure-PyTorch 2-layer `GCN`, selecting the winner strictly by **Validation PR-AUC**.
- **Validation-Only Calibration & Composite Score (`src/calibrate_and_score.py`)**: Cross-validates Isotonic vs. Platt scaling strictly on validation data, computes multi-source BFS proximity decay ($\gamma = 0.65$), and outputs a 0–100 composite risk score ($\alpha = 0.75$) mapped to `LOW`, `MEDIUM`, `HIGH`, and `CRITICAL` triage bands.
- **Investigator Explainability (`src/explain.py`)**: TreeSHAP local feature attributions translated into plain-English forensic risk drivers and narrative summaries.
- **FastAPI Service (`api/schemas.py`, `api/main.py`)**: Strict Pydantic v2 contracts exposing `GET /health`, `GET /api/v1/model_metrics`, `POST /api/v1/score_wallets` (M1/M2→M3→M4), and `POST /api/v1/score_victim_report` (direct raw victim transactions).
- **Forensic Dashboard (`dashboard/app.py`)**: Interactive Streamlit dashboard for tournament diagnostics, calibration curves, victim CSV upload & priority suspect queue, TreeSHAP waterfall charts, and local tracing subgraphs.

## Quickstart

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Dataset & Training
Download the official Elliptic++ Actors CSVs (`wallets_features.csv`, `wallets_classes.csv`, `AddrAddr_edgelist.csv`) from [`git-disl/EllipticPlusPlus`](https://github.com/git-disl/EllipticPlusPlus) into `data/raw/` (omitted from git due to GitHub's 100 MB file limit; synthetic fallback triggers automatically if `data/raw/` is empty), then run:
```bash
python -m src.train_benchmark
```
This saves the winning model (`XGBoost` on Elliptic++), calibrator (`isotonic`), scaler, imputer medians, feature schema, benchmark report, and global SHAP importances (~1.1 MB total) into `artifacts/`.

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch FastAPI & Streamlit Dashboard
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py
```
