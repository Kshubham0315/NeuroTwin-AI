# NeuroTwin-AI

An Explainable AI-powered Predictive Maintenance and Digital Twin Platform.

> **Current Status:** **Phase 1 Complete** — Industrial Sensor Data Intelligence Foundation (Dataset Acquisition & Registry, Automated EDA, Data Quality Intelligence, Leakage-Free Preprocessing, Causal Time-Series Feature Engineering, LangGraph Data Intelligence Agent, CLI, and Automated Tests).

---


## Architecture & Capabilities (Phase 1)

- **Dataset Acquisition & Registry (`src/data/`):** Reproducible downloads from official/documented sources with SHA-256 verification, manual archive/CSV ingestion, duplicate prevention, and `data/metadata/dataset_manifest.json`. Raw files in `data/raw/` are never overwritten.
- **Automated EDA (`src/analysis/`):** Generates descriptive statistics, missingness, duplicate/unique analysis, IQR & Z-score outliers, target distributions, Pearson correlations, time-series trajectory trends, PNG plots (Matplotlib/Seaborn), interactive HTML trend charts (Plotly), and JSON + Markdown reports under `reports/eda/`.
- **Data Quality Intelligence (`src/validation/`):** Non-destructive schema validation, physical range checks, constant/infinite detection, timestamp monotonicity & interval checks, leakage & contamination checks, and documented heuristic data-hygiene scoring under `reports/data_quality/`.
- **Leakage-Free Preprocessing (`src/preprocessing/`):** Stratified, group-aware (`unit_id`), and chronological splits; train-only fitted imputation, outlier flagging/clipping, scalers, and encoders saved as Parquet splits under `data/processed/`.
- **Causal Sensor Feature Engineering (`src/features/`):** Strictly causal rolling statistics (mean, std, var, min, max, vectorized OLS trend), EMA, diffs, rate of change, positive lags with explicit boundary indicators, vibration statistical indicators (RMS, peak-to-peak, crest factor, window-local kurtosis), and domain physics features under `data/features/`.
- **Data Intelligence Agent (`agents/data_intelligence/`):** LangGraph tool-using agent with 9 Pydantic-validated tools, provider abstraction (Groq or Gemini), execution logging (`logs/agent_executions.jsonl`), and non-hallucination guardrails.

---

## Installation (Windows / Python 3.10+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set an API key if you plan to run natural-language agent queries:

```ini
NEUROTWIN_LLM_PROVIDER=auto
GROQ_API_KEY=your_groq_key_here
# or
GEMINI_API_KEY=your_gemini_key_here
```

> All non-LLM commands (`datasets`, `eda`, `validate`, `preprocess`, `features`) run completely offline without API keys.

---

## CLI Usage

```powershell
# Dataset management
python main.py datasets list
python main.py datasets acquire --name ai4i
python main.py datasets acquire --name cmapss
python main.py datasets inspect --name ai4i

# Automated EDA & Data Quality
python main.py eda --dataset ai4i
python main.py eda --dataset cmapss
python main.py validate --dataset ai4i
python main.py validate --dataset cmapss

# Leakage-free Preprocessing & Causal Feature Engineering
python main.py preprocess --dataset ai4i
python main.py preprocess --dataset cmapss
python main.py features --dataset ai4i --use-processed-splits
python main.py features --dataset cmapss --use-processed-splits

# LangGraph Data Intelligence Agent (requires GROQ_API_KEY or GEMINI_API_KEY)
python main.py agent --query "Analyze the data quality of AI4I dataset"
```

---

## Testing

```powershell
python -m pytest -v
```

---

## Documentation

- [Dataset Research & Selection](docs/DATASET_RESEARCH.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Data, Preprocessing & Feature Pipeline](docs/DATA_PIPELINE.md)
- [Data Quality Intelligence](docs/DATA_QUALITY.md)
- [Data Intelligence Agent Design](docs/AGENT_DESIGN.md)
- [Phase 1 Completion Report](docs/PHASE_1_COMPLETION_REPORT.md)
