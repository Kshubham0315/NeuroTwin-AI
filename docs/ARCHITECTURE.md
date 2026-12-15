# NeuroTwin-AI Phase 1: System Architecture

## 1. Architectural Overview

Phase 1 establishes a modular, reproducible, configuration-driven **Industrial Sensor Data Intelligence Foundation**. Raw data is strictly immutable under `data/raw/`, while all intermediate, processed, engineered, report, and agent execution artifacts live in dedicated subdirectories.

```
NeuroTwin-AI/
├── configs/
│   ├── datasets.yaml              # Official dataset metadata, schemas, and download mirrors
│   └── pipeline.yaml              # Seed, cleaning, splitting, scaling, and window configs
├── data/
│   ├── raw/                       # Immutable acquired datasets (never overwritten)
│   ├── interim/                   # Structurally cleaned Parquet tables
│   ├── processed/                 # Leakage-free train/val/test Parquet splits
│   ├── features/                  # Causal engineered features + feature catalogs
│   └── metadata/                  # dataset_manifest.json + per-dataset JSON metadata
├── src/
│   ├── utils/                     # PathConfig, YAML loaders, centralized logging
│   ├── data/                      # DatasetAcquirer, DatasetRegistry, MetadataStore
│   ├── analysis/                  # EDAEngine, statistics, Matplotlib/Seaborn/Plotly plots
│   ├── validation/                # ValidationRules, DataFrameSchemaValidator, DataQualityEngine
│   ├── preprocessing/             # SensorDataCleaner, DatasetSplitter, SensorFeatureTransformer
│   └── features/                  # Causal rolling, lag/ROC, and vibration/domain features
├── agents/data_intelligence/      # LangGraph tool-using Data Intelligence Agent
├── reports/
│   ├── eda/                       # JSON + Markdown EDA summaries & visual plots
│   └── data_quality/              # JSON + Markdown validation reports & heuristic scores
├── tests/                         # Pytest suite with isolated synthetic fixtures
└── main.py                        # Typer + Rich CLI entrypoint
```

## 2. Core Design Principles

1. **Raw Data Immutability:** `DatasetAcquirer` writes to `data/raw/<dataset>/` and skips re-downloads unless `--force` is passed. All downstream stages read raw files read-only and write outputs to `interim/`, `processed/`, or `features/`.
2. **Leakage Prevention by Construction:**
   - Structural cleaning (`clean_structural`) runs only row-local operations before splitting.
   - `DatasetSplitter` separates `train`, `val`, and `test` using stratified, `group_time` (`unit_id` isolation), or chronological strategies.
   - Imputers, outlier fences, scalers, and categorical encoders fit **exclusively on `train`**.
   - Time-series features use strictly causal windows, positive lags, and intra-entity grouping.
3. **Configuration-Driven & Deterministic:** All hyperparameters, physical bounds, seeds, and window sizes live in `configs/pipeline.yaml` and `configs/datasets.yaml`.
4. **Provider-Agnostic Agentic Layer:** `agents/data_intelligence/agent.py` abstracts Groq and Gemini behind LangChain `BaseChatModel` so the LangGraph `StateGraph` works identically across providers.

## 3. Phase 2 Integration Interfaces

Phase 2 (ML Failure Prediction, LSTM RUL Estimation, Explainable AI, RAG, Digital Twin) can consume Phase 1 outputs directly via stable contracts:

- **Processed Splits:** `data/processed/<dataset>/{train,val,test}.parquet` + `preprocessing_summary.json`
- **Engineered Features:** `data/features/<dataset>/{train,val,test}_features.parquet` + `feature_catalog.json`
- **Programmatic APIs:** `DatasetRegistry`, `DataQualityEngine`, `PreprocessingPipeline`, `FeatureEngineeringPipeline`, and `DataIntelligenceAgent.run()` returning `AgentExecutionResponse`.
