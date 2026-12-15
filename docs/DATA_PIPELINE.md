# NeuroTwin-AI Phase 1: Data, Preprocessing & Feature Pipeline

## 1. Dataset Acquisition & Registry (`src/data/`)

- `DatasetAcquirer` (`src/data/acquisition.py`):
  - Checks if `primary_file` already exists in `data/raw/<subdir>/` to prevent duplicate downloads.
  - Streams remote archives/CSVs safely via `.part` staging files, verifies non-empty payloads and valid ZIP structures (with zip-slip path traversal protection), and supports `fallback_urls` and `mirror_base_url`.
  - Supports manual placement (`--manual-file`) for local CSV or ZIP archives.
  - Explicitly logs and registers `download_failed` or `manual_required` statuses in `data/metadata/dataset_manifest.json` — never silently skipping errors.
- `MetadataStore` (`src/data/metadata.py`) & `DatasetRegistry` (`src/data/dataset_registry.py`):
  - Computes deterministic SHA-256 checksums (`compute_sha256`), record counts, column counts, and column lists.
  - Standardizes raw formats on load (e.g., C-MAPSS whitespace-delimited 26-column text files mapped to `CMAPSS_COLUMNS` with causal `RUL = max(time_cycles) - time_cycles` per `unit_id` for training subsets).

## 2. Exploratory Data Analysis (`src/analysis/`)

- `EDAEngine` (`src/analysis/eda.py`) runs `statistics.py` and `visualization.py` to emit:
  - `reports/eda/<dataset>_eda_summary.json`
  - `reports/eda/<dataset>_eda_report.md`
  - `reports/eda/<dataset>/` plots: `sensor_distributions.png`, `sensor_boxplots.png`, `correlation_heatmap.png`, `target_distribution.png`, `pairwise_relationships.png`, plus `sensor_trends.png` and `interactive_sensor_trend.html` for time-series datasets.

## 3. Leakage-Free Preprocessing (`src/preprocessing/`)

The `PreprocessingPipeline` executes five strictly ordered stages:
1. **Structural Cleaning (`SensorDataCleaner.clean_structural`):** Datetime parsing (if applicable), numeric coercion, `+/-inf` replacement with `NaN`, exact deduplication, and deterministic mergesort by `[entity_id, time_column]`. Persists `data/interim/<dataset>/<dataset>_interim.parquet`.
2. **Splitting (`DatasetSplitter.split`):**
   - `ai4i`: Stratified train/val/test split (70% / 10% / 20%) on `Machine failure`.
   - `cmapss`: `group_time` split (`GroupShuffleSplit` on `unit_id`), guaranteeing zero engine overlap across splits.
   - `chronological`: Temporal prefix/middle/suffix split for single-stream time-series.
3. **Train-Fitted Imputation & Outlier Handling:** `SensorDataCleaner.fit(train)` computes medians/means and IQR/Z-score fences solely on `train`. `transform` applies intra-entity forward-fill + fallback train median, and adds `<sensor>__is_outlier` flag columns (default `outlier_treatment: "flag"` preserves extreme fault readings).
4. **Train-Fitted Scaling & Encoding (`SensorFeatureTransformer`):** Fits `StandardScaler` / `MinMaxScaler` / `RobustScaler` and `OneHotEncoder(handle_unknown="ignore")` / `OrdinalEncoder` strictly on `train`.
5. **Persistence:** Writes `train.parquet`, `val.parquet`, `test.parquet`, and `preprocessing_summary.json` under `data/processed/<dataset>/`.

## 4. Causal Time-Series Feature Engineering (`src/features/`)

`FeatureEngineeringPipeline` runs independently per split (`--use-processed-splits`) or on a supplied DataFrame, preserving entity boundaries (`unit_id` when `nunique < len(df)`) and causal temporal order:

| Feature Group | Module | Mathematical Definition | Leakage / Boundary Handling |
| --- | --- | --- | --- |
| Rolling Mean / Std / Var / Min / Max | `rolling_features.py` | Computed over causal trailing window `[t - w + 1, t]` | `min_periods=1`; single-point `std`/`var` filled with `0.0`; `has_full_window` indicator added |
| Rolling Linear Trend | `rolling_features.py` | Vectorized OLS slope over local window index `0..w-1` | Strictly window-local via `sliding_window_view`; zero future access |
| Exponential Moving Average | `rolling_features.py` | $EMA_t = \alpha x_t + (1-\alpha) EMA_{t-1}$ | `adjust=False` recursive causal filter |
| Diff & Rate of Change | `time_features.py` | $\Delta x_t = x_t - x_{t-1}$, $\text{ROC}_t = \Delta x_t / \Delta t_t$ | `0.0` at entity start `t=0` |
| Lag Features | `time_features.py` | $x_{t-k}$ for $k > 0$ within entity | Explicit `<col>__lag_<k>_imputed_flag` for initial $k$ rows |
| Vibration Indicators | `sensor_features.py` | RMS, Peak-to-Peak, Crest Factor ($\max|x|/\text{RMS}$), Unbiased Excess Kurtosis | Strictly window-local vectorized Fisher kurtosis |
| Domain Milling Physics | `sensor_features.py` | `temp_gradient_K`, `mechanical_power_W`, `overstrain_index_Nm_min` | Pointwise physical equations (when AI4I columns exist) |
