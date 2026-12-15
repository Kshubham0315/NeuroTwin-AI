# NeuroTwin-AI Phase 1: Dataset Research & Selection

## 1. Executive Summary & Selection Strategy

To build a rigorous, generalizable industrial predictive maintenance foundation in Phase 1, three benchmark datasets were investigated:

1. **AI4I 2020 Predictive Maintenance Dataset** — **Selected** as the primary structured tabular classification dataset.
2. **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset** — **Selected** as the primary multivariate time-series Remaining Useful Life (RUL) dataset.
3. **NASA IMS Bearing Run-to-Failure Dataset** — **Documented as an experimental high-frequency vibration dataset** with manual acquisition support (`data/raw/ims_bearing/`), deferred from automatic bulk download in Phase 1 due to multi-gigabyte archive size and snapshot-level signal decomposition requirements.

All statistics below for AI4I 2020 and NASA C-MAPSS were computed programmatically from the actual downloaded raw files in `data/raw/`.

---

## 2. Dataset Comparison Table

| Dimension | AI4I 2020 Predictive Maintenance | NASA C-MAPSS (FD001–FD004) | NASA IMS Bearing (Experimental) |
| --- | --- | --- | --- |
| **Source / Custodian** | UCI Machine Learning Repository (ID 601) | NASA Ames PCoE (Prognostics Data Repository) | Univ. of Cincinnati IMS / NASA Open Data |
| **Official Landing URL** | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/p/prognostics-center-of-excellence-data-set-repository/ | https://data.nasa.gov/dataset/ims-bearings |
| **Direct Download URL** | https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv | https://data.nasa.gov/docs/legacy/CMAPSSData.zip | https://data.nasa.gov/docs/legacy/IMS.zip |
| **License** | CC BY 4.0 | NASA Open Data / U.S. Government Public Domain | NASA Open Data / U.S. Government Public Domain |
| **Local Status** | Acquired (`data/raw/ai4i/ai4i2020.csv`) | Acquired (`data/raw/cmapss/`) | `manual_required` (documented fallback) |
| **Records (Programmatic)** | 10,000 rows | FD001: 20,631 train / 13,096 test; FD002: 53,759 / 33,991; FD003: 24,720 / 16,596; FD004: 61,249 / 41,214 | 3 test-to-failure sets (2,156 + 984 + 6,324 snapshot files; 20,480 samples/file) |
| **Columns / Channels** | 14 columns (2 IDs, 1 category, 5 sensors, 6 targets) | 26 raw columns (unit ID, cycle, 3 ops settings, 21 sensors) + derived `RUL` | Set 1: 8 channels; Sets 2 & 3: 4 channels (accelerometer X/Y or single-axis) |
| **Missing Values** | 0 (0.0%) | 0 (0.0% in FD001) | None documented in standard snapshots |
| **Time-Series Structure** | Sequential milling snapshots (`UDI` 1..10,000), no explicit timestamp | Multivariate run-to-failure engine trajectories (`unit_id`, `time_cycles`) | 20 kHz 1-sec vibration bursts every 10 minutes |
| **Targets / Labels** | Binary `Machine failure` (3.39% positive) + 5 modes (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) | Remaining Useful Life (`RUL` in cycles); `RUL_FD001..FD004.txt` for test | Run-to-failure bearing fault outcomes (inner race, outer race, roller) |
| **Phase 1 Role** | Primary tabular classification & failure-mode benchmark | Primary multivariate time-series & RUL feature benchmark | Experimental / future vibration ingestion |

---

## 3. Detailed Dataset Profiles

### 3.1 AI4I 2020 Predictive Maintenance Dataset

- **Source & License:** UCI Machine Learning Repository (Dataset ID 601), Matzka (2020), licensed under **CC BY 4.0**.
- **Equipment / Domain:** Synthetic milling machine telemetry designed to reflect real industrial failure physics.
- **Dimensions & Integrity:** Verified **10,000 records × 14 columns**, **0 missing cells**, **0 exact duplicate rows**, file size **522,048 bytes** (`ai4i2020.csv`).
- **Variables:**
  - **Identifiers:** `UDI` (1–10,000), `Product ID` (`L/M/H` prefix + serial).
  - **Categorical:** `Type` (`L`: 6,000 [60.0%], `M`: 2,997 [29.97%], `H`: 1,003 [10.03%]).
  - **Sensors (5):** `Air temperature [K]` (mean 300.00 K, std 2.00 K), `Process temperature [K]` (mean 310.01 K, std 1.48 K), `Rotational speed [rpm]` (mean 1538.78, std 179.28), `Torque [Nm]` (mean 39.99, std 9.97), `Tool wear [min]` (mean 107.95, std 63.65).
  - **Targets (6):** `Machine failure` (339 positive = 3.39%, imbalance ratio 28.50:1), plus failure sub-modes `TWF` (46), `HDF` (115), `PWF` (95), `OSF` (98), `RNF` (19).
- **Suitability & ML/DL Applications:** Ideal for tabular failure classification, class-imbalance handling, physics-informed feature engineering (thermal differential, mechanical power, torque-wear overstrain), and explainable AI (SHAP feature attribution in Phase 2).
- **Leakage Caution:** Sub-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and row-sequential `UDI` must be excluded from input features when predicting `Machine failure`.

### 3.2 NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset

- **Source & License:** NASA Ames Prognostics Center of Excellence (PCoE), Saxena et al. (PHM08). Public domain U.S. Government research data.
- **Equipment / Domain:** Simulated commercial turbofan engines (Commercial Modular Aero-Propulsion System Simulation) operating from initial unknown wear to failure.
- **Subsets (Verified Programmatically from Raw Files):**
  - **FD001:** 100 train trajectories (20,631 rows), 100 test trajectories (13,096 rows); 1 operating condition (sea level), 1 fault mode (HPC degradation).
  - **FD002:** 260 train trajectories (53,759 rows), 259 test trajectories (33,991 rows); 6 operating conditions, 1 fault mode (HPC degradation).
  - **FD003:** 100 train trajectories (24,720 rows), 100 test trajectories (16,596 rows); 1 operating condition, 2 fault modes (HPC + Fan degradation).
  - **FD004:** 249 train trajectories (61,249 rows), 248 test trajectories (41,214 rows); 6 operating conditions, 2 fault modes (HPC + Fan degradation). *(Note: raw file trajectory counts are 249 train / 248 test, whereas `readme.txt` transposes 248 / 249.)*
- **Variables:** `unit_id`, `time_cycles`, 3 operational settings (`op_setting_1..3`), and 21 sensor channels (`sensor_1..21`). In training trajectories, `RUL` is derived causally per `unit_id` as `max(time_cycles) - time_cycles`.
- **Suitability & ML/DL Applications:** Benchmark dataset for sequence modeling, causal rolling degradation indicators, group-aware train/validation/test splitting (`unit_id` isolation), and RUL regression in Phase 2.

### 3.3 NASA IMS Bearing Dataset (Experimental)

- **Source & License:** Center for Intelligent Maintenance Systems (IMS), University of Cincinnati, hosted via NASA Open Data Portal (Public Domain).
- **Equipment / Domain:** Four Rexnord ZA-2115 double-row bearings on a shaft at 2,000 RPM under 6,000 lbs radial load.
- **Structure:** Three run-to-failure experiments (`1st_test`: 2,156 files × 8 channels; `2nd_test`: 984 files × 4 channels; `3rd_test`: 6,324 files × 4 channels). Each file is a 1-second burst of 20,480 samples at 20 kHz.
- **Acquisition & Phase 1 Feasibility:** The archive exceeds 1 GB and consists of thousands of high-frequency waveform ASCII snapshots requiring FFT/spectral aggregation rather than tabular ingestion. Therefore, it is registered in `configs/datasets.yaml` with `manual_required` status and documented manual placement instructions (`data/raw/ims_bearing/`), while Phase 1 vibration statistical indicators (RMS, peak-to-peak, crest factor, kurtosis) are implemented in `src/features/sensor_features.py` ready for future ingestion.
