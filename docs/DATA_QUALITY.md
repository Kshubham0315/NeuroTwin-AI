# NeuroTwin-AI Phase 1: Data Quality Intelligence

## 1. Purpose & Philosophy

Industrial sensor datasets frequently contain dead sensors, out-of-range spikes, non-monotonic timestamps, duplicate telemetry packets, and hidden target leakage. Blindly dropping rows or clipping outliers can erase early failure signatures.

The **Data Quality Engine** (`src/validation/data_quality.py`) performs **non-destructive diagnostics** first, producing:
- Machine-readable JSON reports (`reports/data_quality/<dataset>_quality_report.json`)
- Human-readable Markdown reports (`reports/data_quality/<dataset>_quality_report.md`)
- Actionable warnings and preprocessing recommendations
- A transparent, configurable **heuristic data quality score (0–100)**

> **Scientific Caveat:** The `heuristic_data_quality_score` measures **dataset hygiene** against configured schema and range rules. It is **not** a scientifically validated machine-health score, Remaining Useful Life indicator, or physical reliability metric.

---

## 2. Automated Checks

| Check | Module | What It Detects |
| --- | --- | --- |
| Schema & Dtype Validation | `src/validation/schema.py` | Missing required columns, unexpected columns, non-numeric or unparseable sensor columns |
| Missing Values | `src/validation/data_quality.py` | Total missing cell counts, dataset-wide percentage, and per-column breakdown |
| Duplicates | `src/validation/data_quality.py` | Exact duplicate rows and percentage |
| Infinite Values | `src/validation/data_quality.py` | `+inf` / `-inf` entries in numeric columns |
| Constant Columns | `src/validation/data_quality.py` | Zero-variance columns (`nunique <= 1`), e.g., flat sensors in C-MAPSS FD001 |
| Unexpected Categories | `src/validation/data_quality.py` | Categorical levels outside `allowed_categories` in `configs/pipeline.yaml` |
| Physical Range Violations | `src/validation/data_quality.py` | Readings outside configurable `(min, max)` operating envelopes (`sensor_ranges`) |
| Timestamp Integrity | `src/validation/data_quality.py` | Non-monotonic timestamps/cycles, duplicate timestamps, irregular step intervals per entity |
| Data Leakage & Contamination | `src/validation/data_quality.py` | Proxy ID correlation with target, co-occurring sub-mode target columns, exact row/entity overlap with reference splits |

---

## 3. Heuristic Scoring Rules (`ScoringWeights`)

Defined in `src/validation/rules.py` and initialized at 100.0 minus capped penalties:
- Missing values: up to `-25.0` (`missing_pct * 1.5`)
- Duplicate rows: up to `-15.0` (`duplicate_pct * 2.0`)
- Invalid dtypes: up to `-20.0` (`5.0` per invalid column)
- Infinite values: up to `-15.0` (`inf_pct * 5.0`)
- Constant columns: up to `-12.0` (`2.0` per constant column)
- Unexpected categories: up to `-10.0` (`3.0` per unexpected value)
- Physical range violations: up to `-15.0` (`range_violation_pct * 3.0`)
- Timestamp integrity issues: up to `-10.0` (non-monotonic `-6.0`, irregular `-4.0`)
- Leakage awareness flags: `-5.0` advisory deduction when leakage risks are flagged

---

## 4. Observed Phase 1 Findings (AI4I 2020)

- **Heuristic Data Quality Score:** `95.0 / 100`
- **Schema Passed:** `True` (10,000 × 14, 0 missing cells, 0 duplicates, 0 infinities, 0 constant columns, 0 range violations)
- **Flagged Risk (`-5.0`):** Failure sub-mode columns (`['TWF', 'HDF', 'PWF', 'OSF', 'RNF']`) are present alongside `Machine failure`, warning downstream pipelines to exclude sub-modes when predicting overall failure.
