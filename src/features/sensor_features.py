"""Domain-specific sensor interaction and vibration statistical indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import kurtosis as scipy_kurtosis


def _window_kurtosis_scalar(arr: np.ndarray) -> float:
    """Compute strictly window-local unbiased excess kurtosis (zero future leakage)."""
    valid = arr[~np.isnan(arr)]
    if len(valid) < 4 or np.std(valid) < 1e-12:
        return 0.0
    val = float(scipy_kurtosis(valid, fisher=True, bias=False))
    return 0.0 if np.isnan(val) else val


def _causal_rolling_kurtosis_series(s: pd.Series, window: int) -> pd.Series:
    """Vectorized strictly window-local unbiased Fisher excess kurtosis."""
    y = s.to_numpy(dtype=float, copy=False)
    n = len(y)
    out = np.zeros(n, dtype=float)
    if n < 4 or window < 4:
        return pd.Series(out, index=s.index)

    prefix_end = min(window - 1, n)
    for i in range(3, prefix_end):
        out[i] = _window_kurtosis_scalar(y[: i + 1])

    if n >= window:
        win_view = sliding_window_view(y, window)
        if np.isnan(y).any():
            for idx in range(win_view.shape[0]):
                out[window - 1 + idx] = _window_kurtosis_scalar(win_view[idx])
        else:
            diff = win_view - win_view.mean(axis=1, keepdims=True)
            m2 = np.mean(diff ** 2, axis=1)
            m4 = np.mean(diff ** 4, axis=1)
            valid_var = m2 > 1e-24
            g2 = np.zeros(len(m2), dtype=float)
            g2[valid_var] = (m4[valid_var] / (m2[valid_var] ** 2)) - 3.0
            # Fisher's unbiased correction matching scipy.stats.kurtosis(..., fisher=True, bias=False)
            w = float(window)
            unbiased = np.zeros(len(m2), dtype=float)
            unbiased[valid_var] = ((w + 1.0) * g2[valid_var] + 6.0) * (w - 1.0) / ((w - 2.0) * (w - 3.0))
            out[window - 1 :] = unbiased

    return pd.Series(out, index=s.index)


def generate_sensor_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    entity_col: str | None = None,
    vibration_window: int = 10,
    include_vibration_indicators: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Generate domain sensor ratios/deltas and causal vibration statistical indicators."""
    work = df.copy()
    has_group = bool(entity_col and entity_col in work.columns)
    new_cols: dict[str, pd.Series] = {}
    catalog: list[dict[str, str]] = []

    # Domain-specific AI4I mechanical & thermal physics features when columns exist
    if {"Air temperature [K]", "Process temperature [K]"}.issubset(work.columns):
        temp_diff = work["Process temperature [K]"] - work["Air temperature [K]"]
        new_cols["temp_gradient_K"] = temp_diff
        catalog.append({
            "feature": "temp_gradient_K",
            "formula": "T_process - T_air",
            "interpretation": "Thermal differential across milling process and ambient air; low gradient risks Heat Dissipation Failure.",
        })

    if {"Torque [Nm]", "Rotational speed [rpm]"}.issubset(work.columns):
        power_w = work["Torque [Nm]"] * (work["Rotational speed [rpm]"] * 2.0 * np.pi / 60.0)
        new_cols["mechanical_power_W"] = power_w
        catalog.append({
            "feature": "mechanical_power_W",
            "formula": "Torque * (2 * pi * RPM / 60)",
            "interpretation": "Estimated shaft mechanical power in Watts; governs Power Failure boundaries.",
        })

    if {"Torque [Nm]", "Tool wear [min]"}.issubset(work.columns):
        overstrain = work["Torque [Nm]"] * work["Tool wear [min]"]
        new_cols["overstrain_index_Nm_min"] = overstrain
        catalog.append({
            "feature": "overstrain_index_Nm_min",
            "formula": "Torque * Tool_wear",
            "interpretation": "Cumulative mechanical overstrain proxy linked to Overstrain Failure.",
        })

    # Causal vibration / signal statistical indicators (RMS, peak-to-peak, crest factor, kurtosis)
    if include_vibration_indicators:
        target_cols = sensor_cols[:6]  # Cap to first 6 sensors to prevent feature explosion on wide arrays
        for col in target_cols:
            if col not in work.columns:
                continue
            series = pd.to_numeric(work[col], errors="coerce")

            def _rms(s: pd.Series) -> pd.Series:
                return np.sqrt((s ** 2).rolling(vibration_window, min_periods=1).mean())

            def _ptp(s: pd.Series) -> pd.Series:
                r = s.rolling(vibration_window, min_periods=1)
                return r.max() - r.min()

            def _kurt(s: pd.Series) -> pd.Series:
                return _causal_rolling_kurtosis_series(s, vibration_window)

            if has_group and entity_col:
                grp = series.groupby(work[entity_col], sort=False)
                rms = grp.transform(_rms)
                ptp = grp.transform(_ptp)
                kurt = grp.transform(_kurt)
                peak = grp.transform(lambda s: s.abs().rolling(vibration_window, min_periods=1).max())
            else:
                rms = _rms(series)
                ptp = _ptp(series)
                kurt = _kurt(series)
                peak = series.abs().rolling(vibration_window, min_periods=1).max()

            crest = peak / rms.replace(0.0, np.nan)
            new_cols[f"{col}__rms_{vibration_window}"] = rms.fillna(0.0)
            new_cols[f"{col}__ptp_{vibration_window}"] = ptp.fillna(0.0)
            new_cols[f"{col}__crest_factor_{vibration_window}"] = crest.fillna(0.0)
            new_cols[f"{col}__kurtosis_{vibration_window}"] = kurt.fillna(0.0)

            catalog.extend([
                {
                    "feature": f"{col}__rms_{vibration_window}",
                    "formula": f"sqrt(mean(x^2)) over causal window {vibration_window}",
                    "interpretation": f"Root-mean-square energy indicator for {col}.",
                },
                {
                    "feature": f"{col}__ptp_{vibration_window}",
                    "formula": f"max(x) - min(x) over causal window {vibration_window}",
                    "interpretation": f"Peak-to-peak excursion amplitude for {col}.",
                },
                {
                    "feature": f"{col}__crest_factor_{vibration_window}",
                    "formula": f"max(|x|) / RMS over causal window {vibration_window}",
                    "interpretation": f"Impulsiveness/spikiness indicator sensitive to localized bearing/blade impacts in {col}.",
                },
                {
                    "feature": f"{col}__kurtosis_{vibration_window}",
                    "formula": f"Excess kurtosis over causal window {vibration_window}",
                    "interpretation": f"Tail heaviness / impulsive fault shock indicator for {col}.",
                },
            ])

    out = pd.concat([work, pd.DataFrame(new_cols, index=work.index)], axis=1)
    return out, catalog
