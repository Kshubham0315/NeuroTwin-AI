"""Causal lag, difference, and rate-of-change time-series feature generators."""

from __future__ import annotations

import pandas as pd


def generate_time_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    lag_steps: list[int],
    entity_col: str | None = None,
    time_col: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Generate causal lag features, first differences, and rate-of-change within entity groups."""
    work = df.copy()
    has_group = bool(entity_col and entity_col in work.columns)
    new_cols: dict[str, pd.Series] = {}
    catalog: list[dict[str, str]] = []

    if time_col and time_col in work.columns:
        t_num = pd.to_numeric(work[time_col], errors="coerce")
        if has_group and entity_col:
            dt = t_num.groupby(work[entity_col], sort=False).diff().fillna(1.0)
            rel_t = t_num - t_num.groupby(work[entity_col], sort=False).transform("min")
        else:
            dt = t_num.diff().fillna(1.0)
            rel_t = t_num - t_num.min()
        dt = dt.replace(0.0, 1.0)
        new_cols["elapsed_time_since_start"] = rel_t
        catalog.append({
            "feature": "elapsed_time_since_start",
            "formula": "t - min(t_entity)",
            "interpretation": "Operating duration elapsed since start of machine/unit trajectory.",
        })
    else:
        dt = pd.Series(1.0, index=work.index)

    for col in sensor_cols:
        if col not in work.columns:
            continue
        series = pd.to_numeric(work[col], errors="coerce")

        # First difference and causal rate of change (dx / dt)
        if has_group and entity_col:
            diff1 = series.groupby(work[entity_col], sort=False).diff()
        else:
            diff1 = series.diff()

        roc = diff1 / dt
        new_cols[f"{col}__diff_1"] = diff1.fillna(0.0)
        new_cols[f"{col}__rate_of_change"] = roc.fillna(0.0)
        catalog.extend([
            {
                "feature": f"{col}__diff_1",
                "formula": "x_t - x_{t-1} (0.0 at t=0)",
                "interpretation": f"Single-step change in {col}.",
            },
            {
                "feature": f"{col}__rate_of_change",
                "formula": "(x_t - x_{t-1}) / (t - t_{t-1}) (0.0 at t=0)",
                "interpretation": f"Instantaneous velocity/slope of {col} per unit time.",
            },
        ])

        for lag in lag_steps:
            if lag <= 0:
                raise ValueError(f"Lag step must be strictly positive to avoid future leakage; got {lag}.")
            if has_group and entity_col:
                lagged = series.groupby(work[entity_col], sort=False).shift(lag)
            else:
                lagged = series.shift(lag)
            # Explicit boundary fill indicator + backward-safe backfill only of initial observation value if needed
            missing_flag = lagged.isna().astype(int)
            new_cols[f"{col}__lag_{lag}"] = lagged.bfill() if len(lagged) > 0 else lagged
            new_cols[f"{col}__lag_{lag}_imputed_flag"] = missing_flag
            catalog.append({
                "feature": f"{col}__lag_{lag}",
                "formula": f"x_{{t-{lag}}} within entity (boundary filled with earliest known value + imputed_flag)",
                "interpretation": f"Historical value of {col} {lag} step(s) earlier.",
            })

    out = pd.concat([work, pd.DataFrame(new_cols, index=work.index)], axis=1)
    return out, catalog
