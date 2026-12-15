"""Causal rolling-window and exponential moving average feature generators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def _rolling_slope_scalar(arr: np.ndarray) -> float:
    """Compute OLS linear slope over a short 1D window array (strictly causal)."""
    n = len(arr)
    if n < 2:
        return 0.0
    valid = ~np.isnan(arr)
    if valid.sum() < 2:
        return 0.0
    x = np.arange(n, dtype=float)[valid]
    y = arr[valid]
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))
    if denom == 0.0:
        return 0.0
    return float(np.sum(xc * (y - y.mean())) / denom)


def _causal_rolling_slope_series(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Vectorized strictly causal OLS rolling slope for a single entity series."""
    y = s.to_numpy(dtype=float, copy=False)
    n = len(y)
    out = np.zeros(n, dtype=float)
    if n < 2 or window < 2:
        return pd.Series(out, index=s.index)

    # Boundary prefix (strictly causal prefix slices)
    prefix_end = min(window - 1, n)
    for i in range(prefix_end):
        if i + 1 >= max(min_periods, 2):
            out[i] = _rolling_slope_scalar(y[: i + 1])

    if n >= window:
        win_view = sliding_window_view(y, window)
        if np.isnan(y).any():
            for idx in range(win_view.shape[0]):
                out[window - 1 + idx] = _rolling_slope_scalar(win_view[idx])
        else:
            x = np.arange(window, dtype=float)
            xc = x - x.mean()
            denom = float(np.sum(xc * xc))
            out[window - 1 :] = (win_view @ xc) / denom

    return pd.Series(out, index=s.index)


def generate_rolling_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    windows: list[int],
    ema_alphas: list[float] | None = None,
    entity_col: str | None = None,
    min_periods: int = 1,
    include_trend: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Generate causal rolling mean, std, var, min, max, trend, and EMA per entity."""
    work = df.copy()
    ema_alphas = ema_alphas or [0.2]
    catalog: list[dict[str, str]] = []
    new_cols: dict[str, pd.Series] = {}

    has_group = bool(entity_col and entity_col in work.columns)

    # Explicit indicator for initial windows with fewer observations than max(windows)
    max_w = max(windows) if windows else 1
    if has_group and entity_col:
        obs_rank = work.groupby(entity_col, sort=False).cumcount() + 1
    else:
        obs_rank = pd.Series(np.arange(1, len(work) + 1), index=work.index)
    new_cols["history_obs_count"] = obs_rank
    new_cols["has_full_window"] = (obs_rank >= max_w).astype(int)
    catalog.append({
        "feature": "history_obs_count",
        "formula": "count(t_i <= t) within entity",
        "interpretation": "Number of causal historical observations available up to current step.",
    })
    catalog.append({
        "feature": "has_full_window",
        "formula": f"1[history_obs_count >= {max_w}]",
        "interpretation": "Explicit flag indicating whether the largest rolling window has full history.",
    })

    for col in sensor_cols:
        if col not in work.columns:
            continue
        series = pd.to_numeric(work[col], errors="coerce")

        for w in windows:
            if has_group and entity_col:
                grouped = series.groupby(work[entity_col], sort=False)
                rmean = grouped.transform(lambda s: s.rolling(w, min_periods=min_periods).mean())
                rstd = grouped.transform(lambda s: s.rolling(w, min_periods=min_periods).std(ddof=1)).fillna(0.0)
                rvar = grouped.transform(lambda s: s.rolling(w, min_periods=min_periods).var(ddof=1)).fillna(0.0)
                rmin = grouped.transform(lambda s: s.rolling(w, min_periods=min_periods).min())
                rmax = grouped.transform(lambda s: s.rolling(w, min_periods=min_periods).max())
            else:
                roll = series.rolling(w, min_periods=min_periods)
                rmean = roll.mean()
                rstd = roll.std(ddof=1).fillna(0.0)
                rvar = roll.var(ddof=1).fillna(0.0)
                rmin = roll.min()
                rmax = roll.max()

            new_cols[f"{col}__roll_mean_{w}"] = rmean
            new_cols[f"{col}__roll_std_{w}"] = rstd
            new_cols[f"{col}__roll_var_{w}"] = rvar
            new_cols[f"{col}__roll_min_{w}"] = rmin
            new_cols[f"{col}__roll_max_{w}"] = rmax

            catalog.extend([
                {
                    "feature": f"{col}__roll_mean_{w}",
                    "formula": f"(1/k) * sum_{{i=t-w+1}}^{{t}} x_i (causal, min_periods={min_periods})",
                    "interpretation": f"Short-term baseline level of {col} over last {w} observations.",
                },
                {
                    "feature": f"{col}__roll_std_{w}",
                    "formula": f"sqrt(s^2_{{t-w+1:t}}) (ddof=1; 0.0 when k<2)",
                    "interpretation": f"Local volatility/noise amplitude of {col} over window {w}.",
                },
                {
                    "feature": f"{col}__roll_var_{w}",
                    "formula": f"s^2_{{t-w+1:t}} (ddof=1; 0.0 when k<2)",
                    "interpretation": f"Local dispersion energy of {col} over window {w}.",
                },
                {
                    "feature": f"{col}__roll_min_{w}",
                    "formula": f"min(x_{{t-w+1:t}})",
                    "interpretation": f"Causal lower envelope of {col} over window {w}.",
                },
                {
                    "feature": f"{col}__roll_max_{w}",
                    "formula": f"max(x_{{t-w+1:t}})",
                    "interpretation": f"Causal upper envelope of {col} over window {w}.",
                },
            ])

            if include_trend:
                if has_group and entity_col:
                    rtrend = series.groupby(work[entity_col], sort=False).transform(
                        lambda s: _causal_rolling_slope_series(s, w, min_periods)
                    )
                else:
                    rtrend = _causal_rolling_slope_series(series, w, min_periods)
                new_cols[f"{col}__roll_trend_{w}"] = rtrend.fillna(0.0)
                catalog.append({
                    "feature": f"{col}__roll_trend_{w}",
                    "formula": f"OLS slope of x_{{t-w+1:t}} vs local index",
                    "interpretation": f"Local degradation drift rate of {col} over window {w}.",
                })

        for alpha in ema_alphas:
            alpha_tag = str(alpha).replace(".", "_")
            if has_group and entity_col:
                ema = series.groupby(work[entity_col], sort=False).transform(
                    lambda s: s.ewm(alpha=alpha, adjust=False).mean()
                )
            else:
                ema = series.ewm(alpha=alpha, adjust=False).mean()
            new_cols[f"{col}__ema_{alpha_tag}"] = ema
            catalog.append({
                "feature": f"{col}__ema_{alpha_tag}",
                "formula": f"EMA_t = {alpha}*x_t + (1-{alpha})*EMA_{{t-1}} (causal)",
                "interpretation": f"Exponentially smoothed level of {col} emphasizing recent readings (alpha={alpha}).",
            })

    out = pd.concat([work, pd.DataFrame(new_cols, index=work.index)], axis=1)
    return out, catalog
