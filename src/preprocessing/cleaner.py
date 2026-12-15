"""Non-destructive sensor data cleaning, sorting, timestamp normalization, and outlier flagging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CleaningReport:
    """Audit trail of cleaning operations applied to a DataFrame."""

    initial_rows: int
    final_rows: int
    duplicates_removed: int = 0
    infinities_replaced: int = 0
    missing_values_imputed: int = 0
    outlier_flags_added: int = 0
    outliers_clipped: int = 0
    sorted_by: list[str] = field(default_factory=list)


class SensorDataCleaner:
    """Applies deterministic, leakage-safe cleaning and outlier flagging."""

    def __init__(
        self,
        missing_strategy: str = "median",
        drop_duplicates: bool = True,
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
        outlier_treatment: str = "flag",
        entity_col: str | None = None,
        time_col: str | None = None,
    ) -> None:
        self.missing_strategy = missing_strategy
        self.drop_duplicates = drop_duplicates
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        self.outlier_treatment = outlier_treatment
        self.entity_col = entity_col
        self.time_col = time_col
        self._impute_values: dict[str, float] = {}
        self._outlier_bounds: dict[str, tuple[float, float]] = {}

    def clean_structural(
        self,
        df: pd.DataFrame,
        numeric_cols: list[str],
    ) -> tuple[pd.DataFrame, CleaningReport]:
        """Perform row-local cleaning (dtypes, infinities, sorting, duplicates) before splitting."""
        work = df.copy()
        initial_rows = len(work)

        # Normalize timestamp column if non-numeric datetime strings
        if self.time_col and self.time_col in work.columns:
            if not pd.api.types.is_numeric_dtype(work[self.time_col]):
                parsed = pd.to_datetime(work[self.time_col], errors="coerce")
                if parsed.notna().sum() > 0:
                    work[self.time_col] = parsed

        # Coerce numeric sensor/operational columns
        inf_replaced = 0
        for col in numeric_cols:
            if col in work.columns:
                work[col] = pd.to_numeric(work[col], errors="coerce")
                arr = work[col].to_numpy(dtype=float, copy=False)
                inf_mask = np.isinf(arr)
                if inf_mask.any():
                    inf_replaced += int(inf_mask.sum())
                    work.loc[inf_mask, col] = np.nan

        dups_removed = 0
        if self.drop_duplicates:
            before = len(work)
            work = work.drop_duplicates().reset_index(drop=True)
            dups_removed = before - len(work)

        # Sort by entity and time to preserve temporal alignment
        sort_cols = [c for c in [self.entity_col, self.time_col] if c and c in work.columns]
        if sort_cols:
            work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        report = CleaningReport(
            initial_rows=initial_rows,
            final_rows=len(work),
            duplicates_removed=dups_removed,
            infinities_replaced=inf_replaced,
            sorted_by=sort_cols,
        )
        return work, report

    def fit(self, train_df: pd.DataFrame, sensor_cols: list[str]) -> "SensorDataCleaner":
        """Learn imputation statistics and outlier bounds ONLY from training data."""
        self._impute_values = {}
        self._outlier_bounds = {}

        for col in sensor_cols:
            if col not in train_df.columns:
                continue
            series = pd.to_numeric(train_df[col], errors="coerce").dropna()
            if series.empty:
                self._impute_values[col] = 0.0
                continue

            if self.missing_strategy == "mean":
                self._impute_values[col] = float(series.mean())
            else:
                self._impute_values[col] = float(series.median())

            if self.outlier_method == "iqr":
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    self._outlier_bounds[col] = (
                        q1 - self.outlier_threshold * iqr,
                        q3 + self.outlier_threshold * iqr,
                    )
            elif self.outlier_method == "zscore":
                mean = float(series.mean())
                std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
                if std > 0:
                    self._outlier_bounds[col] = (
                        mean - self.outlier_threshold * std,
                        mean + self.outlier_threshold * std,
                    )
        return self

    def transform(self, df: pd.DataFrame, sensor_cols: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
        """Apply learned imputation and outlier flagging/treatment to a split."""
        work = df.copy()
        imputed_count = 0
        flags_added = 0
        clipped_count = 0

        # Missing value handling
        if self.missing_strategy == "drop":
            before = len(work)
            work = work.dropna(subset=[c for c in sensor_cols if c in work.columns]).reset_index(drop=True)
            imputed_count = before - len(work)
        elif self.missing_strategy != "none":
            if self.missing_strategy == "ffill_median":
                if self.entity_col and self.entity_col in work.columns:
                    for col in sensor_cols:
                        if col in work.columns and work[col].isna().any():
                            before_na = int(work[col].isna().sum())
                            work[col] = work.groupby(self.entity_col, sort=False)[col].ffill()
                            after_na = int(work[col].isna().sum())
                            imputed_count += before_na - after_na
                else:
                    for col in sensor_cols:
                        if col in work.columns and work[col].isna().any():
                            before_na = int(work[col].isna().sum())
                            work[col] = work[col].ffill()
                            imputed_count += before_na - int(work[col].isna().sum())

            for col in sensor_cols:
                if col in work.columns and work[col].isna().any():
                    na_cnt = int(work[col].isna().sum())
                    fill_val = self._impute_values.get(col, 0.0)
                    work[col] = work[col].fillna(fill_val)
                    imputed_count += na_cnt

        # Outlier flagging and optional clipping
        if self.outlier_treatment in {"flag", "clip"}:
            for col in sensor_cols:
                if col not in work.columns or col not in self._outlier_bounds:
                    continue
                low, high = self._outlier_bounds[col]
                mask = (work[col] < low) | (work[col] > high)
                flag_col = f"{col}__is_outlier"
                work[flag_col] = mask.astype(int)
                flags_added += int(mask.sum())
                if self.outlier_treatment == "clip" and mask.any():
                    clipped_count += int(mask.sum())
                    work[col] = work[col].clip(lower=low, upper=high)

        metrics: dict[str, Any] = {
            "missing_values_handled": imputed_count,
            "outlier_flags_triggered": flags_added,
            "outliers_clipped": clipped_count,
        }
        return work, metrics
