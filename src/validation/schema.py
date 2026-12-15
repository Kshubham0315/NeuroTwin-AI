"""Lightweight schema validation for industrial DataFrames."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from src.validation.rules import ValidationRules


class ColumnSchemaResult(BaseModel):
    """Validation result for a single column."""

    column: str
    present: bool
    expected_kind: str
    actual_dtype: str | None = None
    valid_dtype: bool = True
    non_null_count: int = 0
    null_count: int = 0
    notes: str = ""


class SchemaValidationResult(BaseModel):
    """Aggregate schema check report."""

    passed: bool
    missing_required_columns: list[str] = Field(default_factory=list)
    unexpected_columns: list[str] = Field(default_factory=list)
    column_results: list[ColumnSchemaResult] = Field(default_factory=list)


class DataFrameSchemaValidator:
    """Validates DataFrame columns, dtypes, and structural invariants against ValidationRules."""

    def __init__(self, rules: ValidationRules) -> None:
        self.rules = rules

    def validate(self, df: pd.DataFrame) -> SchemaValidationResult:
        """Check column presence and expected numeric/categorical types."""
        cols = set(str(c) for c in df.columns)
        missing_required = [c for c in self.rules.required_columns if c not in cols]
        known = set(self.rules.required_columns) | set(self.rules.target_columns) | set(self.rules.numeric_columns)
        unexpected = sorted(c for c in cols if c not in known)

        column_results: list[ColumnSchemaResult] = []
        all_dtypes_valid = True

        for col in self.rules.numeric_columns:
            if col not in df.columns:
                column_results.append(
                    ColumnSchemaResult(
                        column=col,
                        present=False,
                        expected_kind="numeric",
                        valid_dtype=False,
                        notes="Column missing from DataFrame.",
                    )
                )
                continue
            series = df[col]
            is_num = bool(pd.api.types.is_numeric_dtype(series))
            if not is_num:
                # Check if values can be coerced cleanly
                coerced = pd.to_numeric(series, errors="coerce")
                non_na_orig = int(series.notna().sum())
                non_na_coerced = int(coerced.notna().sum())
                is_num = False
                notes = f"Non-numeric dtype ({series.dtype}); {non_na_orig - non_na_coerced} unparseable values."
                all_dtypes_valid = False
            else:
                notes = "OK"
            column_results.append(
                ColumnSchemaResult(
                    column=col,
                    present=True,
                    expected_kind="numeric",
                    actual_dtype=str(series.dtype),
                    valid_dtype=is_num,
                    non_null_count=int(series.notna().sum()),
                    null_count=int(series.isna().sum()),
                    notes=notes,
                )
            )

        for col in self.rules.categorical_columns:
            if col not in df.columns:
                column_results.append(
                    ColumnSchemaResult(
                        column=col,
                        present=False,
                        expected_kind="categorical",
                        valid_dtype=False,
                        notes="Categorical column missing from DataFrame.",
                    )
                )
                continue
            series = df[col]
            column_results.append(
                ColumnSchemaResult(
                    column=col,
                    present=True,
                    expected_kind="categorical",
                    actual_dtype=str(series.dtype),
                    valid_dtype=True,
                    non_null_count=int(series.notna().sum()),
                    null_count=int(series.isna().sum()),
                    notes="OK",
                )
            )

        passed = len(missing_required) == 0 and all_dtypes_valid
        return SchemaValidationResult(
            passed=passed,
            missing_required_columns=missing_required,
            unexpected_columns=unexpected,
            column_results=column_results,
        )

    def to_dict(self, result: SchemaValidationResult) -> dict[str, Any]:
        return result.model_dump(mode="json")
