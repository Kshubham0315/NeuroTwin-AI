"""Train-only fitted scaling, categorical encoding, and sensor column selection."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler


class SensorFeatureTransformer:
    """Fits scalers and encoders exclusively on training splits to prevent data leakage."""

    def __init__(
        self,
        scaling_method: str = "standard",
        encoding_method: str = "onehot",
        drop_constant_columns: bool = False,
    ) -> None:
        self.scaling_method = scaling_method
        self.encoding_method = encoding_method
        self.drop_constant_columns = drop_constant_columns
        self.selected_numeric_cols: list[str] = []
        self.selected_categorical_cols: list[str] = []
        self.dropped_constant_cols: list[str] = []
        self._scaler: Any = None
        self._encoder: Any = None
        self._encoded_feature_names: list[str] = []
        self._is_fitted: bool = False

    def fit(
        self,
        train_df: pd.DataFrame,
        numeric_cols: list[str],
        categorical_cols: list[str],
    ) -> "SensorFeatureTransformer":
        """Fit scaler and encoder strictly on the training DataFrame."""
        avail_num = [c for c in numeric_cols if c in train_df.columns]
        if self.drop_constant_columns:
            self.dropped_constant_cols = [c for c in avail_num if train_df[c].nunique(dropna=True) <= 1]
            self.selected_numeric_cols = [c for c in avail_num if c not in self.dropped_constant_cols]
        else:
            self.dropped_constant_cols = []
            self.selected_numeric_cols = avail_num

        self.selected_categorical_cols = [c for c in categorical_cols if c in train_df.columns]

        if self.selected_numeric_cols and self.scaling_method != "none":
            if self.scaling_method == "minmax":
                self._scaler = MinMaxScaler()
            elif self.scaling_method == "robust":
                self._scaler = RobustScaler()
            else:
                self._scaler = StandardScaler()
            self._scaler.fit(train_df[self.selected_numeric_cols])

        if self.selected_categorical_cols and self.encoding_method != "none":
            if self.encoding_method == "ordinal":
                self._encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                self._encoder.fit(train_df[self.selected_categorical_cols].astype(str))
                self._encoded_feature_names = [f"{c}__encoded" for c in self.selected_categorical_cols]
            else:
                self._encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                self._encoder.fit(train_df[self.selected_categorical_cols].astype(str))
                self._encoded_feature_names = list(
                    self._encoder.get_feature_names_out(self.selected_categorical_cols)
                )

        self._is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform a DataFrame using the training-fitted scaler and encoder."""
        if not self._is_fitted:
            raise RuntimeError("SensorFeatureTransformer must be fitted on training data before transform().")

        work = df.copy()
        if work.empty:
            return work

        if self.dropped_constant_cols:
            work = work.drop(columns=[c for c in self.dropped_constant_cols if c in work.columns])

        if self._scaler is not None and self.selected_numeric_cols:
            scaled_vals = self._scaler.transform(work[self.selected_numeric_cols])
            for idx, col in enumerate(self.selected_numeric_cols):
                work[col] = scaled_vals[:, idx]

        if self._encoder is not None and self.selected_categorical_cols:
            encoded_vals = self._encoder.transform(work[self.selected_categorical_cols].astype(str))
            encoded_df = pd.DataFrame(encoded_vals, columns=self._encoded_feature_names, index=work.index)
            work = pd.concat([work.drop(columns=self.selected_categorical_cols), encoded_df], axis=1)

        return work

    def get_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable summary of fitted transformation parameters."""
        return {
            "scaling_method": self.scaling_method,
            "encoding_method": self.encoding_method,
            "selected_numeric_cols": self.selected_numeric_cols,
            "selected_categorical_cols": self.selected_categorical_cols,
            "dropped_constant_cols": self.dropped_constant_cols,
            "encoded_feature_names": self._encoded_feature_names,
        }
