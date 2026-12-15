"""Leakage-free dataset splitting strategies (stratified, group-aware, and chronological)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split


@dataclass
class SplitResult:
    """Container for train, validation, and test splits with provenance metadata."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    strategy: str


class DatasetSplitter:
    """Splits datasets while preserving entity boundaries and temporal ordering."""

    def __init__(
        self,
        strategy: str = "stratified",
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_seed: int = 42,
        entity_col: str | None = None,
        time_col: str | None = None,
        target_col: str | None = None,
    ) -> None:
        self.strategy = strategy
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        self.entity_col = entity_col
        self.time_col = time_col
        self.target_col = target_col

    def split(self, df: pd.DataFrame) -> SplitResult:
        """Split a DataFrame into train, val, and test without leakage."""
        if len(df) < 10:
            raise ValueError(f"Dataset too small ({len(df)} rows) to split reliably.")

        if self.strategy == "group_time" and self.entity_col and self.entity_col in df.columns:
            return self._group_split(df)

        if self.strategy == "chronological":
            return self._chronological_split(df)

        return self._stratified_or_random_split(df)

    def _group_split(self, df: pd.DataFrame) -> SplitResult:
        """Split by entity/machine ID so no entity appears in both train and test/val."""
        groups = df[self.entity_col]
        n_groups = int(groups.nunique())
        if n_groups < 3:
            return self._chronological_split(df)

        gss_test = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.random_seed)
        train_val_idx, test_idx = next(gss_test.split(df, groups=groups))
        train_val = df.iloc[train_val_idx].reset_index(drop=True)
        test = df.iloc[test_idx].reset_index(drop=True)

        if self.val_size > 0 and train_val[self.entity_col].nunique() >= 2:
            rel_val = min(0.5, self.val_size / max(1.0 - self.test_size, 1e-6))
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=self.random_seed)
            tr_idx, val_idx = next(gss_val.split(train_val, groups=train_val[self.entity_col]))
            train = train_val.iloc[tr_idx].reset_index(drop=True)
            val = train_val.iloc[val_idx].reset_index(drop=True)
        else:
            train = train_val
            val = df.iloc[0:0].copy()

        return SplitResult(train=train, val=val, test=test, strategy="group_time")

    def _chronological_split(self, df: pd.DataFrame) -> SplitResult:
        """Split strictly by temporal order (earliest -> train, middle -> val, latest -> test)."""
        work = df.sort_values(self.time_col, kind="mergesort").reset_index(drop=True) if (
            self.time_col and self.time_col in df.columns
        ) else df.reset_index(drop=True)

        n = len(work)
        n_test = max(1, int(round(n * self.test_size)))
        n_val = max(0, int(round(n * self.val_size)))
        n_train = n - n_test - n_val
        if n_train < 1:
            n_train = max(1, n - n_test)
            n_val = 0

        train = work.iloc[:n_train].reset_index(drop=True)
        val = work.iloc[n_train : n_train + n_val].reset_index(drop=True)
        test = work.iloc[n_train + n_val :].reset_index(drop=True)
        return SplitResult(train=train, val=val, test=test, strategy="chronological")

    def _stratified_or_random_split(self, df: pd.DataFrame) -> SplitResult:
        """Stratified split when target has >=2 classes with enough members, else random."""
        strat = None
        if (
            self.target_col
            and self.target_col in df.columns
            and df[self.target_col].nunique(dropna=True) <= 20
        ):
            counts = df[self.target_col].value_counts()
            if counts.min() >= 3:
                strat = df[self.target_col]

        train_val, test = train_test_split(
            df,
            test_size=self.test_size,
            random_state=self.random_seed,
            stratify=strat,
        )
        train_val = train_val.reset_index(drop=True)
        test = test.reset_index(drop=True)

        if self.val_size > 0 and len(train_val) >= 4:
            rel_val = min(0.5, self.val_size / max(1.0 - self.test_size, 1e-6))
            strat_tv = None
            if strat is not None:
                counts_tv = train_val[self.target_col].value_counts()
                if counts_tv.min() >= 2:
                    strat_tv = train_val[self.target_col]
            train, val = train_test_split(
                train_val,
                test_size=rel_val,
                random_state=self.random_seed,
                stratify=strat_tv,
            )
            train = train.reset_index(drop=True)
            val = val.reset_index(drop=True)
        else:
            train = train_val
            val = df.iloc[0:0].copy()

        return SplitResult(train=train, val=val, test=test, strategy="stratified" if strat is not None else "random")
