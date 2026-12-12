"""Stratified train/test split, persisted by customerID so every phase shares one test set."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from retainiq.data.load import TARGET


def make_split(df: pd.DataFrame, test_size: float, seed: int) -> dict[str, list[str]]:
    """Return a stratified split as lists of customerIDs."""
    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=test_size,
        stratify=df[TARGET],
        random_state=seed,
    )
    return {"train": sorted(map(str, train_idx)), "test": sorted(map(str, test_idx))}


def load_or_create_split(
    df: pd.DataFrame, path: str | Path, test_size: float, seed: int
) -> dict[str, list[str]]:
    """Load the saved split if present, otherwise create and save it.

    The saved file is the contract that keeps the test set identical across phases.
    """
    path = Path(path)
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            split: dict[str, list[str]] = json.load(fh)
        missing = set(split["train"]) | set(split["test"])
        missing -= set(map(str, df.index))
        if missing:
            raise ValueError(f"Saved split references {len(missing)} unknown customerIDs")
        return split
    split = make_split(df, test_size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "test_size": test_size, **split}
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    return split


def apply_split(df: pd.DataFrame, split: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(train_df, test_df)`` for a split."""
    return df.loc[split["train"]], df.loc[split["test"]]
