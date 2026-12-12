"""Loading and cleaning the raw IBM Telco Customer Churn CSV."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from retainiq.data.schema import CleanTelcoSchema

ID_COLUMN = "customerID"
TARGET = "Churn"


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw Telco frame.

    - ``TotalCharges`` is converted to numeric. Its blanks only occur for ``tenure == 0``
      customers who have not been billed yet, so they are set to ``0`` (not the median).
    - ``customerID`` becomes the index: it identifies rows but is never a feature.
    - ``Churn`` (if present) is mapped Yes/No -> 1/0.

    The result is validated against :data:`CleanTelcoSchema`.
    """
    df = raw.copy()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", None), errors="coerce"
    )
    blank = df["TotalCharges"].isna()
    if (df.loc[blank, "tenure"] != 0).any():
        raise ValueError("Found blank TotalCharges for customers with tenure > 0")
    df.loc[blank, "TotalCharges"] = 0.0

    if TARGET in df.columns:
        mapped = df[TARGET].map({"Yes": 1, "No": 0})
        if mapped.isna().any():
            raise ValueError(f"Unexpected values in {TARGET}: {df[TARGET].unique()}")
        df[TARGET] = mapped.astype(int)

    df = df.set_index(ID_COLUMN)
    validated: pd.DataFrame = CleanTelcoSchema.validate(df)
    return validated


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV as delivered (all columns, no cleaning)."""
    return pd.read_csv(path)


def load_clean(path: str | Path) -> pd.DataFrame:
    """Read and clean the raw CSV. Index is ``customerID``."""
    return clean(load_raw(path))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the target. ``customerID`` stays as the index only."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return X, y
