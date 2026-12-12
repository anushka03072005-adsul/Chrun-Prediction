from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

from retainiq.data.load import ID_COLUMN, TARGET, clean, split_xy
from retainiq.data.schema import CleanTelcoSchema
from retainiq.data.split import apply_split, load_or_create_split, make_split


def test_clean_shape_and_index(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    assert len(clean_df) == len(raw_df) == 7043
    assert clean_df.index.name == ID_COLUMN
    assert ID_COLUMN not in clean_df.columns


def test_blank_total_charges_become_zero(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> None:
    blank_ids = raw_df.loc[raw_df["TotalCharges"].str.strip() == "", ID_COLUMN]
    assert len(blank_ids) == 11
    assert (clean_df.loc[blank_ids, "tenure"] == 0).all()
    assert (clean_df.loc[blank_ids, "TotalCharges"] == 0.0).all()
    assert clean_df["TotalCharges"].notna().all()


def test_churn_is_binary(clean_df: pd.DataFrame) -> None:
    assert set(clean_df[TARGET].unique()) == {0, 1}
    assert clean_df[TARGET].mean() == pytest.approx(0.2654, abs=1e-3)


def test_split_xy_never_exposes_id(clean_df: pd.DataFrame) -> None:
    X, y = split_xy(clean_df)
    assert ID_COLUMN not in X.columns
    assert TARGET not in X.columns
    assert len(X) == len(y)


def test_schema_rejects_bad_values(clean_df: pd.DataFrame) -> None:
    bad = clean_df.head(5).copy()
    bad.loc[bad.index[0], "Contract"] = "Lifetime"
    with pytest.raises(pandera.errors.SchemaError):
        CleanTelcoSchema.validate(bad)


def test_clean_rejects_blank_charges_with_tenure(raw_df: pd.DataFrame) -> None:
    bad = raw_df.head(3).copy()
    bad.loc[bad.index[0], "TotalCharges"] = " "
    bad.loc[bad.index[0], "tenure"] = 5
    with pytest.raises(ValueError, match="tenure > 0"):
        clean(bad)


def test_split_is_stratified_disjoint_and_reproducible(clean_df: pd.DataFrame) -> None:
    a = make_split(clean_df, test_size=0.2, seed=42)
    b = make_split(clean_df, test_size=0.2, seed=42)
    assert a == b
    assert not set(a["train"]) & set(a["test"])
    assert len(a["test"]) == pytest.approx(0.2 * len(clean_df), abs=1)
    train, test = apply_split(clean_df, a)
    assert train[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.005)


def test_split_persisted_and_reloaded(clean_df: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    first = load_or_create_split(clean_df, path, test_size=0.2, seed=42)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["seed"] == 42
    second = load_or_create_split(clean_df, path, test_size=0.2, seed=7)  # seed ignored once saved
    assert first["test"] == second["test"]
