from __future__ import annotations

from pathlib import Path
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "Tourism_Consolidated.csv"


@st.cache_data(show_spinner="Loading tourism data...")
def load_data(path: str = str(DATA_FILE)) -> pd.DataFrame:
    """Load, validate, and lightly normalize the consolidated CSV."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    frame = pd.read_csv(file_path, low_memory=False)
    return _validate_and_normalize(frame)


@st.cache_data(show_spinner="Validating uploaded tourism data...")
def load_uploaded_data(csv_bytes: bytes) -> pd.DataFrame:
    """Load a user-provided consolidated CSV without writing it to disk."""
    frame = pd.read_csv(BytesIO(csv_bytes), low_memory=False)
    return _validate_and_normalize(frame)


def _validate_and_normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate shared columns and clean data loaded from any CSV source."""
    frame.columns = [str(column).replace("\ufeff", "").strip() for column in frame.columns]

    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"CSV has duplicate column names: {duplicated}")

    required = {"UserId", "Rating"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Consolidated CSV is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if not {"AttractionId", "VisitModeName"}.intersection(frame.columns):
        raise ValueError(
            "The CSV must include `AttractionId` or `VisitModeName` for "
            "recommendations."
        )

    frame["Rating"] = pd.to_numeric(frame["Rating"], errors="coerce")
    frame = frame.dropna(subset=["UserId", "Rating"])
    frame = frame[frame["Rating"].between(1, 5)].copy()

    if "VisitYear" not in frame:
        frame["VisitYear"] = np.nan
    frame["VisitYear"] = pd.to_numeric(frame["VisitYear"], errors="coerce")

    if "VisitMonth" not in frame:
        frame["VisitMonth"] = np.nan
    frame["VisitMonth"] = pd.to_numeric(frame["VisitMonth"], errors="coerce")
    frame.loc[~frame["VisitMonth"].between(1, 12), "VisitMonth"] = np.nan

    optional_text_columns = {
        "Attraction": "AttractionId",
        "AttractionTypeName": None,
        "VisitModeName": None,
        "UserCountry": None,
        "AttractionCountry": None,
    }
    for column, fallback in optional_text_columns.items():
        if column not in frame:
            frame[column] = frame[fallback] if fallback in frame else "Unknown"
        frame[column] = (
            frame[column]
            .astype("string")
            .fillna("Unknown")
            .str.strip()
            .replace("", "Unknown")
        )

    if "AttractionId" in frame:
        frame["AttractionId"] = frame["AttractionId"].astype("string")
    if "VisitModeName" in frame:
        frame["VisitModeName"] = frame["VisitModeName"].astype("string")

    if "TransactionId" in frame:
        frame = frame.drop_duplicates(subset=["TransactionId"], keep="first")
    else:
        frame = frame.drop_duplicates()
    if frame.empty:
        raise ValueError("No rows remain after validating IDs and ratings.")
    return frame.reset_index(drop=True)


def unique_options(frame: pd.DataFrame, column: str) -> list[Any]:
    """Return sorted, non-null widget options from an available column."""
    if column not in frame:
        return []
    values = frame[column].dropna().unique().tolist()
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=lambda value: str(value))


def filter_data(
    frame: pd.DataFrame,
    *,
    years: list[Any],
    months: list[Any],
    modes: list[Any],
    attraction_types: list[Any],
    countries: list[Any],
    country_column: str,
) -> pd.DataFrame:
    """Apply optional filters; empty selections leave that dimension unfiltered."""
    filtered = frame
    selections = (
        ("VisitYear", years),
        ("VisitMonth", months),
        ("VisitModeName", modes),
        ("AttractionTypeName", attraction_types),
        (country_column, countries),
    )
    for column, selected in selections:
        if selected and column in filtered:
            filtered = filtered[filtered[column].isin(selected)]
    return filtered.copy()
