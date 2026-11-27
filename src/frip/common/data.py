"""Ingestion, validation, and profiling for tabular risk data."""

import json
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


class DataError(ValueError):
    """An input cannot satisfy the domain's data contract."""


def read_source(source: str, table: str | None = None, *, csv_dtype=None) -> pd.DataFrame:
    if table is not None:
        from sqlalchemy import create_engine

        url = os.environ.get("FRIP_DATABASE_URL")
        if not url:
            raise DataError("Set FRIP_DATABASE_URL before using --table.")
        engine = create_engine(url)
        try:
            schema, separator, name = table.rpartition(".")
            return pd.read_sql_table(name, engine, schema=schema if separator else None)
        finally:
            engine.dispose()
    if source.startswith(("https://", "http://")):
        with urlopen(source, timeout=30) as response:
            try:
                data = json.load(response)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise DataError("HTTP input must contain valid JSON.") from error
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise DataError("HTTP input must return a JSON array of records.")
        return pd.DataFrame(data)
    return pd.read_csv(Path(source), dtype=csv_dtype, low_memory=False)


def require_columns(frame: pd.DataFrame, columns) -> None:
    if frame.empty:
        raise DataError("The dataset has no rows.")
    if frame.columns.duplicated().any():
        raise DataError("Column names must be unique.")
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}.")


def number(series: pd.Series, *, required: bool = False, nonnegative: bool = False):
    numeric = pd.to_numeric(series, errors="coerce").astype(float)
    invalid = (series.notna() & numeric.isna()) | np.isinf(numeric)
    if required:
        invalid |= numeric.isna()
    if nonnegative:
        invalid |= numeric.lt(0)
    if invalid.any():
        raise DataError(f"{series.name}: {int(invalid.sum())} invalid numeric values.")
    return numeric


def binary(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.lower().replace(
        {"true": "1", "false": "0", "yes": "1", "no": "0"}
    )
    numeric = number(values, required=True)
    if not numeric.isin((0, 1)).all():
        raise DataError(f"{series.name} must contain only binary labels.")
    return numeric.astype(int)


def profile(frame: pd.DataFrame, label: str, required: tuple[str, ...]) -> dict:
    require_columns(frame, required)
    numeric = {}
    for column, values in frame.select_dtypes(include="number").items():
        finite = values.dropna().loc[lambda value: np.isfinite(value)]
        if len(finite):
            numeric[column] = {
                "min": float(finite.min()),
                "median": float(finite.median()),
                "max": float(finite.max()),
            }
    return {
        "rows": len(frame),
        "columns": len(frame.columns),
        "data_types": frame.dtypes.astype(str).to_dict(),
        "missing_by_column": {
            key: int(value) for key, value in frame.isna().sum().items() if value
        },
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_counts": (
            {str(key): int(value) for key, value in binary(frame[label]).value_counts().items()}
            if label in frame else None
        ),
        "numeric_summary": numeric,
    }


def chronological_folds(time: pd.Series) -> dict[str, np.ndarray]:
    values = time.to_numpy()
    ordered = np.argsort(values, kind="stable")
    sorted_time = values[ordered]
    positions = [0]
    for fraction in (0.60, 0.80):
        boundary = sorted_time[int(len(ordered) * fraction)]
        positions.append(int(np.searchsorted(sorted_time, boundary)))
    positions.append(len(ordered))
    folds = {
        name: ordered[start:stop]
        for name, start, stop in zip(("train", "validation", "test"), positions, positions[1:])
    }
    if min(map(len, folds.values())) == 0:
        raise DataError("Chronological splits need distinct timestamps across the 60/80 percent cutoffs.")
    return folds
