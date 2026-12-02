"""Population-preserving geography and nullable casualty transformations for GTD EDA."""

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    if not frame.columns.is_unique:
        raise ValueError("Input has duplicate column names")
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def prepare_geography(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep incidents/raw coordinates; estimate missing valid axes by known-country means.

    Invalid values become unavailable coordinates, never row deletions. Each axis is
    filled independently, using only observed, in-range values. Country means are
    coarse plotting estimates, not recovered incident locations. Missing columns
    raise ValueError. Existing *_raw columns remain authoritative on a rerun,
    preserving estimate labels and preventing imputed values becoming donors.
    The input frame is not modified.
    """
    _require_columns(frame, ["country_txt", "longitude", "latitude"])
    result = frame.copy()
    country = result["country_txt"].astype("string").str.strip()
    country = country.mask(country.str.casefold().isin(["", "unknown"]))
    axes = {"longitude": 180, "latitude": 90}
    for axis, limit in axes.items():
        raw_column = f"{axis}_raw"
        raw = result[raw_column] if raw_column in result else result[axis]
        result[raw_column] = raw
        numeric = pd.to_numeric(raw, errors="coerce")
        valid = numeric.between(-limit, limit)
        result[f"{axis}_invalid"] = raw.notna() & ~valid
        result[axis] = numeric.where(valid)
    means = result.groupby(country)[list(axes)].mean()
    for axis in axes:
        estimate = country.map(means[axis])
        result[f"{axis}_imputed"] = result[axis].isna() & estimate.notna()
        result[axis] = result[axis].fillna(estimate)
    result["coordinates_imputed"] = result[[f"{axis}_imputed" for axis in axes]].any(axis=1)
    complete = result[list(axes)].notna().all(axis=1)
    result["coordinate_status"] = "Unknown"
    result.loc[complete & ~result["coordinates_imputed"], "coordinate_status"] = "Observed"
    result.loc[complete & result["coordinates_imputed"], "coordinate_status"] = "Country-mean estimate"
    return result


def normalize_casualty_counts(
    frame: pd.DataFrame, columns: tuple[str, str] = ("nkill", "nwound")
) -> pd.DataFrame:
    """Copy counts to nullable floats; preserve unknowns and reject invalid/negative values."""
    _require_columns(frame, list(columns))
    result = frame.copy()
    for column in columns:
        try:
            values = pd.to_numeric(result[column], errors="raise").astype("Float64")
        except (ValueError, TypeError) as error:
            raise ValueError(f"{column} must contain numeric counts or missing values") from error
        known = values.dropna()
        if not np.isfinite(known.to_numpy(dtype=float)).all() or (known < 0).any():
            raise ValueError(f"{column} must contain finite nonnegative counts or missing values")
        result[column] = values
    return result


def _presence(counts: pd.Series) -> pd.Series:
    labels = pd.Series("Unknown", index=counts.index, dtype="string")
    labels.loc[counts.eq(0).fillna(False)] = "No"
    labels.loc[counts.gt(0).fillna(False)] = "Yes"
    return labels


def add_casualty_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Add Yes/No/Unknown presence, exact totals, lower bounds and missingness flags.

    A positive known component proves presence even if the other component is
    unknown; zero plus unknown does not prove absence. Exact totals require both
    counts. Lower bounds sum known components (all-unknown stays unknown).
    """
    columns = ("killed_number", "wounded_number")
    result = normalize_casualty_counts(frame, columns)
    killed, wounded = (result[column] for column in columns)
    result["killed_unknown"] = killed.isna()
    result["wounded_unknown"] = wounded.isna()
    result["killed_ny"] = _presence(killed)
    result["wounded_ny"] = _presence(wounded)
    result["total_victims_num"] = killed + wounded
    result["known_casualty_lower_bound"] = result[list(columns)].sum(axis=1, min_count=1)
    result["total_victims"] = _presence(result["total_victims_num"])
    positive = killed.gt(0).fillna(False) | wounded.gt(0).fillna(False)
    result.loc[positive, "total_victims"] = "Yes"
    return result


def casualty_summary(frame: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    """Sum known-count lower bounds and unknown incident counts by nonempty grouping keys.

    All-unknown sums stay missing rather than becoming measured zeros. Missing
    grouping values remain a group. Call add_casualty_fields first.
    """
    if not groups:
        raise ValueError("At least one grouping column is required")
    counts = ["killed_number", "wounded_number", "known_casualty_lower_bound"]
    unknown = ["killed_unknown", "wounded_unknown"]
    _require_columns(frame, groups + counts + unknown)
    grouped = frame.groupby(groups, dropna=False)
    return pd.concat([
        grouped.size().rename("incidents"),
        grouped[counts].sum(min_count=1),
        grouped[unknown].sum(),
    ], axis=1).reset_index()
