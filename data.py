"""Synthetic data and deterministic schema validation."""
import numpy as np
import pandas as pd

TARGET = "corrosion_rate"
REQUIRED = ["temperature", "ph", "humidity", "exposure_days", "material", TARGET]
LIMITS = {"temperature": (-273.15, None), "ph": (0, 14),
          "humidity": (0, 100), "exposure_days": (0, None), TARGET: (0, None)}
LABELS = {"temperature": "Temperature (°C)", "ph": "pH", "humidity": "Humidity (%)",
          "exposure_days": "Exposure (days)", "material": "Material",
          TARGET: "Corrosion rate (mm/year)", "chromium_pct": "Chromium (%)",
          "nickel_pct": "Nickel (%)"}

def sample_data(n=1200, seed=42):
    rng = np.random.default_rng(seed)
    materials = np.array(["Carbon steel", "Stainless steel", "Aluminium", "Copper"])
    i = rng.integers(0, len(materials), n)
    t = rng.uniform(10, 85, n)
    ph = rng.uniform(3, 11, n)
    h = rng.uniform(25, 100, n)
    days = rng.uniform(5, 365, n)
    cr = np.clip(np.array([0.3, 18, 0.1, 0.05])[i] + rng.normal(0, .1, n), 0, 100)
    ni = np.clip(np.array([0.2, 8, 0.1, 0.1])[i] + rng.normal(0, .1, n), 0, 100)
    base = np.array([.18, .035, .075, .055])[i]
    rate = base * np.exp(.023 * (t - 25)) * (.25 + (h / 100)**2)
    rate *= 1 + .10 * (ph - 7)**2
    rate *= .85 + .25 * np.log1p(days) / np.log(366)
    rate *= np.exp(rng.normal(0, .18, n))
    return pd.DataFrame({"temperature": t, "ph": ph, "humidity": h,
        "exposure_days": days, "material": materials[i], "chromium_pct": cr,
        "nickel_pct": ni, TARGET: rate}).round(5)

def validate_columns(raw):
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    absent = set(REQUIRED) - set(df.columns)
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(sorted(absent))}")
    return df


def append_observations(active, uploaded):
    return pd.concat([validate_columns(active), validate_columns(uploaded)], ignore_index=True)


def clean_data(raw, missing="Impute predictors"):
    df = validate_columns(raw)
    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    invalid = pd.Series(False, index=df.index)
    for col, (low, high) in LIMITS.items():
        original = df[col]
        values = pd.to_numeric(original, errors="coerce")
        bad = (original.notna() & values.isna()) | (values < low) | np.isinf(values)
        if high is not None:
            bad |= values > high
        invalid |= bad
        df[col] = values
    for col in df.columns.difference(LIMITS):
        if col == "material" or not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip().replace("", pd.NA).astype(object)
            df[col] = df[col].where(df[col].notna(), np.nan)
        else:
            invalid |= np.isinf(df[col])
            if col.endswith("_pct"):
                invalid |= (df[col] < 0) | (df[col] > 100)
    df = df.loc[~invalid].dropna(subset=[TARGET])
    if missing == "Drop incomplete rows":
        df = df.dropna()
    df = df.drop_duplicates().reset_index(drop=True)
    if len(df) < 30:
        raise ValueError("At least 30 valid labelled records are required.")
    return df, {"Duplicates": duplicates, "Invalid rows": int(invalid.sum()),
                "Removed rows": len(raw) - len(df), "Remaining missing cells": int(df.isna().sum().sum())}
