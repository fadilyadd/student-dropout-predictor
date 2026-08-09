"""
src/loader.py — Load Portuguese student performance dataset
"""
import pandas as pd
import numpy as np
from pathlib import Path


def load_data(path: str = None) -> pd.DataFrame:
    """Load student performance dataset."""
    if path is None:
        candidates = list(Path("data").glob("*.csv"))
        if not candidates:
            raise FileNotFoundError("Student data not found")
        path = str(candidates[0])
    df = pd.read_csv(path)
    print(f"[Loader] Loaded {len(df)} students")
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data with target label."""
    df = df.copy()

    # Convert G3 to numeric (may have non-numeric values)
    df["G3"] = pd.to_numeric(df["G3"], errors="coerce")

    # Target: dropout if G3 = 0 (no final grade = dropped out)
    # Multi-class: dropout (0), enrolled (10-19), graduate (>=10)
    def label_student(row):
        g3 = row["G3"]
        if pd.isna(g3) or g3 == 0:
            return "dropout"
        elif g3 < 10:
            return "at_risk"
        else:
            return "graduate"

    df["outcome"] = df.apply(label_student, axis=1)

    # Drop rows with missing target
    df = df.dropna(subset=["G3"])

    # Encode binary categoricals
    binary_map = {
        "yes": 1, "no": 0,
        "GP": 1, "MS": 0,
        "M": 1, "F": 0,
        "U": 1, "R": 0,
        "LE3": 0, "GT3": 1,
        "T": 1, "A": 0,
    }

    for col in df.select_dtypes(include="object").columns:
        if col not in ["Mjob", "Fjob", "reason", "guardian", "outcome"]:
            df[col] = df[col].map(binary_map).fillna(df[col])

    outcome_map = {"dropout": 0, "at_risk": 1, "graduate": 2}
    df["label"] = df["outcome"].map(outcome_map)

    print(f"[Loader] Outcome distribution:")
    for outcome in ["dropout", "at_risk", "graduate"]:
        n = (df["outcome"] == outcome).sum()
        print(f"  {outcome:<10}: {n} ({n/len(df):.1%})")

    return df.reset_index(drop=True)


def get_stats(df: pd.DataFrame) -> dict:
    return {
        "n_students": len(df),
        "n_features": len([c for c in df.columns if c not in ["outcome", "label", "G3"]]),
        "dropout_rate": round(float((df["outcome"] == "dropout").mean()), 3),
        "avg_g1": round(float(df["G1"].astype(float).mean()), 1),
        "avg_g3": round(float(df["G3"].mean()), 1),
    }
