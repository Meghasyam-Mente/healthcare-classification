"""Load and clean a healthcare CSV for binary classification."""
import pandas as pd
from sklearn.datasets import load_breast_cancer


def normalize_name(name: str) -> str:
    return str(name).strip().replace(" ", "_")


def load_builtin() -> pd.DataFrame:
    """Breast Cancer Wisconsin (Diagnostic) dataset, bundled with scikit-learn.

    569 patients, 30 measurements of cell nuclei from a biopsy image, and a label.
    Source: UCI Machine Learning Repository. No download needed.
    The label is written as text so "malignant" is the class we try to catch.
    """
    frame = load_breast_cancer(as_frame=True).frame.copy()
    frame["diagnosis"] = frame["target"].map({0: "malignant", 1: "benign"})
    return frame.drop(columns=["target"])


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame, target: str, drop_cols=()):
    """Return (clean_df, report). The report records what cleaning changed."""
    df = df.copy()
    df.columns = [normalize_name(c) for c in df.columns]
    target = normalize_name(target)
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found. Columns: {list(df.columns)}")

    report = {"rows_raw": int(len(df))}

    df = df.drop(columns=[normalize_name(c) for c in drop_cols if normalize_name(c) in df.columns])

    # Trim text and turn common missing markers into real missing values.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip().replace({"?": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})

    # Columns that are mostly numbers stored as text become numeric.
    for col in df.select_dtypes(include="object").columns:
        if col == target:
            continue
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null = df[col].notna().sum()
        if non_null and converted.notna().sum() / non_null >= 0.9:
            df[col] = converted

    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = int(before - len(df))

    before = len(df)
    df = df.dropna(subset=[target])
    report["missing_target_removed"] = int(before - len(df))

    report["rows_clean"] = int(len(df))
    report["missing_values_by_column"] = {
        c: int(n) for c, n in df.isna().sum().items() if n > 0
    }
    return df.reset_index(drop=True), report
