"""Add human-readable columns so Power BI and Tableau charts are easy to build."""
import numpy as np
import pandas as pd


def _band(series, bins, labels):
    out = pd.cut(series, bins=bins, labels=labels, right=False).astype("object")
    return out.fillna("Unknown")


def bp_category(sys_bp: pd.Series, dia_bp: pd.Series) -> pd.Series:
    """Simplified blood pressure groups (for charts, not diagnosis)."""
    cat = pd.Series("Unknown", index=sys_bp.index, dtype="object")
    known = sys_bp.notna() & dia_bp.notna()
    cat[known & (sys_bp < 120) & (dia_bp < 80)] = "Normal"
    cat[known & (sys_bp >= 120) & (sys_bp < 130) & (dia_bp < 80)] = "Elevated"
    cat[known & (((sys_bp >= 130) & (sys_bp < 140)) | ((dia_bp >= 80) & (dia_bp < 90)))
        & ~((sys_bp >= 140) | (dia_bp >= 90))] = "Stage 1"
    cat[known & ((sys_bp >= 140) | (dia_bp >= 90))] = "Stage 2"
    return cat


def add_friendly_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["patient_id"] = np.arange(1, len(out) + 1)
    out["sex"] = out["male"].map({1: "Male", 0: "Female"})
    out["smoker"] = out["currentSmoker"].map({1: "Smoker", 0: "Non-smoker"})
    out["diabetes_label"] = out["diabetes"].map({1: "Diabetic", 0: "Not diabetic"})
    out["education_label"] = out["education"].map(
        {1: "Some high school", 2: "High school/GED", 3: "Some college/vocational", 4: "College"}
    ).fillna("Unknown")
    out["age_band"] = _band(out["age"], [0, 40, 50, 60, 200], ["Under 40", "40-49", "50-59", "60+"])
    out["cholesterol_band"] = _band(out["totChol"], [0, 200, 240, 2000],
                                    ["Desirable (<200)", "Borderline (200-239)", "High (240+)"])
    out["bmi_band"] = _band(out["BMI"], [0, 18.5, 25, 30, 200],
                            ["Underweight", "Healthy", "Overweight", "Obese"])
    out["bp_category"] = bp_category(out["sysBP"], out["diaBP"])
    # Sort-order helpers: dashboards sort text alphabetically, so these give a logical order.
    for col, order in {
        "age_band": ["Under 40", "40-49", "50-59", "60+", "Unknown"],
        "bp_category": ["Normal", "Elevated", "Stage 1", "Stage 2", "Unknown"],
        "cholesterol_band": ["Desirable (<200)", "Borderline (200-239)", "High (240+)", "Unknown"],
        "bmi_band": ["Underweight", "Healthy", "Overweight", "Obese", "Unknown"],
    }.items():
        out[f"{col}_order"] = out[col].map({v: i + 1 for i, v in enumerate(order)})
    out["outcome"] = out["TenYearCHD"].map({1: "Developed heart disease", 0: "No heart disease"})
    return out
