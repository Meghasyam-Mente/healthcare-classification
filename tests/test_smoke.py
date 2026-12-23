import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src import data, pipeline


def test_clean_reports_changes():
    df = pd.DataFrame({"age": ["30", "40", "40", "?"], "sex": ["M", "F", "F", "M"], "y": [0, 1, 1, None]})
    clean, report = data.clean(df, "y")
    assert report["duplicates_removed"] == 1
    assert report["missing_target_removed"] == 1
    assert report["rows_clean"] == 2


def test_pipeline_handles_missing_values_and_text_columns():
    X, y = make_classification(n_samples=300, n_features=5, weights=[0.85], random_state=0)
    df = pd.DataFrame(X, columns=list("abcde"))
    df["smoker"] = np.where(np.arange(300) % 2 == 0, "yes", "no")
    df.loc[::17, "a"] = np.nan
    for model in pipeline.make_models(class_weight="balanced").values():
        pipe = pipeline.build_pipeline(model, df).fit(df, y)
        assert pipe.score(df, y) > 0.7


def test_bi_friendly_columns():
    from src import bi
    df = pd.DataFrame({"male": [1, 0], "currentSmoker": [1, 0], "diabetes": [0, 1], "education": [1, np.nan],
                       "age": [35, 62], "totChol": [180, np.nan], "BMI": [22.0, 31.0],
                       "sysBP": [118, 150], "diaBP": [75, 95], "TenYearCHD": [0, 1]})
    out = bi.add_friendly_columns(df)
    assert list(out["age_band"]) == ["Under 40", "60+"]
    assert list(out["bp_category"]) == ["Normal", "Stage 2"]
    assert out.loc[1, "cholesterol_band"] == "Unknown"
