import pandas as pd
from src import data, pipeline


def test_clean_reports_changes():
    df = pd.DataFrame({"age": ["30", "40", "40", "?"], "sex": ["M", "F", "F", "M"], "y": [0, 1, 1, None]})
    clean, report = data.clean(df, "y")
    assert report["duplicates_removed"] == 1
    assert report["missing_target_removed"] == 1
    assert report["rows_clean"] == 2


def test_pipeline_fits_on_builtin_data():
    df, report = data.clean(data.load_builtin(), "diagnosis")
    y = df.pop("diagnosis")
    for model in pipeline.make_models().values():
        pipe = pipeline.build_pipeline(model, df).fit(df, y)
        assert pipe.score(df, y) > 0.9
