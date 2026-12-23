"""Create CSV files for Power BI and Tableau in bi/.

Run after train.py:
  python scripts/export_for_bi.py

Creates:
  bi/patients.csv          every patient with friendly labels (age band, BP category, ...)
  bi/model_metrics.csv     one row per model: precision, recall, F1, ROC AUC
  bi/test_predictions.csv  the hidden test patients with each model's predicted risk
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import bi  # noqa: E402

RAW = ROOT / "data" / "raw" / "framingham.csv"
REPORTS = ROOT / "reports"
OUT = ROOT / "bi"


def main():
    for needed in (RAW, REPORTS / "results.json", REPORTS / "test_predictions.csv"):
        if not needed.exists():
            sys.exit(f"Missing {needed}. Run scripts/download_data.py and train.py first.")
    OUT.mkdir(exist_ok=True)

    patients = bi.add_friendly_columns(pd.read_csv(RAW))
    patients.to_csv(OUT / "patients.csv", index=False)

    results = json.loads((REPORTS / "results.json").read_text())
    rows = [{"model": name, **m, "class_weight": results["class_weight"]}
            for name, m in results["models"].items()]
    pd.DataFrame(rows).to_csv(OUT / "model_metrics.csv", index=False)

    preds = pd.read_csv(REPORTS / "test_predictions.csv")
    preds.to_csv(OUT / "test_predictions.csv", index=False)

    print(f"patients.csv: {len(patients):,} rows | test_predictions.csv: {len(preds):,} rows | "
          f"model_metrics.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
