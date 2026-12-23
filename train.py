"""Train and compare Logistic Regression and Random Forest.

Usage:
  python scripts/download_data.py
  python train.py --data data/raw/framingham.csv --target TenYearCHD
  python train.py --data data/raw/framingham.csv --target TenYearCHD --class-weight none --out reports_unweighted
  (any binary-label CSV works: --data your.csv --target label_column [--drop id_column])
"""
import argparse
import json
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from src import data, evaluate, pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to CSV")
    p.add_argument("--target", required=True, help="name of the label column")
    p.add_argument("--drop", nargs="*", default=[], help="columns to drop (IDs, leakage)")
    p.add_argument("--class-weight", choices=["balanced", "none"], default="balanced",
                   help="balanced = rare positive cases count more in training (default)")
    p.add_argument("--out", default="reports")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    df, target = data.load_csv(a.data), a.target

    df, report = data.clean(df, target, a.drop)
    target = data.normalize_name(target)
    y_raw = df.pop(target)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    if len(encoder.classes_) != 2:
        raise SystemExit(f"This script handles binary labels; found classes: {list(encoder.classes_)}")
    X = df

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=a.seed)

    results, fitted = {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=a.seed)
    for name, model in pipeline.make_models(a.seed, None if a.class_weight == "none" else "balanced").items():
        pipe = pipeline.build_pipeline(model, X_train)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        results[name] = evaluate.score(y_test, y_pred, y_prob)
        results[name]["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
        results[name]["cv_roc_auc_std"] = round(float(cv_auc.std()), 4)
        fitted[name] = pipe

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    summary = {
        "dataset": a.data,
        "class_weight": a.class_weight,
        "positive_class": str(encoder.classes_[1]),
        "positive_rate": round(float(y.mean()), 4),
        "cleaning": report,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": results,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))

    lines = ["| Model | Precision | Recall | F1 | ROC AUC | CV ROC AUC (5-fold) |", "|---|---|---|---|---|---|"]
    for n, r in results.items():
        lines.append(f"| {n} | {r['precision']} | {r['recall']} | {r['f1']} | {r['roc_auc']} | "
                     f"{r['cv_roc_auc_mean']} ± {r['cv_roc_auc_std']} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")

    pred_table = X_test.copy()
    pred_table.insert(0, "actual", y_test)
    for name, pipe in fitted.items():
        key = name.lower().replace(" ", "_")
        pred_table[f"risk_{key}"] = pipe.predict_proba(X_test)[:, 1].round(4)
        pred_table[f"predicted_{key}"] = pipe.predict(X_test)
    pred_table.to_csv(out / "test_predictions.csv", index=False)

    evaluate.plot_roc(fitted, X_test, y_test, str(out / "roc_curves.png"))
    evaluate.plot_confusion(fitted, X_test, y_test, str(out / "confusion_matrices.png"))

    print(f"Rows: {report['rows_raw']} raw -> {report['rows_clean']} clean")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
