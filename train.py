"""Train and compare Logistic Regression and Random Forest.

Usage:
  python train.py --builtin
  python train.py --data data/raw/your_file.csv --target outcome_column [--drop id_column]
"""
import argparse
import json
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from src import data, evaluate, pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", help="path to CSV")
    p.add_argument("--target", help="name of the label column")
    p.add_argument("--drop", nargs="*", default=[], help="columns to drop (IDs, leakage)")
    p.add_argument("--builtin", action="store_true", help="use the Breast Cancer Wisconsin dataset bundled with scikit-learn")
    p.add_argument("--out", default="reports")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    if a.builtin:
        df, target = data.load_builtin(), "diagnosis"
    elif a.data and a.target:
        df, target = data.load_csv(a.data), a.target
    else:
        p.error("provide --builtin, or both --data and --target")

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
    for name, model in pipeline.make_models(a.seed).items():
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
        "dataset": "Breast Cancer Wisconsin (Diagnostic), UCI" if a.builtin else a.data,
        "positive_class": str(encoder.classes_[1]),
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

    evaluate.plot_roc(fitted, X_test, y_test, str(out / "roc_curves.png"))
    evaluate.plot_confusion(fitted, X_test, y_test, str(out / "confusion_matrices.png"))

    print(f"Rows: {report['rows_raw']} raw -> {report['rows_clean']} clean")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
