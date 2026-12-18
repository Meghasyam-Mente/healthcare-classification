# Healthcare Classification

An end-to-end supervised learning workflow on a healthcare dataset: data cleaning,
feature encoding, train/test splitting, and model evaluation. Compares Logistic
Regression and Random Forest on precision, recall, F1, and ROC AUC.

New to this? Read `GETTING_STARTED.md` first.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run on the built-in Breast Cancer Wisconsin dataset (569 patients, no download)
python train.py --builtin

# 2. Or run on your own dataset
python train.py --data data/raw/your_file.csv --target outcome_column --drop patient_id
```

Outputs go to `reports/`: `results.json` (metrics and a cleaning report), `results.md`
(comparison table), `roc_curves.png`, and `confusion_matrices.png`.

## Method

1. **Clean:** trim text, convert `?` and blanks to missing values, coerce numeric-looking text, drop duplicates and rows with no label. The script records how many rows each step removed.
2. **Encode:** median-impute and scale numeric columns; most-frequent-impute and one-hot encode categorical columns. All of this sits inside the model pipeline so test data never leaks into training.
3. **Split:** stratified 80/20 train/test split with a fixed seed.
4. **Evaluate:** 5-fold cross-validated ROC AUC on the training set, then precision, recall, F1, and ROC AUC on the held-out test set.

## Results

Add your table from `reports/results.md` here after running on your dataset,
with the dataset name, source, row count, and what the label means.

## Findings

Write 3 to 4 sentences: which model won, by how much, and what the errors cost
in a healthcare setting (for example, missed positives versus false alarms).
