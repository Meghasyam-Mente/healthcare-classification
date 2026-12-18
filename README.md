# Healthcare Classification: 10-Year Heart Disease Risk

An end-to-end supervised learning workflow on a real healthcare dataset: data cleaning,
imputation, feature encoding, train/test splitting, and model evaluation. Compares Logistic
Regression and Random Forest on precision, recall, F1, and ROC AUC, with attention to class
imbalance (about 15% of patients are positive).

New to this? Read `GETTING_STARTED.md` first.

## Data

Framingham Heart Study extract (NHLBI), 4,240 patients and 15 clinical features, as published on
Kaggle for a machine-learning competition. Label `TenYearCHD`: developed coronary heart disease
within 10 years (1 = yes). The CSV is not stored in this repo; download it with the script below.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/download_data.py
python train.py --data data/raw/framingham.csv --target TenYearCHD

# Compare against training without class weights
python train.py --data data/raw/framingham.csv --target TenYearCHD --class-weight none --out reports_unweighted
```

Outputs go to `reports/`: `results.json` (metrics and a cleaning report), `results.md`
(comparison table), `roc_curves.png`, and `confusion_matrices.png`.

## Method

1. **Clean:** trim text, convert `?` and blanks to missing values, coerce numeric-looking text, drop duplicates and rows with no label. The script records how many rows each step removed and which columns have missing values.
2. **Encode:** median-impute and scale numeric columns; most-frequent-impute and one-hot encode any categorical columns. All of this sits inside the model pipeline so test data never leaks into training.
3. **Split:** stratified 80/20 train/test split with a fixed seed, so the positive rate matches in both parts.
4. **Handle imbalance:** `class_weight="balanced"` by default, with `--class-weight none` to compare.
5. **Evaluate:** 5-fold cross-validated ROC AUC on the training set, then precision, recall, F1, and ROC AUC on the held-out test set.

## Results

Add your table from `reports/results.md` here, for both the balanced and unweighted runs.

## Findings

Write 3 to 4 sentences: which model won, by how much, what class weighting did to recall and
precision, and what each kind of error costs in a healthcare setting.
