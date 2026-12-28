# Healthcare Classification: 10-Year Heart Disease Risk

An end-to-end supervised learning workflow on a real healthcare dataset: data cleaning,
imputation, feature encoding, train/test splitting, and model evaluation. Compares Logistic
Regression and Random Forest on precision, recall, F1, and ROC AUC, with attention to class
imbalance (about 15% of patients are positive).

New to this? Read `GETTING\_STARTED.md` first.

## Data

Framingham Heart Study extract (NHLBI), 4,240 patients and 15 clinical features, as published on
Kaggle for a machine-learning competition. Label `TenYearCHD`: developed coronary heart disease
within 10 years (1 = yes). The CSV is not stored in this repo; download it with the script below.

## Run it

```bash
python -m venv .venv \&\& source .venv/bin/activate    # Windows: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt

python scripts/download\_data.py
python train.py --data data/raw/framingham.csv --target TenYearCHD

# Compare against training without class weights
python train.py --data data/raw/framingham.csv --target TenYearCHD --class-weight none --out reports\_unweighted
```

Outputs go to `reports/`: `results.json` (metrics and a cleaning report), `results.md`
(comparison table), `roc\_curves.png`, and `confusion\_matrices.png`.

## Method

1. **Clean:** trim text, convert `?` and blanks to missing values, coerce numeric-looking text, drop duplicates and rows with no label. The script records how many rows each step removed and which columns have missing values.
2. **Encode:** median-impute and scale numeric columns; most-frequent-impute and one-hot encode any categorical columns. All of this sits inside the model pipeline so test data never leaks into training.
3. **Split:** stratified 80/20 train/test split with a fixed seed, so the positive rate matches in both parts.
4. **Handle imbalance:** `class\_weight="balanced"` by default, with `--class-weight none` to compare.
5. **Evaluate:** 5-fold cross-validated ROC AUC on the training set, then precision, recall, F1, and ROC AUC on the held-out test set.

## Results

Test set: 848 patients (20% hold-out). Positive class: developed heart disease within 10 years.

**With class weights (default)**

|Model|Precision|Recall|F1|ROC AUC|CV ROC AUC (5-fold)|
|-|-|-|-|-|-|
|Logistic Regression|0.2541|0.5969|0.3565|0.7005|0.7311 ± 0.0303|
|Random Forest|0.375|0.0233|0.0438|0.642|0.7097 ± 0.0308|

**Without class weights** (`--class-weight none`)

|Model|Precision|Recall|F1|ROC AUC|CV ROC AUC (5-fold)|
|-|-|-|-|-|-|
|Logistic Regression|0.4118|0.0543|0.0959|0.7022|0.7312 ± 0.0302|
|Random Forest|0.3636|0.031|0.0571|0.6414|0.7157 ± 0.035|

!\[ROC curves](reports/roc\_curves.png)
!\[Confusion matrices](reports/confusion\_matrices.png)

## Findings

Logistic Regression was the better model (test ROC AUC 0.70 vs 0.64 for Random Forest, and 5-fold CV ROC AUC 0.73 vs 0.71). Only about 15% of patients developed heart disease, so at the default cutoff both models mostly predicted "no." Class weighting raised Logistic Regression's recall from 5.4% to 59.7%, and precision fell from 41.2% to 25.4%. Random Forest's recall stayed at about 2 to 3% in both runs. ROC AUC barely changed with weighting (0.7005 vs 0.7022 for Logistic Regression), because weighting moves the cutoff and not the ranking. For screening, a missed case costs more than an extra checkup, so I would use the weighted Logistic Regression.

## 

## Dashboards



Power BI dashboard built on the cleaned data and model predictions (`bi/heart\_disease\_dashboard.pbix`).



!\[Overview](bi/screenshots/page1\_overview.png)

!\[Model performance](bi/screenshots/page2\_model\_performance.png)



Notes: the cholesterol chart excludes the 50 patients with no cholesterol value. Blood pressure and BMI groups are simplified for charting and are not diagnoses.

