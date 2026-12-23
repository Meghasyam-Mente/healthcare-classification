# Power BI and Tableau Dashboards

Goal: turn the same Framingham data and your model results into two dashboards, one in Power BI and one in
Tableau. Dashboards answer "what does the data show?" for people who will never read your code.

## Step 0: Make the data files

After you have run `train.py` (see GETTING_STARTED.md), run:

```
python scripts/export_for_bi.py
```

This creates three files in `bi/`:

| File | What is inside |
|---|---|
| `patients.csv` | All 4,240 patients, with friendly columns: `age_band`, `sex`, `smoker`, `bp_category`, `cholesterol_band`, `bmi_band`, `outcome`, plus `*_order` columns that fix the sort order. |
| `test_predictions.csv` | The 848 hidden test patients, with the real answer (`actual`) and each model's predicted risk (`risk_*`) and yes/no guess (`predicted_*`). |
| `model_metrics.csv` | One row per model: precision, recall, F1, ROC AUC. |

Blood pressure and BMI groups are simplified for charting. They are not medical diagnoses.

## The dashboards to build (same two in each tool)

**Page 1, "Heart disease risk overview"**
- Three number cards: total patients, share who developed heart disease, average age.
- Column chart: heart disease rate by `age_band`.
- Column chart: heart disease rate by `bp_category`.
- Column chart: heart disease rate by `cholesterol_band`.
- Bar chart: heart disease rate, smokers versus non-smokers.
- Filters (slicers) for `sex`, `diabetes_label`, and `smoker`, so a viewer can explore.

**Page 2, "How well does the model work?"**
- A table of `model_metrics.csv`.
- A bar chart comparing recall and precision for the two models.
- A confusion matrix for Logistic Regression: rows are `actual` (0/1), columns are `predicted_logistic_regression` (0/1), values are the count of patients.
- A short text box: which model you would pick for a hospital and why (usually the one that misses fewer sick patients).

Rule of thumb: every chart should have a clear title that states the point, for example
"Heart disease rate rises with age," not "Chart 1."

## Power BI (free, Windows only)

Power BI Desktop is free from Microsoft and runs on Windows. If you use a Mac, use a Windows computer, a
Windows virtual machine, or a library or university lab computer. The browser version of Power BI is
limited for building reports, so Desktop is the one to use.

1. Install **Power BI Desktop** (search "Power BI Desktop download", use the Microsoft Store or microsoft.com link).
2. **Home > Get data > Text/CSV.** Load `patients.csv`, click **Load**. Repeat for `test_predictions.csv` and `model_metrics.csv`.
3. Fix the sort order. Click the `age_band` column, then **Column tools > Sort by column > age_band_order**. Do the same for `bp_category`, `cholesterol_band`, and `bmi_band` with their `_order` columns.
4. Create measures. Select the `patients` table, then **Home > New measure**, and enter each of these one at a time:

```
Patients = COUNTROWS(patients)
CHD Rate = AVERAGE(patients[TenYearCHD])
Average Age = AVERAGE(patients[age])
```

   Select the `CHD Rate` measure and set its format to **Percentage**.
5. Build the visuals from the page plans above. For the age chart: add a **Clustered column chart**, put `age_band` on the X-axis and `CHD Rate` on the Y-axis.
6. Add slicers: insert a **Slicer** visual and drag `sex` (then `smoker`, then `diabetes_label`) into it.
7. For the confusion matrix, use a **Matrix** visual: `actual` in Rows, `predicted_logistic_regression` in Columns, and `patient_id` set to **Count** in Values.
8. Add a second report page for model performance. Use **Insert > Text box** for your one-paragraph conclusion.
9. **File > Save as** `heart_disease_dashboard.pbix`. Put it in `bi/` in your repo, and add screenshots (see below).

## Tableau (free: Tableau Public, Windows or Mac)

Tableau Public is free from public.tableau.com. Anything you publish is visible to everyone, which is fine
here because the Framingham extract is public data.

1. Install **Tableau Public** (search "Tableau Public download") and create a free account.
2. Open it, click **Text file** under Connect, and choose `bi/patients.csv`.
3. Click **Sheet 1**. Create a calculated field: **Analysis > Create Calculated Field**, name it `CHD Rate`, formula `AVG([TenYearCHD])`. Right-click it in the data pane, **Default Properties > Number Format > Percentage**.
4. Build each chart on its own sheet. For the age chart: drag `age_band` to Columns and `CHD Rate` to Rows. To fix the order, right-click `age_band` > **Sort** > **Manual**, or sort by `age_band_order`.
5. Add the number cards: drag `patient_id` to Text and change it to **Count**.
6. Add the filters: right-click `sex` > **Show Filter**, then the same for `smoker` and `diabetes_label`.
7. For page 2, connect the other two files: **Data > New Data Source > Text file** for `model_metrics.csv` and `test_predictions.csv`. Build the metrics bar chart and the confusion matrix (a text table with `actual` on Rows and `predicted_logistic_regression` on Columns, count of records as the value).
8. Make dashboards: **Dashboard > New Dashboard**, drag your sheets in, and add a title and your conclusion as a text object.
9. **File > Save to Tableau Public.** Copy the public link.

## Put it in your repo

Create `bi/screenshots/` and save one image of each dashboard page. Then add this to the README, with your real link:

```
## Dashboards
- Power BI: screenshots in bi/screenshots/, file bi/heart_disease_dashboard.pbix
- Tableau Public: <your link>
```

Then commit:

```
git add bi README.md
git commit -m "Add Power BI and Tableau dashboards"
git push
```

## What you can honestly say after building them

"Built interactive Power BI and Tableau dashboards on the cleaned Framingham data and model predictions,
showing 10-year heart disease rate by age, blood pressure, cholesterol, and smoking status, plus a model
performance comparison."

Be ready to explain what a measure or calculated field is, why you picked each chart type, and what the main
pattern in the data is (for example, heart disease rate rises sharply with age and with blood pressure stage).
