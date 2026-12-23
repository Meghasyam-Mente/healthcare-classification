# Getting Started (from zero)

This guide assumes you have never run a data science project before. Follow it in order.

## 1. What are we doing? (the 5-year-old version)

Imagine a doctor looks at a checkup sheet (age, blood pressure, cholesterol, smoking) and has to guess:
"Will this person have heart trouble in the next 10 years?" We want to teach a computer to make that guess.

1. We show the computer **thousands of old checkup sheets where we already know what happened later** (this is *training*, like a kid studying flash cards).
2. We keep some sheets **hidden** and quiz the computer on them afterwards (this is *testing*, a surprise quiz so it cannot cheat by memorizing).
3. We **grade the quiz**.
4. We try **two different kinds of computer students** and see which one does better.

That is the whole project. Everything else is just the details.

## 2. The data we use

The **Framingham Heart Study** dataset. Framingham is a town in Massachusetts where researchers have followed residents' health for decades.
This is a well-known public extract of that study (published on Kaggle for a machine-learning competition).

- **4,240 patients** (4,240 rows in the table).
- **15 facts about each patient** at the first checkup: sex, age, education level, whether they smoke and how much, blood pressure medication, prior stroke, hypertension, diabetes, cholesterol, blood pressure, BMI, heart rate, and blood glucose.
- **One answer column**, `TenYearCHD`: did this patient develop coronary heart disease within 10 years? `1` means yes, `0` means no.

Two things make this dataset realistic and good for learning:

- **Messy gaps.** Some patients have blank values (for example 388 are missing a glucose reading). Real hospital data is like this, and we must handle it.
- **Imbalance.** Only about **15 in 100** patients developed heart disease. The "yes" cases are rare. This changes how we grade the computer (see section 6).

## 3. Words you will see

| Word | Simple meaning |
|---|---|
| **Feature** | One fact about a patient (a column in the table). |
| **Label / target** | The answer we want to guess (`TenYearCHD`). |
| **Training set** | The 80% of patients the computer studies. |
| **Test set** | The 20% kept hidden for the surprise quiz. |
| **Cleaning** | Fixing messy data: duplicates, blanks, odd symbols. |
| **Imputation** | Filling a blank with a sensible guess (we use the typical value). |
| **Encoding** | Turning words into numbers, because computers only do math. |
| **Class imbalance** | One answer is much rarer than the other (here, "yes" is about 15%). |
| **Logistic Regression** | Student #1. Gives each fact a weight and adds them up to make a guess. Simple and fast. |
| **Random Forest** | Student #2. 300 small decision trees that each vote, like asking 300 doctors and going with the majority. |
| **Precision** | When the computer says "will get heart disease," how often is it right? High precision means few false alarms. |
| **Recall** | Of all the people who truly got heart disease, how many did the computer catch? High recall means few missed cases. In medicine, a missed case is usually the worse mistake. |
| **F1** | One number that blends precision and recall. |
| **ROC AUC** | How well the computer ranks risky patients above safe ones. 1.0 is perfect, 0.5 is a coin flip. |

## 4. Set up your computer (one time)

You need three free things.

**A. Python.** Download from https://www.python.org/downloads/ and install it.
On Windows, tick the box **"Add python.exe to PATH"** on the first installer screen.

**B. Git.** Download from https://git-scm.com/downloads and install it with the default options.

**C. A terminal.** This is a window where you type commands.
- Windows: press the Windows key, type `PowerShell`, press Enter.
- Mac: press Cmd+Space, type `Terminal`, press Enter.

Check that things installed. Type each line and press Enter:

```
python --version      (on Mac, use: python3 --version)
git --version
```

Each should print a version number. If one says "not found," reinstall that program.

## 5. Run the project

Unzip `healthcare-classification.zip`, then in the terminal go into the folder:

```
cd path/to/healthcare-classification
```

(Tip: type `cd ` with a space, then drag the folder into the terminal window.)

Create a clean workspace for this project, so it does not mix with other things on your computer:

```
python -m venv .venv
```

Turn the workspace on:

```
Windows PowerShell:   .venv\Scripts\Activate.ps1
Mac / Linux:          source .venv/bin/activate
```

You should now see `(.venv)` at the start of your line. Install the tools the project needs:

```
pip install -r requirements.txt
```

Download the dataset (one command, saves `data/raw/framingham.csv`):

```
python scripts/download_data.py
```

If that download is blocked on your network, get the same file by hand: open
https://github.com/GauravPadawe/Framingham-Heart-Study, click `framingham.csv`, click the download button,
and put the file in `data/raw/`.

Run the experiment:

```
python train.py --data data/raw/framingham.csv --target TenYearCHD
```

After a few seconds you will see the cleaning summary and a table with both models. A new folder called
`reports/` appears with `results.md`, `results.json`, `roc_curves.png`, and `confusion_matrices.png`. Open the two pictures.

Now run it a second time with one setting changed, and compare:

```
python train.py --data data/raw/framingham.csv --target TenYearCHD --class-weight none --out reports_unweighted
```

## 6. How to read your results (the important part)

**Why accuracy would fool us.** About 85 in 100 patients do *not* develop heart disease. A lazy computer that
always answers "no" would be right 85% of the time and catch **zero** sick patients. That is why we do not use
plain accuracy. We use recall, precision, F1, and ROC AUC instead.

**What `--class-weight` does.** By default we run with `balanced`, which tells the computer "the rare 'yes'
cases matter more, pay extra attention to them." With `none`, the computer plays it safe and mostly says "no."
Compare your two runs and look at the **Recall** column. You should see recall jump when the weighting is on,
and precision fall. That trade-off (catching more real cases but raising more false alarms) is the main finding of the project.

**Reading the numbers.** Expect modest scores. Predicting heart disease from a single checkup is hard, and a
ROC AUC around 0.7 is typical for this dataset. That is fine and honest. Do not be alarmed, and do not
"fix" it by tricks that leak the answer into the training data.

**Reading the pictures.**
- *ROC curves:* the higher a curve bows above the dashed diagonal line, the better. Both models should sit modestly above it.
- *Confusion matrices:* a 2 by 2 grid. Correct guesses are on the diagonal. The bottom-left box is **missed heart-disease cases**, which is the mistake we care about most.

**The 5-fold column** repeats the training on 5 different slices of the training data. If the scores barely change
between slices (small ± number), the result is stable and not just luck.

## 7. What each file does

| File | Job |
|---|---|
| `scripts/download_data.py` | Downloads the dataset into `data/raw/`. |
| `train.py` | The main script you run. Splits data, trains both models, grades them, saves reports. |
| `src/data.py` | Loads and cleans the data. Reports how many rows it changed and which columns have blanks. |
| `src/pipeline.py` | Fills blanks, scales numbers, encodes words, and defines the two models. |
| `src/evaluate.py` | Calculates precision, recall, F1, ROC AUC, and draws the pictures. |
| `scripts/export_for_bi.py` | Makes the CSV files that Power BI and Tableau load (in `bi/`). |
| `BI_DASHBOARDS.md` | Step-by-step dashboard instructions for both tools. |
| `tests/test_smoke.py` | Small checks that the code still works. Run with `python -m pytest`. |

## 8. Build the dashboards (Power BI and Tableau)

After the model runs, turn the results into two dashboards. Run `python scripts/export_for_bi.py`, then follow
`BI_DASHBOARDS.md`. Power BI Desktop is free but Windows-only; Tableau Public is free on Windows and Mac.

## 9. Put it on GitHub

GitHub is a website that stores your code publicly, so recruiters can see it.

1. Make a free account at https://github.com.
2. Click **New repository**. Name it `healthcare-classification`. Leave "Add a README" **unticked**. Click **Create repository**.
3. GitHub shows a page with a web address like `https://github.com/YOUR-NAME/healthcare-classification.git`. Copy it.
4. In your terminal, inside the project folder:

```
git remote add origin https://github.com/YOUR-NAME/healthcare-classification.git
git push -u origin main
```

A browser window may open asking you to sign in to GitHub. Do that, and your code uploads.
Your step-by-step commit history will show on the repository page.

Before pushing, commit your results so people can see them:

```
git add reports
git commit -m "Add results on the Framingham dataset"
```

(The raw CSV is deliberately not committed. The README tells people how to download it.)

## 10. Make it truly yours

Do at least two of these. They turn a tutorial into your own project and give you real things to say in an interview.

1. Write your findings in the README: which model won, by how much, what the class-weight trade-off showed, and which mistake matters more in healthcare and why.
2. Change one thing and see what happens. For example, change `n_estimators=300` to `50` in `src/pipeline.py` and rerun. Write down what changed.
3. Add a third model (for example `GradientBoostingClassifier` from scikit-learn) in `make_models`.
4. Look at which features matter most (Logistic Regression coefficients or Random Forest `feature_importances_`) and write two sentences on whether the top ones make medical sense (age, blood pressure, and cholesterol usually rank high).

## 11. What you can honestly say on your resume afterwards

After you have run it and understand it, this is true: "Compared Logistic Regression and Random Forest
classifiers on the 4,240-record Framingham Heart Study dataset, scoring them on precision, recall, F1, and
ROC AUC after cleaning data, imputing missing values, encoding features, and splitting train/test sets."

If you also build the Power BI and Tableau dashboards, you can add: "Built interactive Power BI and Tableau
dashboards on the cleaned data and model predictions, showing 10-year heart disease rate by age, blood pressure,
cholesterol, and smoking status." Say that only after you have built them.

Use the record count and scores that **your** run prints. Be ready to explain every word in that sentence,
especially why accuracy alone would be misleading on this dataset.

## If you get stuck

Copy the exact error message from the terminal and paste it to Claude, along with what you typed.
