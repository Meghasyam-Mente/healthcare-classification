# Getting Started (from zero)

This guide assumes you have never run a data science project before. Follow it in order.

## 1. What are we doing? (the 5-year-old version)

Imagine a doctor looks at a picture of a tiny lump and has to say "dangerous" or "not dangerous."
We want to teach a computer to do the same thing.

1. We show the computer **lots of old pictures where we already know the answer** (this is the *training* part, like a kid studying flash cards).
2. We keep some pictures **hidden** and test the computer on them later (this is the *test* part, like a surprise quiz, so it cannot cheat by memorizing).
3. We **grade the quiz** to see how good the computer is.
4. We try **two different kinds of computer students** and see which one does better.

That is the whole project. Everything else is just the details.

## 2. The data we use

The **Breast Cancer Wisconsin (Diagnostic)** dataset. It is real medical research data from the UCI
Machine Learning Repository, and it comes inside scikit-learn, so there is nothing to download.

- **569 patients** (569 rows in the table).
- For each patient, **30 numbers** measured from a biopsy image of cell nuclei (size, texture, smoothness, and so on).
- A **label**: `malignant` (dangerous) or `benign` (not dangerous).

Our computer's job: look at the 30 numbers and guess the label.

## 3. Words you will see

| Word | Simple meaning |
|---|---|
| **Feature** | One measurement about a patient (a column in the table). |
| **Label / target** | The answer we want to guess (`malignant` or `benign`). |
| **Training set** | The 80% of patients the computer studies. |
| **Test set** | The 20% kept hidden for the surprise quiz. |
| **Cleaning** | Fixing messy data: duplicates, blanks, odd symbols. |
| **Encoding** | Turning words into numbers, because computers only do math. |
| **Logistic Regression** | Student #1. Gives each measurement a weight and adds them up to make a guess. Simple and fast. |
| **Random Forest** | Student #2. 300 small decision trees that each vote, like asking 300 doctors and going with the majority. |
| **Precision** | When the computer says "dangerous," how often is it right? High precision means few false alarms. |
| **Recall** | Of all the truly dangerous cases, how many did the computer catch? High recall means few missed cases. In medicine, a missed case is usually the worse mistake, so recall matters a lot. |
| **F1** | One number that blends precision and recall. |
| **ROC AUC** | How well the computer ranks dangerous cases above safe ones. 1.0 is perfect. 0.5 is a coin flip. |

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

Run it:

```
python train.py --builtin
```

After a few seconds you will see a table with both models and their scores, and a new folder
called `reports/` appears with `results.md`, `results.json`, `roc_curves.png`, and
`confusion_matrices.png`. Open the two pictures.

## 6. How to read your results

- **ROC curves picture:** a curve hugging the top-left corner is good. Both models should look close to that.
- **Confusion matrices picture:** a 2 by 2 grid. The big numbers on the diagonal are correct guesses. The off-diagonal numbers are mistakes. The bottom-left box is **missed dangerous cases**, which is the mistake we care about most.
- **The table:** compare the two models. Which has higher recall? Which has higher precision? Is the gap big or tiny? With a test set this small (114 patients), tiny gaps may just be luck, and the 5-fold cross-validation column helps you judge that.

## 7. What each file does

| File | Job |
|---|---|
| `train.py` | The main script you run. Splits data, trains both models, grades them, saves reports. |
| `src/data.py` | Loads the data and cleans it. Reports how many rows it changed. |
| `src/pipeline.py` | Turns words into numbers, fills blanks, scales numbers, and defines the two models. |
| `src/evaluate.py` | Calculates precision, recall, F1, ROC AUC, and draws the pictures. |
| `tests/test_smoke.py` | Small checks that the code still works. Run with `python -m pytest`. |

## 8. Put it on GitHub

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
Your 7 commits (the step-by-step history) will show on the repository page.

Before pushing, run `python train.py --builtin` once and commit the results so people can see them:

```
git add reports
git commit -m "Add results from the built-in dataset"
```

## 9. Make it truly yours

Do at least two of these. They turn a tutorial into your own project, and give you real things to say in an interview.

1. Write your findings in the README: which model won, by how much, and why recall matters more than precision here.
2. Change one thing and see what happens. For example, change `n_estimators=300` to `50` in `src/pipeline.py` and rerun. Write down what changed.
3. Add a third model (for example `GradientBoostingClassifier` from scikit-learn) in `make_models`.
4. Find a second, bigger healthcare dataset (UCI or Kaggle), download the CSV into `data/raw/`, and run it with `python train.py --data data/raw/yourfile.csv --target label_column`.

## 10. What you can honestly say on your resume afterwards

After you have run it and understand it, this is true: "Compared Logistic Regression and Random Forest
classifiers on the 569-record Breast Cancer Wisconsin dataset, scoring them on precision, recall, F1,
and ROC AUC after cleaning data, encoding features, and splitting train/test sets."

Use the number of records and the scores that **your** run prints. Be ready to explain every word in that sentence.

## If you get stuck

Copy the exact error message from the terminal and paste it to Claude, along with what you typed.
