# DS-Internship-Week2: Titanic Data Cleaning Pipeline

## Overview

This project implements a complete, well-documented data cleaning pipeline for the
[Kaggle Titanic dataset](https://www.kaggle.com/c/titanic/data). It was built as a
Week 2 Data Science internship submission, demonstrating industry-standard practices
for missing-value handling, categorical encoding, and reusable pipeline design using
Python and Pandas.

## Project Structure

```
DS-Internship-Week2/
│
├── data/
│   ├── raw/
│   │   └── train.csv                  # Original, untouched Kaggle dataset
│   └── processed/
│       └── cleaned_titanic_data.csv   # Final cleaned output
│
├── notebooks/
│   └── 01_data_cleaning.ipynb         # Step-by-step, documented cleaning notebook
│
├── src/
│   └── cleaning_pipeline.py           # Reusable, standalone cleaning function
│
├── README.md
├── requirements.txt
└── .gitignore
```

## What This Project Does

1. **Loads** the raw Titanic training dataset (`train.csv`) with Pandas.
2. **Identifies missing values** across all columns, with focused inspection of
   `Age` and `Cabin`.
3. **Imputes `Age`** missing values using the **median** (robust to outlier/skew,
   beginner-appropriate for a moderately-missing numeric column, ~20% missing).
4. **Drops `Cabin`** entirely (~77% missing — too sparse to impute reliably).
5. **Imputes `Embarked`** missing values using the **mode** (only 2 rows affected).
6. **Encodes `Sex`** using binary mapping (`male=0`, `female=1`) — appropriate since
   it has exactly two unordered categories.
7. **Encodes `Embarked`** using **one-hot encoding** (`pd.get_dummies`) — appropriate
   since it has three unordered (nominal) categories, avoiding a false ordinal
   relationship that plain label encoding would introduce.
8. **Packages all steps** into a single reusable function, `clean_titanic_data()`,
   available both inside the notebook and as a standalone module
   (`src/cleaning_pipeline.py`).
9. **Exports** the final cleaned dataset to `data/processed/cleaned_titanic_data.csv`.

## How to Run

### Option 1: Run the Jupyter Notebook
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_data_cleaning.ipynb
```
Run all cells top to bottom (Cell → Run All). The notebook is self-contained and
includes markdown explanations before every major step.

### Option 2: Run the Standalone Pipeline Script
```bash
pip install -r requirements.txt
python src/cleaning_pipeline.py
```
This regenerates `data/processed/cleaned_titanic_data.csv` directly.

## Key Design Decisions

| Decision | Reasoning |
|---|---|
| Median imputation for `Age` | Robust to outliers/skew; simple, well-established, and appropriately scoped for Week 2 (no model-based imputation) |
| Drop `Cabin` | ~77% missing — far past the common ~50–60% threshold where imputation stops being reliable |
| Mode imputation for `Embarked` | Only 0.2% missing; mode is the standard low-risk fill for categorical data with minimal missingness |
| Binary mapping for `Sex` | Exactly 2 unordered categories — simplest correct encoding, no added columns needed |
| One-hot encoding for `Embarked` | 3 unordered categories — avoids implying a false rank/order that label encoding would introduce |
| `drop_first=True` in one-hot encoding | Avoids redundant columns (the last category is fully inferable from the others) |

## Data Source

Kaggle Titanic Competition: https://www.kaggle.com/c/titanic/data

## Requirements

See `requirements.txt`. Core dependencies: `pandas`, `numpy`, `jupyter`.

## Possible Future Improvements (Beyond Week 2 Scope)

- Feature engineering (e.g. extracting titles from `Name`, family size from `SibSp`+`Parch`)
- Outlier detection/treatment for `Fare`
- More advanced imputation (KNN-based, regression-based) for `Age`
- Train/test split and baseline model training (Week 3+ material)
