"""
cleaning_pipeline.py

Reusable data cleaning pipeline for the Kaggle Titanic dataset.

This module contains the same cleaning logic developed and explained
step-by-step in notebooks/01_data_cleaning.ipynb. Extracting it into a
standalone .py file allows it to be imported and reused in other scripts
or notebooks (e.g. to clean test.csv using the exact same logic).

Usage:
    from cleaning_pipeline import clean_titanic_data
    import pandas as pd

    raw_df = pd.read_csv("data/raw/train.csv")
    cleaned_df = clean_titanic_data(raw_df)
"""

import pandas as pd


def clean_titanic_data(raw_dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Clean a raw Titanic dataset by handling missing values and encoding
    categorical columns.

    Steps performed:
        1. Impute missing 'Age' values with the column median.
        2. Drop the 'Cabin' column (too many missing values to impute reliably).
        3. Impute missing 'Embarked' values with the column mode.
        4. Encode 'Sex' as binary (0 = male, 1 = female).
        5. One-hot encode 'Embarked' (no natural order between categories).

    Parameters
    ----------
    raw_dataframe : pd.DataFrame
        The raw Titanic dataset. Must contain 'Age', 'Cabin', 'Sex',
        and 'Embarked' columns.

    Returns
    -------
    pd.DataFrame
        A cleaned copy of the dataset with no missing values and all
        categorical columns converted to numeric form.
    """
    # Work on a copy so the caller's original DataFrame is never mutated
    cleaned_dataframe = raw_dataframe.copy()

    # 1. Impute Age with the median (robust to outliers/skew)
    age_median = cleaned_dataframe['Age'].median()
    cleaned_dataframe['Age'] = cleaned_dataframe['Age'].fillna(age_median)

    # 2. Drop Cabin (~77% missing — too sparse to impute reliably)
    cleaned_dataframe = cleaned_dataframe.drop('Cabin', axis=1)

    # 3. Impute Embarked with the mode (only ~0.2% missing)
    embarked_mode = cleaned_dataframe['Embarked'].mode()[0]
    cleaned_dataframe['Embarked'] = cleaned_dataframe['Embarked'].fillna(embarked_mode)

    # 4. Encode Sex as binary (male=0, female=1)
    cleaned_dataframe['Sex'] = cleaned_dataframe['Sex'].map({'male': 0, 'female': 1})

    # 5. One-hot encode Embarked (nominal/unordered category)
    cleaned_dataframe = pd.get_dummies(
        cleaned_dataframe, columns=['Embarked'], drop_first=True
    )
    embarked_cols = [c for c in cleaned_dataframe.columns if c.startswith('Embarked_')]
    cleaned_dataframe[embarked_cols] = cleaned_dataframe[embarked_cols].astype(int)

    return cleaned_dataframe


if __name__ == "__main__":
    # Allows running this file directly: python src/cleaning_pipeline.py
    raw_df = pd.read_csv("data/raw/train.csv")
    cleaned_df = clean_titanic_data(raw_df)
    cleaned_df.to_csv("data/processed/cleaned_titanic_data.csv", index=False)
    print(f"Cleaned data saved. Shape: {cleaned_df.shape}")
