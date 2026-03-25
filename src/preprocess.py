from __future__ import annotations

from pathlib import Path

import pandas as pd


RAW_DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "Telco-Customer-Churn.csv"
)


def load_churn_data(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or RAW_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python src/download_data.py` first."
        )

    df = pd.read_csv(path)
    return df


def clean_churn_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
        cleaned["TotalCharges"].median()
    )
    cleaned["Churn"] = cleaned["Churn"].map({"Yes": 1, "No": 0})

    cleaned = cleaned.drop(columns=["customerID"])
    return cleaned


def get_feature_target_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    return X, y


def get_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = df.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric_columns, categorical_columns
