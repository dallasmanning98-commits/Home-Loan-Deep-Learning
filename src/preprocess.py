"""
Preprocessing utilities for Lending Club default prediction.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def make_preprocess_pipeline(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Scale numeric features and one-hot encode categoricals."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def load_split(
    csv_path: str,
    target: str,
    cat_cols: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Load CSV and return stratified train/test split."""
    df = pd.read_csv(csv_path).dropna(subset=[target]).copy()
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    for c in cat_cols:
        if c not in X.columns:
            raise ValueError(f"Missing categorical column: {c}")

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
