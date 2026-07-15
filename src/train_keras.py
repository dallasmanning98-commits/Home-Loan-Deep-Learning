"""
Train a Keras MLP for loan default prediction.

Example:
  python train_keras.py --csv ../data_raw/lending_club_loans.csv --target not.fully.paid
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="roc_auc"), keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to LendingClub CSV")
    ap.add_argument("--target", required=True, help="Target column name")
    ap.add_argument("--cat", nargs="*", default=["purpose"], help="Categorical columns")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.target]).copy()
    y = df[args.target].astype(int).values
    X = df.drop(columns=[args.target])

    cat_cols = [c for c in args.cat if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train_p = pre.fit_transform(X_train)
    X_test_p = pre.transform(X_test)

    # Class weights for imbalance
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    class_weight = {0: 1.0, 1: float(neg / max(pos, 1))}

    model = build_model(X_train_p.shape[1])
    model.fit(
        X_train_p,
        y_train,
        validation_split=0.2,
        epochs=args.epochs,
        batch_size=args.batch,
        class_weight=class_weight,
        verbose=1,
    )

    probs = model.predict(X_test_p).ravel()
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)

    print(f"Test ROC-AUC: {roc:.4f}")
    print(f"Test PR-AUC:  {pr:.4f}")


if __name__ == "__main__":
    main()
