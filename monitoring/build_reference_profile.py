from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from drift_utils import numeric_drift, categorical_drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Reference CSV (typically training window)")
    ap.add_argument("--schema", default="artifacts/schema.json", help="Schema JSON (feature columns)")
    ap.add_argument("--out", default="reference_profile.json", help="Output profile JSON")
    args = ap.parse_args()

    schema_path = Path(args.schema)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    feature_cols = schema["feature_columns"]
    cat_cols = schema["categorical_columns"]
    num_cols = schema["numeric_columns"]

    df = pd.read_csv(args.csv)
    # Keep only features (ignore extras)
    for c in feature_cols:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[feature_cols]

    profile = {
        "feature_columns": feature_cols,
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
        "n_rows": int(df.shape[0]),
        "columns": {},
    }

    # Store only reference summaries + bins implicitly via quantiles in numeric_drift output
    # We compute drift of ref vs ref to capture reference quantiles and baseline stats.
    for c in num_cols:
        profile["columns"][c] = {"type": "numeric", "ref_stats": numeric_drift(df[c], df[c])}

    for c in cat_cols:
        profile["columns"][c] = {"type": "categorical", "ref_stats": categorical_drift(df[c], df[c])}

    out_path = Path(args.out)
    out_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"Wrote reference profile: {out_path}")

if __name__ == "__main__":
    main()
