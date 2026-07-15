from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import pandas as pd
import numpy as np

from drift_utils import numeric_drift, categorical_drift, score_drift, drift_flags_numeric, drift_flags_categorical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref_csv", required=True, help="Reference CSV (baseline window)")
    ap.add_argument("--cur_csv", required=True, help="Current CSV (monitoring window)")
    ap.add_argument("--schema", default="artifacts/schema.json", help="Schema JSON (feature columns)")
    ap.add_argument("--model", default="artifacts/model.joblib", help="Model joblib")
    ap.add_argument("--preprocess", default="artifacts/preprocess.joblib", help="Preprocess joblib")
    ap.add_argument("--out_json", default="drift_report.json", help="Output JSON report")
    ap.add_argument("--out_md", default="drift_report.md", help="Output Markdown summary")
    args = ap.parse_args()

    schema_path = Path(args.schema)
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    feature_cols = schema["feature_columns"]
    cat_cols = schema["categorical_columns"]
    num_cols = schema["numeric_columns"]

    ref = pd.read_csv(args.ref_csv)
    cur = pd.read_csv(args.cur_csv)

    # Ensure expected columns exist
    for c in feature_cols:
        if c not in ref.columns:
            ref[c] = np.nan
        if c not in cur.columns:
            cur[c] = np.nan

    ref = ref[feature_cols]
    cur = cur[feature_cols]

    report: Dict[str, Any] = {
        "ref_rows": int(ref.shape[0]),
        "cur_rows": int(cur.shape[0]),
        "numeric": {},
        "categorical": {},
        "flags": {"major": [], "moderate": []},
    }

    # Feature drift
    for c in num_cols:
        stats = numeric_drift(ref[c], cur[c])
        flags = drift_flags_numeric(stats)
        report["numeric"][c] = stats
        if flags["major"]:
            report["flags"]["major"].append(c)
        elif flags["moderate"]:
            report["flags"]["moderate"].append(c)

    for c in cat_cols:
        stats = categorical_drift(ref[c], cur[c])
        flags = drift_flags_categorical(stats)
        report["categorical"][c] = stats
        if flags["major"]:
            report["flags"]["major"].append(c)
        elif flags["moderate"]:
            report["flags"]["moderate"].append(c)

    # Score drift (prediction distribution)
    model = joblib.load(args.model)
    preprocess = joblib.load(args.preprocess)
    report["score_drift"] = score_drift(model, preprocess, ref, cur)

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Markdown summary
    major = report["flags"]["major"]
    moderate = report["flags"]["moderate"]
    psi_score = report["score_drift"].get("psi")

    md = []
    md.append("# Drift Monitoring Report\n")
    md.append(f"- Reference rows: **{report['ref_rows']:,}**\n")
    md.append(f"- Current rows: **{report['cur_rows']:,}**\n")
    md.append(f"- Score PSI (prediction drift): **{psi_score:.4f}**\n" if psi_score is not None else "- Score PSI: **n/a**\n")
    md.append("\n## Flags\n")
    md.append(f"- **Major drift (PSI ≥ 0.25):** {', '.join(major) if major else 'None'}\n")
    md.append(f"- **Moderate drift (PSI ≥ 0.10):** {', '.join(moderate) if moderate else 'None'}\n")
    md.append("\n## Next actions\n")
    md.append("- If **major** drift appears in key underwriting drivers, re-check data pipeline changes, population changes, and model calibration.\n")
    md.append("- If score drift is high, validate performance on fresh labeled outcomes and consider retraining.\n")

    Path(args.out_md).write_text("".join(md), encoding="utf-8")
    print(f"Wrote: {args.out_json} and {args.out_md}")

if __name__ == "__main__":
    main()
