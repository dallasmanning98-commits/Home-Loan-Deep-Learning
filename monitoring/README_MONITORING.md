# Drift Monitoring (Feature + Score Drift)

This folder gives you **batch drift monitoring** you can run on a schedule (daily/weekly).

## What it detects
- **Feature drift** (numeric + categorical) via PSI and statistical tests
- **Score drift** (predicted probability distribution) via PSI/KS

## Thresholds (simple, common)
- PSI >= 0.10 => moderate drift
- PSI >= 0.25 => major drift

## 1) Build a reference window
Use a stable baseline window (e.g., last quarter of origination data):

```bash
python build_reference_profile.py --csv REF.csv --schema ../artifacts/schema.json --out reference_profile.json
```

## 2) Monitor a new window
```bash
python monitor_drift.py --ref_csv REF.csv --cur_csv CURRENT.csv --schema ../artifacts/schema.json       --model ../artifacts/model.joblib --preprocess ../artifacts/preprocess.joblib       --out_json drift_report.json --out_md drift_report.md
```

Outputs:
- `drift_report.json` (full metrics per feature)
- `drift_report.md` (quick summary)

## Operational notes
- Drift is *not* automatically “bad”; it’s a **smoke alarm**.
- You still need **fresh labels** to confirm performance drift.
