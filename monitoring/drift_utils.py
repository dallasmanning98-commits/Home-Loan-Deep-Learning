from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


def _safe_array(x) -> np.ndarray:
    arr = np.asarray(x)
    return arr[~pd.isna(arr)]


def psi(ref: np.ndarray, cur: np.ndarray, bins: np.ndarray) -> float:
    """Population Stability Index for numeric arrays using fixed bins."""
    ref = _safe_array(ref)
    cur = _safe_array(cur)
    if ref.size == 0 or cur.size == 0:
        return float("nan")

    ref_hist, _ = np.histogram(ref, bins=bins)
    cur_hist, _ = np.histogram(cur, bins=bins)

    ref_pct = ref_hist / max(ref_hist.sum(), 1)
    cur_pct = cur_hist / max(cur_hist.sum(), 1)

    # Avoid div-by-zero / log(0)
    eps = 1e-6
    ref_pct = np.clip(ref_pct, eps, 1.0)
    cur_pct = np.clip(cur_pct, eps, 1.0)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def numeric_bins_from_reference(ref: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Quantile bins built from reference distribution (robust to outliers)."""
    ref = _safe_array(ref)
    if ref.size == 0:
        return np.array([0.0, 1.0])
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(ref, qs))
    # If all values identical, create a tiny spread
    if edges.size < 2:
        v = float(ref[0])
        edges = np.array([v - 1e-6, v + 1e-6])
    return edges


def numeric_drift(ref: pd.Series, cur: pd.Series, n_bins: int = 10) -> Dict[str, Any]:
    ref_arr = _safe_array(ref)
    cur_arr = _safe_array(cur)

    out: Dict[str, Any] = {}
    out["missing_rate_ref"] = float(pd.isna(ref).mean())
    out["missing_rate_cur"] = float(pd.isna(cur).mean())

    # Basic stats
    for name, arr in [("ref", ref_arr), ("cur", cur_arr)]:
        if arr.size == 0:
            out[f"mean_{name}"] = None
            out[f"std_{name}"] = None
            out[f"p05_{name}"] = None
            out[f"p50_{name}"] = None
            out[f"p95_{name}"] = None
        else:
            out[f"mean_{name}"] = float(np.mean(arr))
            out[f"std_{name}"] = float(np.std(arr))
            out[f"p05_{name}"] = float(np.quantile(arr, 0.05))
            out[f"p50_{name}"] = float(np.quantile(arr, 0.50))
            out[f"p95_{name}"] = float(np.quantile(arr, 0.95))

    # PSI + KS test
    bins = numeric_bins_from_reference(ref_arr, n_bins=n_bins)
    out["psi"] = psi(ref_arr, cur_arr, bins=bins)

    if ref_arr.size > 0 and cur_arr.size > 0:
        ks = ks_2samp(ref_arr, cur_arr, alternative="two-sided", mode="auto")
        out["ks_stat"] = float(ks.statistic)
        out["ks_pvalue"] = float(ks.pvalue)
    else:
        out["ks_stat"] = None
        out["ks_pvalue"] = None

    return out


def categorical_drift(ref: pd.Series, cur: pd.Series, top_k: int = 20) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["missing_rate_ref"] = float(pd.isna(ref).mean())
    out["missing_rate_cur"] = float(pd.isna(cur).mean())

    ref_f = ref.fillna("__MISSING__").astype(str)
    cur_f = cur.fillna("__MISSING__").astype(str)

    ref_counts = ref_f.value_counts(normalize=True)
    cur_counts = cur_f.value_counts(normalize=True)

    cats = list(ref_counts.head(top_k).index.union(cur_counts.head(top_k).index))
    ref_vec = np.array([ref_counts.get(c, 0.0) for c in cats])
    cur_vec = np.array([cur_counts.get(c, 0.0) for c in cats])

    # PSI for categoricals (treat categories as bins)
    eps = 1e-6
    ref_vec = np.clip(ref_vec, eps, 1.0)
    cur_vec = np.clip(cur_vec, eps, 1.0)
    out["psi"] = float(np.sum((cur_vec - ref_vec) * np.log(cur_vec / ref_vec)))

    # Chi-square test on counts (not proportions)
    ref_raw = ref_f.value_counts()
    cur_raw = cur_f.value_counts()
    cats_all = list(ref_raw.index.union(cur_raw.index))
    ref_c = np.array([ref_raw.get(c, 0) for c in cats_all])
    cur_c = np.array([cur_raw.get(c, 0) for c in cats_all])

    # Filter extremely rare categories to stabilize chi-square
    mask = (ref_c + cur_c) >= 10
    ref_c = ref_c[mask]
    cur_c = cur_c[mask]

    if ref_c.size >= 2:
        chi2, p, dof, _ = chi2_contingency(np.vstack([ref_c, cur_c]))
        out["chi2"] = float(chi2)
        out["chi2_pvalue"] = float(p)
        out["dof"] = int(dof)
    else:
        out["chi2"] = None
        out["chi2_pvalue"] = None
        out["dof"] = None

    out["top_categories_ref"] = ref_counts.head(10).to_dict()
    out["top_categories_cur"] = cur_counts.head(10).to_dict()
    return out


def score_drift(model, preprocess, df_ref: pd.DataFrame, df_cur: pd.DataFrame) -> Dict[str, Any]:
    """Drift on predicted probability distribution (score drift)."""
    Xr = preprocess.transform(df_ref)
    Xc = preprocess.transform(df_cur)
    pr = model.predict_proba(Xr)[:, 1]
    pc = model.predict_proba(Xc)[:, 1]

    bins = numeric_bins_from_reference(pr, n_bins=10)
    out = {
        "psi": psi(pr, pc, bins=bins),
    }
    if pr.size > 0 and pc.size > 0:
        ks = ks_2samp(pr, pc, alternative="two-sided", mode="auto")
        out["ks_stat"] = float(ks.statistic)
        out["ks_pvalue"] = float(ks.pvalue)
        out["mean_ref"] = float(np.mean(pr))
        out["mean_cur"] = float(np.mean(pc))
    return out


def drift_flags_numeric(stats: Dict[str, Any]) -> Dict[str, bool]:
    """Simple thresholds: PSI >= 0.1 (moderate), >=0.25 (major)."""
    psi_v = stats.get("psi")
    if psi_v is None or np.isnan(psi_v):
        return {"moderate": False, "major": False}
    return {"moderate": psi_v >= 0.10, "major": psi_v >= 0.25}


def drift_flags_categorical(stats: Dict[str, Any]) -> Dict[str, bool]:
    psi_v = stats.get("psi")
    if psi_v is None or np.isnan(psi_v):
        return {"moderate": False, "major": False}
    return {"moderate": psi_v >= 0.10, "major": psi_v >= 0.25}
