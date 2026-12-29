"""Statistical analysis: paired request-level bootstrap CIs, Wilcoxon + Holm-Bonferroni, seed strata.

Strictly separates request-level paired uncertainty from independent RL seed variance.
Refuses missing paired request IDs or absent provenance metadata.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _compute_stat(arr: np.ndarray, stat: str) -> float:
    if stat == "mean":
        return float(np.mean(arr))
    if stat == "median" or stat == "p50":
        return float(np.median(arr))
    if stat == "p95":
        return float(np.quantile(arr, 0.95))
    if stat == "p99":
        return float(np.quantile(arr, 0.99))
    raise ValueError(f"Unsupported statistic: {stat!r}")


def request_level_ci(
    values,
    *,
    stat: str = "p95",
    seed: int = 17,
    resamples: int = 5000,
) -> dict[str, Any]:
    """Bootstrap 95% CI for a single-method request-level statistic (mean/p50/p95/p99)."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(float(v))], dtype=float)
    n = len(arr)
    if n == 0:
        return {"stat": stat, "n": 0, "estimate": None, "ci95_lower": None, "ci95_upper": None}
    rng = np.random.default_rng(seed)
    boot = np.empty(resamples, dtype=float)
    for k in range(resamples):
        idx = rng.integers(0, n, size=n)
        boot[k] = _compute_stat(arr[idx], stat)
    return {
        "stat": stat,
        "n": n,
        "estimate": _compute_stat(arr, stat),
        "ci95_lower": float(np.quantile(boot, 0.025)),
        "ci95_upper": float(np.quantile(boot, 0.975)),
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }


def paired_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    metric: str = "e2e_ms",
    *,
    stat: str = "mean",
    seed: int = 17,
    resamples: int = 10000,
) -> dict[str, Any]:
    """Paired request-level bootstrap for difference (A - B) and ratio (A / B).

    Preserves 1-to-1 request_id pairing across resamples. Refuses missing/unmatched requests.
    """
    if "request_id" not in a.columns or "request_id" not in b.columns:
        raise ValueError("Both tables must contain 'request_id'")
    if metric not in a.columns or metric not in b.columns:
        raise ValueError(f"Both tables must contain metric {metric!r}")

    df = a[["request_id", metric]].merge(
        b[["request_id", metric]],
        on="request_id",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if len(df) != len(a) or len(df) != len(b):
        raise ValueError("Missing paired requests: methods not comparable")

    valid = df.dropna(subset=[f"{metric}_a", f"{metric}_b"])
    excluded = len(df) - len(valid)
    if len(valid) == 0:
        raise ValueError(f"No non-null paired values for metric {metric!r}")

    va = valid[f"{metric}_a"].to_numpy(dtype=float)
    vb = valid[f"{metric}_b"].to_numpy(dtype=float)
    n = len(va)
    rng = np.random.default_rng(seed)

    boot_diff = np.empty(resamples, dtype=float)
    boot_ratio = np.empty(resamples, dtype=float)
    for k in range(resamples):
        idx = rng.integers(0, n, size=n)
        sa = _compute_stat(va[idx], stat)
        sb = _compute_stat(vb[idx], stat)
        boot_diff[k] = sa - sb
        boot_ratio[k] = (sa / sb) if abs(sb) > 1e-12 else float("nan")

    point_a = _compute_stat(va, stat)
    point_b = _compute_stat(vb, stat)
    point_diff = point_a - point_b
    point_ratio = (point_a / point_b) if abs(point_b) > 1e-12 else None

    finite_ratios = boot_ratio[np.isfinite(boot_ratio)]
    ratio_ci = (
        [float(np.quantile(finite_ratios, 0.025)), float(np.quantile(finite_ratios, 0.975))]
        if len(finite_ratios)
        else [None, None]
    )

    p_value = paired_wilcoxon_pvalue(va, vb)

    return {
        "metric": metric,
        "stat": stat,
        "a_estimate": float(point_a),
        "b_estimate": float(point_b),
        "a_minus_b_mean": float(point_diff) if stat == "mean" else float(np.mean(va - vb)),
        "a_minus_b": float(point_diff),
        "ci95_lower": float(np.quantile(boot_diff, 0.025)),
        "ci95_upper": float(np.quantile(boot_diff, 0.975)),
        "a_over_b": float(point_ratio) if point_ratio is not None else None,
        "ratio_ci95_lower": ratio_ci[0],
        "ratio_ci95_upper": ratio_ci[1],
        "wilcoxon_p_value": p_value,
        "n_paired": int(n),
        "n_excluded_nan": int(excluded),
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
    }


def paired_wilcoxon_pvalue(va: np.ndarray, vb: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value, safely returning 1.0 on identical samples."""
    diff = np.asarray(va, dtype=float) - np.asarray(vb, dtype=float)
    if np.all(np.abs(diff) <= 1e-15):
        return 1.0
    from scipy.stats import wilcoxon

    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    p = float(res.pvalue)
    return 1.0 if math.isnan(p) else p


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni multiple-comparison adjustment."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adjusted: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    rejected_so_far = True
    for rank, (name, raw_p) in enumerate(items):
        p = float(raw_p)
        adj = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj
        threshold = alpha / (m - rank)
        reject = rejected_so_far and (p <= threshold)
        if not reject:
            rejected_so_far = False
        adjusted[name] = {
            "raw_p_value": p,
            "adjusted_p_value": adj,
            "holm_threshold": threshold,
            "reject_null": bool(reject),
            "alpha": float(alpha),
            "rank": rank + 1,
            "num_comparisons": m,
        }
    return adjusted


def aggregate_seed_strata(
    seed_summaries: list[dict[str, Any]],
    metrics: tuple[str, ...] = ("p95_e2e_ms", "p95_ttft_ms", "bytes_per_request", "slo_attainment", "goodput_rps"),
) -> dict[str, Any]:
    """Summarize variability across independent RL training seeds (separate from request CIs)."""
    if not seed_summaries:
        return {"n_seeds": 0, "metrics": {}}
    out: dict[str, Any] = {}
    for m in metrics:
        vals = [float(s[m]) for s in seed_summaries if m in s and s[m] is not None and not math.isnan(float(s[m]))]
        if not vals:
            out[m] = {"n": 0, "mean": None, "std": None, "min": None, "max": None}
        else:
            arr = np.asarray(vals, dtype=float)
            out[m] = {
                "n": len(vals),
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=1)) if len(vals) > 1 else 0.0,
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
    return {"n_seeds": len(seed_summaries), "metrics": out}
