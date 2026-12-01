"""Model monitoring: is the live model still as good as it was when it was trained?

Three checks, each compared with a reference saved inside the model at training time:

1. **Accuracy** - the deployed model is re-run for every forecast origin since it was trained (using only
   data available at that origin), and its errors are compared with its errors on the held-out
   calibration window. This needs no stored predictions: features are built point-in-time, so a
   "replayed" forecast is exactly the forecast the API would have served.
2. **Interval coverage** - the share of actuals inside the 80% split-conformal interval. Conformal
   intervals are only guaranteed while the data look like the calibration data, so a coverage drop is
   an early sign that the error distribution has shifted.
3. **Input drift** - Population Stability Index (PSI) of the model's key inputs (and the level of the
   series) in the last week against the training data, judged against how much PSI normally varies
   from week to week in the training history (see ``reference_profile``).

Each check returns ``ok`` / ``warn`` / ``alert``; the overall status is the worst of them. Input drift can
only warn: the model uses inputs relative to the latest value, so a shift in inputs matters only if it
also degrades accuracy or coverage, which the first two checks measure directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .features import build_dataset, training_rows

# Inputs to watch. lag_0 is the absolute level of the grid: not a model feature, but a shift in it is
# the clearest sign that the grid's mix has changed (e.g. winter, coal/gas returning, a wind drought).
MIN_DRIFTED = 2
MONITORED = ["lag_0", "std_24h", "change_24h", "mean_7d_rel", "same_slot_last_week_rel"]
N_BINS = 10


@dataclass(frozen=True)
class Thresholds:
    mae_ratio_warn: float = 1.3      # live MAE / reference MAE
    mae_ratio_alert: float = 1.6
    # Percentage points below nominal. Errors within a week are correlated, so weekly coverage of an
    # unchanged model swings widely (61-87% for an 80% interval in simulation); a level shift drove it
    # to 28-40%. Recalibrate these after a few weeks of real reports.
    coverage_drop_warn: float = 20.0
    coverage_drop_alert: float = 30.0
    psi_alert: float = 0.25          # fallback only, for profiles without a weekly baseline
    min_rows: int = 200


THRESHOLDS = Thresholds()
LEVELS = {"ok": 0, "warn": 1, "alert": 2, "insufficient_data": -1}


# ----------------------------------------------------------------- reference profile (at training)
def _bin_edges(values: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Inner decile cut points (finite, so the profile stays JSON-serialisable on /model)."""
    return np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1))[1:-1])


def _proportions(values: np.ndarray, inner_edges) -> np.ndarray:
    edges = np.concatenate([[-np.inf], np.asarray(inner_edges, float), [np.inf]])
    counts, _ = np.histogram(values, bins=edges)
    return counts / max(counts.sum(), 1)


def reference_profile(y: pd.Series, origin_stride: int = 2, window_days: int = 7) -> dict:
    """Binned distribution of each monitored input over the training data, plus its normal weekly variation.

    Half-hourly inputs are strongly autocorrelated, so a single week behaves like far fewer independent
    samples than its 336 points, and PSI between two ordinary weeks is large. Fixed textbook thresholds
    (0.1 / 0.25) therefore raise false alarms. Instead, the PSI of every past ``window_days`` window against
    the training profile is computed, and live drift is judged against that empirical distribution.
    """
    rows = training_rows(y, origin_stride=origin_stride)
    rows = rows[rows["horizon"] == 1]
    start, end = rows["origin"].min(), rows["origin"].max()
    profile = {}
    for col in MONITORED:
        v = rows[col].dropna().to_numpy()
        edges = _bin_edges(v)
        props = _proportions(v, edges)
        weekly = []
        w_start = start
        while w_start + pd.Timedelta(days=window_days) <= end:
            w = rows.loc[(rows["origin"] >= w_start) & (rows["origin"] < w_start + pd.Timedelta(days=window_days)), col]
            if w.notna().sum() >= 50:
                weekly.append(psi(props, _proportions(w.dropna().to_numpy(), edges)))
            w_start += pd.Timedelta(days=window_days)
        weekly = np.asarray(weekly) if weekly else np.asarray([np.nan])
        profile[col] = {"edges": edges.tolist(), "proportions": props.tolist(), "mean": float(v.mean()),
                        "n": int(len(v)), "n_weeks": int(np.isfinite(weekly).sum()),
                        "weekly_psi_p95": float(np.nanquantile(weekly, 0.95)),
                        "weekly_psi_max": float(np.nanmax(weekly))}
    return profile


# ----------------------------------------------------------------- checks
def psi(reference: np.ndarray, current: np.ndarray, eps: float = 1e-4) -> float:
    """Population Stability Index between two binned distributions (same bins)."""
    r = np.clip(np.asarray(reference, float), eps, None)
    c = np.clip(np.asarray(current, float), eps, None)
    r, c = r / r.sum(), c / c.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def _level(value: float, warn: float, alert: float) -> str:
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def replay(model, y: pd.Series, since: pd.Timestamp, origin_stride: int = 4) -> pd.DataFrame:
    """Forecasts the model would have issued at every origin after ``since``, with their outcomes."""
    observed = y.dropna()
    origins = observed.index[(observed.index > since)][::origin_stride]
    if len(origins) == 0:
        return pd.DataFrame()
    rows = build_dataset(y, origins=origins)
    rows = rows.dropna(subset=model.features + ["lag_0", "target"])
    if rows.empty:
        return pd.DataFrame()
    return model.predict_rows(rows)


def check(model, y: pd.Series, window_days: int = 7, thresholds: Thresholds = THRESHOLDS) -> dict:
    """Run all monitoring checks for ``model`` on the recent series ``y``."""
    meta = model.metadata
    ref = meta.get("monitoring_reference")
    trained_until = pd.Timestamp(meta["trained_until"])
    window_start = max(trained_until, y.dropna().index.max() - pd.Timedelta(days=window_days))
    result: dict = {
        "model_trained_until": trained_until.isoformat(),
        "window_start": window_start.isoformat(),
        "window_end": y.dropna().index.max().isoformat(),
        "checks": {},
    }

    # --- accuracy and coverage on forecasts issued since training
    preds = replay(model, y, since=window_start)
    n = len(preds)
    result["n_forecast_rows"] = n
    if ref is None:
        result["checks"]["accuracy"] = {"status": "insufficient_data", "reason": "model has no reference profile"}
    elif n < thresholds.min_rows:
        reason = f"only {n} forecast rows with known outcomes since the model was trained"
        result["checks"]["accuracy"] = {"status": "insufficient_data", "reason": reason}
        result["checks"]["interval_coverage"] = {"status": "insufficient_data", "reason": reason}
    else:
        err = (preds["point"] - preds["target"]).abs()
        live_mae = float(err.mean())
        ref_mae = ref["calibration_mae"]
        ratio = live_mae / ref_mae
        hours = np.ceil(preds["horizon"] / 2).astype(int)
        result["checks"]["accuracy"] = {
            "status": _level(ratio, thresholds.mae_ratio_warn, thresholds.mae_ratio_alert),
            "live_mae": round(live_mae, 2),
            "reference_mae": round(ref_mae, 2),
            "ratio": round(ratio, 2),
            "live_bias": round(float((preds["point"] - preds["target"]).mean()), 2),
            "live_mae_by_horizon_hour": {int(h): round(float(v), 1) for h, v in err.groupby(hours).mean().items()},
        }
        if {"lower", "upper"} <= set(preds.columns):
            inside = (preds["target"] >= preds["lower"]) & (preds["target"] <= preds["upper"])
            nominal = (config.QUANTILES[1] - config.QUANTILES[0]) * 100
            cov = float(inside.mean() * 100)
            drop = nominal - cov
            result["checks"]["interval_coverage"] = {
                "status": _level(drop, thresholds.coverage_drop_warn, thresholds.coverage_drop_alert),
                "empirical_pct": round(cov, 1),
                "nominal_pct": round(nominal, 1),
            }

    # --- input drift on the last week of origins (does not need outcomes)
    if ref is not None:
        recent_origins = y.dropna().index
        recent_origins = recent_origins[recent_origins > y.dropna().index.max() - pd.Timedelta(days=window_days)]
        rows = build_dataset(y, origins=recent_origins, horizons=[1])
        drift = {}
        for col in MONITORED:
            v = rows[col].dropna().to_numpy()
            prof = ref["inputs"][col]
            if len(v) < 50:
                drift[col] = {"status": "insufficient_data"}
                continue
            value = psi(prof["proportions"], _proportions(v, prof["edges"]))
            limit = prof.get("weekly_psi_max", thresholds.psi_alert)
            drift[col] = {"status": "ok", "above_normal_range": bool(value > limit),
                          "psi": round(value, 3), "normal_weekly_psi_max": round(limit, 3),
                          "reference_mean": round(prof["mean"], 1), "live_mean": round(float(v.mean()), 1)}
        # Each input exceeds its own weekly maximum by chance about 1 week in (n_weeks + 1); with several
        # inputs, one of them often will. Warn only when at least MIN_DRIFTED inputs are outside their
        # normal range at the same time.
        n_drifted = sum(d.get("above_normal_range", False) for d in drift.values())
        status = "warn" if n_drifted >= MIN_DRIFTED else "ok"
        result["checks"]["input_drift"] = {"status": status, "n_inputs_above_normal_range": n_drifted,
                                           "features": drift}

    statuses = [c["status"] for c in result["checks"].values()]
    result["status"] = max(statuses, key=LEVELS.get) if statuses else "insufficient_data"
    result["recommend_retrain"] = result["status"] == "alert"
    return result
