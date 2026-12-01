import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from carbon_forecast import api, monitor, monitoring
from carbon_forecast.data import clean_series
from carbon_forecast.model import CarbonForecaster
from carbon_forecast.synthetic import synthetic_intensity


@pytest.fixture(scope="module")
def live():
    """A model trained on 66 days, plus the 14 days that followed it (the 'live' period)."""
    y = clean_series(synthetic_intensity(days=80, seed=4))
    cut = y.index[-14 * 48]
    model = CarbonForecaster(origin_stride=4).fit(y.loc[:cut])
    return model, y, cut


def test_psi_zero_for_identical_and_grows_with_shift():
    p = np.full(10, 0.1)
    assert monitoring.psi(p, p) == pytest.approx(0.0)
    shifted = np.array([0.0, 0.0, 0.05, 0.05, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2])
    assert monitoring.psi(p, shifted) > 0.25


def test_reference_profile_saved_with_model_and_json_safe(live):
    model, _, _ = live
    ref = model.metadata["monitoring_reference"]
    assert ref["calibration_mae"] > 0
    assert set(ref["inputs"]) == set(monitoring.MONITORED)
    for prof in ref["inputs"].values():
        assert abs(sum(prof["proportions"]) - 1) < 1e-9
        assert prof["n_weeks"] >= 5 and prof["weekly_psi_max"] >= prof["weekly_psi_p95"]
    json.dumps(model.metadata)  # served as-is by /model, so it must contain no inf/NaN


def test_unchanged_data_does_not_alert(live):
    model, y, _ = live
    report = monitoring.check(model, y)
    assert report["checks"]["accuracy"]["status"] == "ok"
    assert report["checks"]["accuracy"]["ratio"] < 1.3
    assert report["status"] != "alert" and not report["recommend_retrain"]


def test_level_shift_raises_alert_and_recommends_retrain(live):
    model, y, cut = live
    shifted = y.copy()
    after = shifted.index > cut
    shifted[after] = shifted[after] * 1.8 + 60
    report = monitoring.check(model, shifted)
    assert report["status"] == "alert" and report["recommend_retrain"]
    assert report["checks"]["accuracy"]["status"] == "alert"
    assert report["checks"]["interval_coverage"]["status"] == "alert"
    assert report["checks"]["input_drift"]["features"]["lag_0"]["above_normal_range"]


def test_noisier_grid_detected_without_input_shift(live):
    model, y, cut = live
    noisy = y.copy()
    after = noisy.index > cut
    noisy[after] += np.random.default_rng(0).normal(0, 25, after.sum())
    report = monitoring.check(model, noisy)
    assert report["checks"]["accuracy"]["status"] == "alert"


def test_insufficient_data_right_after_training(live):
    model, y, cut = live
    report = monitoring.check(model, y.loc[:cut])
    assert report["checks"]["accuracy"]["status"] == "insufficient_data"
    assert report["status"] != "alert"


def test_replay_uses_only_origins_after_training(live):
    model, y, cut = live
    preds = monitoring.replay(model, y, since=cut)
    assert (preds["origin"] > cut).all() and preds["target"].notna().all()


def test_monitoring_endpoint(live):
    model, y, _ = live
    api.state.model = model
    api.state.monitor_cache = None
    api.state.monitor_fetcher = lambda: pd.DataFrame({"actual": y})
    with TestClient(api.app) as c:
        r = c.get("/monitoring")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "warn", "alert", "insufficient_data"}
    assert {"accuracy", "interval_coverage", "input_drift"} <= set(body["checks"])
    api.state.monitor_cache = None


def test_monitor_job_exit_code_and_retrain_hook(monkeypatch, tmp_path, live):
    model, y, cut = live
    shifted = y.copy()
    shifted[shifted.index > cut] *= 1.8
    alert_report = monitoring.check(model, shifted)
    ok_report = monitoring.check(model, y)
    posted = []
    monkeypatch.setattr(monitor, "fetch_report", lambda url: alert_report)
    monkeypatch.setattr(monitor.requests, "post", lambda url, timeout: posted.append(url) or _Ok())
    summary = tmp_path / "summary.md"
    code = monitor.main(["--url", "http://x", "--out", str(tmp_path / "r.json"), "--summary", str(summary),
                         "--retrain-hook", "http://hook"])
    assert code == 1 and posted == ["http://hook"]
    assert "ALERT" in summary.read_text()
    monkeypatch.setattr(monitor, "fetch_report", lambda url: ok_report)
    assert monitor.main(["--url", "http://x", "--out", str(tmp_path / "r2.json")]) == 0


class _Ok:
    def raise_for_status(self):
        return None
