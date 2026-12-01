"""Scheduled monitoring job: query the live API's /monitoring report and act on it.

    python -m carbon_forecast.monitor --url https://uk-carbon-forecaster.onrender.com

Writes the report as JSON and a Markdown summary. Exit code: 0 for ok/warn/insufficient_data,
1 for alert (so a scheduled CI job fails and notifies). With ``--retrain-hook`` set, an alert also
triggers a redeploy, which retrains the model on the latest data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests


def fetch_report(url: str, attempts: int = 6, wait: float = 20.0) -> dict:
    # Free hosting tiers sleep when idle; the first request can take ~1 minute while the service wakes.
    last: Exception | None = None
    for _ in range(attempts):
        try:
            r = requests.get(f"{url.rstrip('/')}/monitoring", timeout=120)
            r.raise_for_status()
            return r.json()
        except requests.RequestException as exc:
            last = exc
            time.sleep(wait)
    raise SystemExit(f"Could not reach {url}/monitoring: {last}")


def summary_markdown(report: dict) -> str:
    icon = {"ok": "OK", "warn": "WARN", "alert": "ALERT", "insufficient_data": "n/a"}
    lines = [f"## Model monitoring: **{icon.get(report['status'], report['status'])}**", "",
             f"Model trained until {report['model_trained_until']}; window {report['window_start']} to "
             f"{report['window_end']} ({report.get('n_forecast_rows', 0)} forecast rows with outcomes).", "",
             "| Check | Status | Detail |", "|---|---|---|"]
    checks = report["checks"]
    if "accuracy" in checks:
        a = checks["accuracy"]
        detail = (f"live MAE {a['live_mae']} vs reference {a['reference_mae']} (x{a['ratio']}), bias {a['live_bias']}"
                  if "live_mae" in a else a.get("reason", ""))
        lines.append(f"| Accuracy | {a['status']} | {detail} |")
    if "interval_coverage" in checks:
        c = checks["interval_coverage"]
        detail = f"{c['empirical_pct']}% inside the {c['nominal_pct']}% interval" if "empirical_pct" in c else c.get(
            "reason", "")
        lines.append(f"| Interval coverage | {c['status']} | {detail} |")
    if "input_drift" in checks:
        for name, d in checks["input_drift"]["features"].items():
            detail = f"PSI {d['psi']}, mean {d['reference_mean']} -> {d['live_mean']}" if "psi" in d else ""
            lines.append(f"| Drift: `{name}` | {d['status']} | {detail} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="base URL of the deployed API")
    p.add_argument("--out", type=Path, default=Path("monitoring_report.json"))
    p.add_argument("--summary", type=Path, default=None, help="append a Markdown summary here")
    p.add_argument("--retrain-hook", default=None, help="URL to POST to (e.g. a deploy hook) on alert")
    args = p.parse_args(argv)

    report = fetch_report(args.url)
    args.out.write_text(json.dumps(report, indent=2))
    md = summary_markdown(report)
    print(md)
    if args.summary:
        with args.summary.open("a") as fh:
            fh.write(md)

    if report["status"] == "alert":
        if args.retrain_hook:
            requests.post(args.retrain_hook, timeout=30).raise_for_status()
            print("Alert: retraining triggered via deploy hook.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
