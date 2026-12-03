"""The landing script, with a fake Databricks client: what it writes, where, and that Spark can read it."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from land_to_databricks import land, to_csv_bytes  # noqa: E402


class FakeFiles:
    def __init__(self):
        self.uploads = {}

    def upload(self, path, contents, overwrite=False):
        assert overwrite, "the landing file is replaced every day"
        self.uploads[path] = contents.read()


class FakeClient:
    def __init__(self):
        self.files = FakeFiles()


def raw_frame(n=4):
    idx = pd.date_range("2026-11-30 22:00", periods=n, freq="30min", tz="UTC", name="from")
    return pd.DataFrame({"actual": [150.0, 152.0, None, None][:n], "forecast": [149.0, 151.0, 155.0, 160.0][:n]},
                        index=idx)


def test_lands_csv_at_the_volume_path_the_notebook_reads():
    client = FakeClient()
    path = land(client, to_csv_bytes(raw_frame()), "workspace", "carbon")
    assert path == "/Volumes/workspace/carbon/raw/landing/latest.csv"
    text = client.files.uploads[path].decode()
    assert text.splitlines()[0] == "from,actual,forecast"
    assert text.splitlines()[1].startswith("2026-11-30 22:00:00+00:00,150.0,149.0")


def test_refuses_to_land_an_empty_fetch():
    with pytest.raises(ValueError):
        to_csv_bytes(raw_frame().iloc[:0])


def test_the_landed_file_round_trips_through_the_spark_reader(tmp_path):
    pytest.importorskip("pyspark")
    import shutil

    if shutil.which("java") is None:
        pytest.skip("Java needed for Spark")
    from pyspark.sql import SparkSession

    from carbon_forecast.lakehouse import quality_checks, read_landing_csv

    p = tmp_path / "latest.csv"
    p.write_bytes(to_csv_bytes(raw_frame()))
    spark = SparkSession.builder.getOrCreate()  # reuses the session from test_lakehouse if it exists
    df = read_landing_csv(spark, str(p))
    q = quality_checks(df)
    assert q.rows == 4 and q.null_actuals == 2 and q.missing_half_hours == 0 and not q.blocking
