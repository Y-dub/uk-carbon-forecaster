"""The landing script, with a fake Databricks client: what it writes, where, and that Spark can read it."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from land_to_databricks import ensure_volume, land, to_csv_bytes, upload_package  # noqa: E402


class FakeFiles:
    def __init__(self):
        self.uploads = {}
        self.deleted = []

    def upload(self, path, contents, overwrite=False):
        assert overwrite, "landed files are replaced, never appended"
        self.uploads[path] = contents.read()

    def list_directory_contents(self, folder):
        from types import SimpleNamespace

        return [SimpleNamespace(path=p) for p in self.uploads if p.startswith(folder + "/")]

    def delete(self, path):
        self.deleted.append(path)
        self.uploads.pop(path)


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
    from test_lakehouse import java_works

    if not java_works():
        pytest.skip("Spark needs Java 17+ (macOS: brew install openjdk@17, then set JAVA_HOME)")
    from pyspark.sql import SparkSession

    from carbon_forecast.lakehouse import quality_checks, read_landing_csv

    p = tmp_path / "latest.csv"
    p.write_bytes(to_csv_bytes(raw_frame()))
    spark = SparkSession.builder.getOrCreate()  # reuses the session from test_lakehouse if it exists
    df = read_landing_csv(spark, str(p))
    q = quality_checks(df)
    assert q.rows == 4 and q.null_actuals == 2 and q.missing_half_hours == 0 and not q.blocking


def test_package_upload_keeps_exactly_one_wheel(tmp_path):
    client = FakeClient()
    folder = "/Volumes/workspace/carbon/raw/packages"
    client.files.uploads[f"{folder}/carbon_forecast-0.0.9-py3-none-any.whl"] = b"old"
    client.files.uploads[f"{folder}/notes.txt"] = b"not a wheel: left alone"
    wheel = tmp_path / "carbon_forecast-0.1.0-py3-none-any.whl"
    wheel.write_bytes(b"new")
    target = upload_package(client, wheel, "workspace", "carbon")
    assert target == f"{folder}/carbon_forecast-0.1.0-py3-none-any.whl"
    wheels = [p for p in client.files.uploads if p.endswith(".whl")]
    assert wheels == [target] and client.files.uploads[target] == b"new"
    assert f"{folder}/notes.txt" in client.files.uploads


class FakeCatalog:
    """Schemas or volumes API: get/read raise NotFound unless the object exists."""

    def __init__(self, existing):
        self.existing = set(existing)
        self.created = []

    def _lookup(self, full_name):
        from databricks.sdk.errors import NotFound

        if full_name not in self.existing:
            raise NotFound(f"{full_name} does not exist")

    get = read = _lookup

    def create(self, name, catalog_name, schema_name=None, **_):
        full = ".".join(x for x in (catalog_name, schema_name, name) if x)
        if full in self.existing:
            from databricks.sdk.errors import BadRequest

            raise BadRequest(f"'{name}' already exists")  # what Free Edition returns
        self.existing.add(full)
        self.created.append(full)


def _client(schemas=(), volumes=()):
    c = FakeClient()
    c.schemas, c.volumes = FakeCatalog(schemas), FakeCatalog(volumes)
    return c


def test_ensure_volume_creates_what_is_missing_on_first_run():
    pytest.importorskip("databricks.sdk")
    c = _client()
    assert ensure_volume(c, "workspace", "carbon") == ["schema workspace.carbon", "volume workspace.carbon.raw"]


def test_ensure_volume_leaves_existing_objects_alone():
    pytest.importorskip("databricks.sdk")
    c = _client(schemas={"workspace.carbon"}, volumes={"workspace.carbon.raw"})
    assert ensure_volume(c, "workspace", "carbon") == []  # would raise BadRequest if it tried to create
    c = _client(schemas={"workspace.carbon"})
    assert ensure_volume(c, "workspace", "carbon") == ["volume workspace.carbon.raw"]
