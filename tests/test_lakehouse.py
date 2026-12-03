"""The Spark and Delta steps of the Databricks pipeline, run on a local Spark session.

Needs pyspark and Java 17+ (pip install -e ".[spark]"). The Delta MERGE tests also need Delta Lake's Java
libraries, which Spark downloads from Maven Central on first use; where that download is not possible they
are skipped and the rest still run. CI installs everything, so all of them run there.
"""

from __future__ import annotations

import shutil
import subprocess

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
pytest.importorskip("delta")


def java_works() -> bool:
    """True only if a real Java runtime answers. macOS has a /usr/bin/java placeholder that exists even when
    no Java is installed, so checking that the command exists is not enough."""
    if shutil.which("java") is None:
        return False
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


if not java_works():
    pytest.skip("Spark needs Java 17+ (macOS: brew install openjdk@17, then set JAVA_HOME)",
                allow_module_level=True)

from carbon_forecast.lakehouse import merge_intensity, quality_checks, read_landing_csv, score_forecasts  # noqa: E402

HAS_DELTA = {"value": False}


def _builder(warehouse):
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.master("local[1]").appName("lakehouse-tests")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
    )


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip

    wh = tmp_path_factory.mktemp("warehouse")
    s = None
    try:
        s = configure_spark_with_delta_pip(
            _builder(wh)
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        ).getOrCreate()
        s.sql("SHOW TABLES").collect()  # loads the Delta catalog; fails if its jars could not be fetched
        HAS_DELTA["value"] = True
    except Exception:
        # Spark could not fetch Delta's jars (the Java process may not even have started).
        if s is not None:
            s.stop()
        s = _builder(wh).getOrCreate()  # plain Spark: everything except MERGE can still be tested
    yield s
    s.stop()


@pytest.fixture()
def delta(spark):
    if not HAS_DELTA["value"]:
        pytest.skip("Delta Lake jars unavailable (no access to Maven Central); runs in CI")
    return spark


def landing_csv(path, start="2026-11-01 00:00", periods=6, actual=None, forecast=None) -> str:
    """Write a CSV exactly as the forecaster does: pandas to_csv of a UTC frame indexed by 'from'."""
    idx = pd.date_range(start, periods=periods, freq="30min", tz="UTC", name="from")
    df = pd.DataFrame({"actual": actual if actual is not None else [100.0 + i for i in range(periods)],
                       "forecast": forecast if forecast is not None else [110.0 + i for i in range(periods)]},
                      index=idx)
    df.to_csv(path)
    return str(path)


def utc(df, col="period_start"):
    """Timestamps formatted inside Spark (session time zone UTC). collect() would convert them to the
    Python process's local time zone, which differs between a laptop and Databricks."""
    return df.selectExpr(f"date_format({col}, 'yyyy-MM-dd HH:mm') AS t", "*")


def test_reads_the_forecasters_csv_in_utc(spark, tmp_path):
    df = read_landing_csv(spark, landing_csv(tmp_path / "a.csv"))
    rows = utc(df).orderBy("period_start").collect()
    assert len(rows) == 6
    assert rows[0].t == "2026-11-01 00:00"  # no shift from the +00:00 offset in the file
    assert rows[0].actual == 100.0 and rows[0].neso_forecast == 110.0


def test_quality_checks_count_problems(spark, tmp_path):
    p = tmp_path / "bad.csv"
    idx = pd.to_datetime(["2026-11-01 00:00", "2026-11-01 00:00", "2026-11-01 01:30"], utc=True)
    pd.DataFrame({"actual": [100.0, 100.0, -5.0], "forecast": [1.0, 1.0, None]},
                 index=pd.DatetimeIndex(idx, name="from")).to_csv(p)
    q = quality_checks(read_landing_csv(spark, str(p)))
    assert q.duplicate_periods == 1
    assert q.missing_half_hours == 2  # 00:30 and 01:00
    assert q.negative_values == 1
    assert set(q.blocking) == {"1 duplicate half-hours", "1 negative values"}


def test_merge_inserts_fills_and_revises_and_is_idempotent(delta, tmp_path):
    spark = delta
    table = "default.intensity_merge_test"
    spark.sql(f"DROP TABLE IF EXISTS {table}")
    # day 1: the last two half-hours have no actual yet
    first = read_landing_csv(spark, landing_csv(tmp_path / "d1.csv", actual=[100, 101, 102, 103, None, None]))
    assert merge_intensity(spark, first, table) == {"inserted": 6, "updated": 0}

    # day 2 overlaps day 1: the two missing actuals arrive, one old actual is revised, two new half-hours
    second = read_landing_csv(spark, landing_csv(tmp_path / "d2.csv", start="2026-11-01 01:00",
                                                 actual=[102, 999, 104, 105, 106, 107]))
    assert merge_intensity(spark, second, table) == {"inserted": 2, "updated": 3}

    got = {r.t[11:16]: r.actual for r in utc(spark.table(table)).collect()}
    assert len(got) == 8
    assert got["01:30"] == 999  # revised
    assert got["02:00"] == 104 and got["02:30"] == 105  # filled in

    # the same file again changes nothing
    assert merge_intensity(spark, second, table) == {"inserted": 0, "updated": 0}
    assert spark.table(table).count() == 8


def test_null_actual_never_overwrites_a_value(delta, tmp_path):
    spark = delta
    table = "default.intensity_null_test"
    spark.sql(f"DROP TABLE IF EXISTS {table}")
    merge_intensity(spark, read_landing_csv(spark, landing_csv(tmp_path / "a.csv", periods=2)), table)
    later = read_landing_csv(spark, landing_csv(tmp_path / "b.csv", periods=2, actual=[None, None]))
    assert merge_intensity(spark, later, table)["updated"] == 0
    assert sorted(r.actual for r in spark.table(table).collect()) == [100.0, 101.0]


def test_score_forecasts_matches_a_hand_calculation(spark):
    spark.sql("DROP TABLE IF EXISTS default.fc_test")
    spark.sql("DROP TABLE IF EXISTS default.act_test")
    t = pd.date_range("2026-11-01", periods=4, freq="30min")
    spark.createDataFrame(pd.DataFrame({
        "period_start": t, "horizon": [1, 2, 3, 4], "point": [110.0, 90.0, 100.0, 130.0],
        "lower": [100.0, 95.0, 90.0, 100.0], "upper": [120.0, 105.0, 110.0, 120.0], "model_version": [3] * 4,
    })).write.saveAsTable("default.fc_test")
    spark.createDataFrame(pd.DataFrame({"period_start": t[:3], "actual": [100.0, 100.0, 100.0]})) \
        .write.saveAsTable("default.act_test")
    s = {r.horizon_hour: r for r in score_forecasts(spark, "default.fc_test", "default.act_test").collect()}
    # hour 1 = horizons 1-2: errors +10 and -10; hour 2 = horizon 3 only (horizon 4 has no actual yet)
    assert s[1].n == 2 and s[1].mae == 10.0 and s[1].bias == 0.0 and s[1].interval_coverage_pct == 100.0
    assert s[2].n == 1 and s[2].mae == 0.0
