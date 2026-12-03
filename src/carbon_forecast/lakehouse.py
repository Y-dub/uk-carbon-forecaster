"""Spark and Delta Lake steps of the Databricks pipeline, kept out of the notebooks so they can be tested.

The notebooks call these on Databricks; tests/test_lakehouse.py runs them on a local Spark session with
Delta Lake (pip install -e ".[spark]"), so the logic is checked without a workspace.

    read_landing_csv    the CSV a GitHub Action lands in the Unity Catalog volume -> typed Spark frame
    quality_checks      duplicates, missing half-hours, nulls and negative values, as numbers
    merge_intensity     upsert into the Delta table: insert new half-hours, fill in or revise actuals
    score_forecasts     accuracy of stored forecasts against actuals that have arrived since
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

INTENSITY_COLUMNS = ("period_start", "actual", "neso_forecast")


def read_landing_csv(spark, path: str):
    """Read a CSV written by `pandas.DataFrame.to_csv` from the forecaster's raw frame (from, actual, forecast)."""
    from pyspark.sql import functions as F

    return (
        spark.read.option("header", True).csv(path)
        .select(
            F.to_timestamp("from").alias("period_start"),  # the +00:00 offset is honoured; session is UTC
            F.col("actual").cast("double").alias("actual"),
            F.col("forecast").cast("double").alias("neso_forecast"),
        )
    )


@dataclass
class QualityReport:
    rows: int
    first_period: str | None
    last_period: str | None
    duplicate_periods: int
    missing_half_hours: int
    null_actuals: int
    negative_values: int

    @property
    def blocking(self) -> list[str]:
        """Problems that must stop the load. Gaps and null actuals are normal (the latest hours have no
        actual yet, and the API occasionally misses a period), so they are reported, not blocking."""
        out = []
        if self.rows == 0:
            out.append("no rows")
        if self.duplicate_periods:
            out.append(f"{self.duplicate_periods} duplicate half-hours")
        if self.negative_values:
            out.append(f"{self.negative_values} negative values")
        return out

    def as_dict(self) -> dict:
        return asdict(self)


def quality_checks(df) -> QualityReport:
    from pyspark.sql import functions as F

    rows = df.count()
    if rows == 0:
        return QualityReport(0, None, None, 0, 0, 0, 0)
    b = df.agg(F.min("period_start").alias("lo"), F.max("period_start").alias("hi")).first()
    distinct = df.select("period_start").distinct().count()
    expected = int((b.hi - b.lo).total_seconds() // 1800) + 1
    return QualityReport(
        rows=rows,
        first_period=str(b.lo),
        last_period=str(b.hi),
        duplicate_periods=rows - distinct,
        missing_half_hours=expected - distinct,
        null_actuals=df.filter(F.col("actual").isNull()).count(),
        negative_values=df.filter((F.col("actual") < 0) | (F.col("neso_forecast") < 0)).count(),
    )


def merge_intensity(spark, source, table: str) -> dict:
    """Upsert `source` into the Delta table `table` (created if missing). Returns rows inserted / updated.

    - a half-hour not in the table is inserted
    - a half-hour already there is updated only if the source has an actual and it differs (an actual
      that has arrived since the last load, or one NESO revised); a null actual never overwrites a value
    Running the same file twice changes nothing.
    """
    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    src = (
        source.dropDuplicates(["period_start"])
        .withColumn("ingested_at", F.current_timestamp())
    )
    if not spark.catalog.tableExists(table):
        src.write.format("delta").saveAsTable(table)
        return {"inserted": src.count(), "updated": 0}

    target = DeltaTable.forName(spark, table)
    (
        target.alias("t")
        .merge(src.alias("s"), "t.period_start = s.period_start")
        .whenMatchedUpdate(
            condition="s.actual IS NOT NULL AND (t.actual IS NULL OR t.actual <> s.actual)",
            set={"actual": "s.actual", "neso_forecast": "coalesce(s.neso_forecast, t.neso_forecast)",
                 "ingested_at": "s.ingested_at"},
        )
        .whenNotMatchedInsertAll()
        .execute()
    )
    metrics = target.history(1).select("operationMetrics").first()[0]
    return {"inserted": int(metrics.get("numTargetRowsInserted", 0)),
            "updated": int(metrics.get("numTargetRowsUpdated", 0))}


def score_forecasts(spark, forecast_table: str, actual_table: str):
    """Mean absolute error, bias and 80% interval coverage by model version and horizon hour, for every
    stored forecast whose actual has arrived. Empty until actuals newer than the first forecast land."""
    return spark.sql(f"""
        SELECT f.model_version,
               CAST(CEIL(f.horizon / 2) AS INT)                                       AS horizon_hour,
               COUNT(*)                                                               AS n,
               ROUND(AVG(ABS(f.point - a.actual)), 2)                                 AS mae,
               ROUND(AVG(f.point - a.actual), 2)                                      AS bias,
               ROUND(AVG(CAST(a.actual BETWEEN f.lower AND f.upper AS INT)) * 100, 1) AS interval_coverage_pct
        FROM {forecast_table} f
        JOIN {actual_table} a USING (period_start)
        WHERE a.actual IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2
    """)
