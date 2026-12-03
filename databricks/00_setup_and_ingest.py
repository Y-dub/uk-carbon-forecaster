# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Ingest the landed file into Delta (incremental)
# MAGIC
# MAGIC The daily GitHub Action (`scripts/land_to_databricks.py`) fetches the last 16 days from the Carbon Intensity
# MAGIC API and lands them at `/Volumes/<catalog>/<schema>/raw/landing/latest.csv`. Free Edition's serverless compute
# MAGIC cannot call the API itself, so data arrives as a file.
# MAGIC
# MAGIC This notebook checks the file, then **merges** it into the Delta table: new half-hours are inserted, actuals
# MAGIC that have arrived or been revised since the last load are updated, and re-running the same file changes
# MAGIC nothing. Every load is recorded in `ingest_log`. The logic lives in `src/carbon_forecast/lakehouse.py`,
# MAGIC tested on a local Spark session.

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

from pyspark.sql import functions as F

from carbon_forecast.lakehouse import merge_intensity, quality_checks, read_landing_csv

dbutils.widgets.text("landing_file", "latest.csv")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")
LANDING = f"/Volumes/{CATALOG}/{SCHEMA}/raw/landing/{dbutils.widgets.get('landing_file')}"
LOG_TABLE = f"{CATALOG}.{SCHEMA}.ingest_log"

try:
    dbutils.fs.ls(LANDING)
except Exception:
    dbutils.notebook.exit(f"No file at {LANDING} yet: run scripts/land_to_databricks.py (or the GitHub Action)")

# COMMAND ----------

batch = read_landing_csv(spark, LANDING)
report = quality_checks(batch)
for k, v in report.as_dict().items():
    print(f"{k:>20}: {v}")
if report.blocking:
    raise ValueError(f"Load stopped, file failed checks: {report.blocking}")  # fails the job; nothing is written

# COMMAND ----------

counts = merge_intensity(spark, batch, TABLE)
print(f"Merged into {TABLE}: {counts}")
spark.sql(f"COMMENT ON TABLE {TABLE} IS "
          "'UK national carbon intensity (gCO2/kWh), half-hourly, from carbonintensity.org.uk'")

(
    spark.createDataFrame([{**report.as_dict(), **counts, "file": LANDING}])
    .withColumn("loaded_at", F.current_timestamp())
    .write.mode("append").option("mergeSchema", True).saveAsTable(LOG_TABLE)
)
display(spark.table(LOG_TABLE).orderBy(F.desc("loaded_at")).limit(10))
