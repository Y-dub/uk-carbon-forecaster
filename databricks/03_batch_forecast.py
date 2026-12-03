# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Batch forecast with the champion model and monitor accuracy
# MAGIC
# MAGIC Loads `carbon_forecaster@champion`, forecasts the next 24 hours from the latest 9 days in the Delta table,
# MAGIC appends the forecast to `forecasts`, then scores every earlier forecast whose actuals have since arrived.
# MAGIC Runs as the second task of the `carbon_daily` job (see `databricks.yml`), right after notebook 00 merges the
# MAGIC day's data. The accuracy table is saved as `forecast_accuracy` so it can be charted or alerted on.

# COMMAND ----------

# MAGIC %pip install holidays

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./_common

# COMMAND ----------

import mlflow
import pandas as pd
from mlflow import MlflowClient
from pyspark.sql import functions as F

from carbon_forecast.data import clean_series
from carbon_forecast.tracking import history_example

mlflow.set_registry_uri("databricks-uc")
version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")

y = clean_series(load_raw())
fc = model.predict(history_example(y))
fc["issued_from"] = y.dropna().index.max().tz_localize(None)
fc["model_version"] = int(version)
fc["created_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)

(
    spark.createDataFrame(fc)
    .withColumnRenamed("target_time", "period_start")
    .write.mode("append").option("mergeSchema", True)
    .saveAsTable(FORECAST_TABLE)
)
display(spark.table(FORECAST_TABLE).orderBy(F.desc("created_at"), "horizon").limit(48))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Accuracy of past forecasts
# MAGIC Joins stored forecasts to actuals that have arrived since. Empty on the first day; it fills in as the daily
# MAGIC job lands and merges newer actuals.

# COMMAND ----------

from carbon_forecast.lakehouse import score_forecasts

accuracy = score_forecasts(spark, FORECAST_TABLE, TABLE).withColumn("scored_at", F.current_timestamp())
accuracy.write.mode("overwrite").option("overwriteSchema", True).saveAsTable(f"{CATALOG}.{SCHEMA}.forecast_accuracy")
display(accuracy)
