# Databricks notebook source
# MAGIC %md
# MAGIC Shared setup, run from the other notebooks with `%run ./_common`. Installs the forecasting package and
# MAGIC defines names used everywhere.
# MAGIC
# MAGIC **How the package is loaded.** Jobs install the wheel that the daily GitHub Action builds and uploads to
# MAGIC `/Volumes/<catalog>/<schema>/raw/packages/`. Importing straight from workspace files (the bundle's synced
# MAGIC `src/` folder) intermittently fails on serverless compute with `OSError: [Errno 5] Input/output error`, a
# MAGIC known workspace-files issue; a wheel installed from a volume avoids it. If no wheel has been uploaded yet,
# MAGIC for example when running a notebook by hand during development, it falls back to `src/`.

# COMMAND ----------

import glob
import importlib
import os
import subprocess
import sys
from pathlib import Path

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "carbon")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

_wheels = sorted(glob.glob(f"/Volumes/{CATALOG}/{SCHEMA}/raw/packages/carbon_forecast-*.whl"))
if _wheels:
    # --no-deps: pandas, numpy, scikit-learn, requests and joblib are already on serverless compute, and
    # holidays is installed by the notebook's %pip cell. --force-reinstall picks up a rebuilt wheel.
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--force-reinstall",
                           _wheels[-1]])
    importlib.invalidate_caches()
    PACKAGE_SOURCE = _wheels[-1]
else:
    sys.path.insert(0, str(Path(os.getcwd()).parent / "src"))
    PACKAGE_SOURCE = "workspace src/ (no wheel uploaded yet)"


print(f"carbon_forecast loaded from {PACKAGE_SOURCE}")
TABLE = f"{CATALOG}.{SCHEMA}.intensity_halfhourly"
FORECAST_TABLE = f"{CATALOG}.{SCHEMA}.forecasts"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.carbon_forecaster"

spark.conf.set("spark.sql.session.timeZone", "UTC")  # all timestamps are UTC
USER = spark.sql("SELECT current_user()").first()[0]
EXPERIMENT = f"/Users/{USER}/carbon-forecaster"


def load_raw():
    """The Delta table as the pandas frame the forecasting package expects (UTC index named 'from')."""
    import pandas as pd

    pdf = spark.table(TABLE).select("period_start", "actual", "neso_forecast").toPandas()
    pdf["from"] = pd.to_datetime(pdf["period_start"], utc=True)
    return pdf.set_index("from").sort_index()[["actual", "neso_forecast"]].rename(columns={"neso_forecast": "forecast"})
