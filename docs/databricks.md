# The Databricks pipeline

The same forecasting package runs on Databricks as a scheduled lakehouse pipeline:

```
GitHub Actions (daily)                         Databricks (serverless, defined in databricks.yml)
───────────────────────                        ─────────────────────────────────────────────────────────────
NESO Carbon Intensity API                      job carbon_daily
   │ scripts/land_to_databricks.py               00 ingest: checks ─► Delta MERGE ─► intensity_halfhourly
   ▼                                                                       │          └► ingest_log
UC volume raw/landing/latest.csv ──────────►     03 forecast: champion model ─► forecasts ─► forecast_accuracy
   then: databricks bundle deploy + run
                                               job carbon_retrain (paused; run by hand)
                                                 01 experiments: MLflow runs ─► 02 register: UC model @champion
```

- **Why the data comes from GitHub Actions:** Free Edition's serverless compute only reaches a short list of
  trusted domains, and the Carbon Intensity API is not on it. So an external job lands files in a Unity
  Catalog volume and Databricks processes them, which is the usual split between ingestion and processing.
- **Incremental, idempotent loads:** each day's file overlaps the previous days (16 days of history). The Delta
  MERGE inserts new half-hours and updates actuals that arrived or were revised; a null actual never
  overwrites a value, and loading the same file twice changes nothing. Duplicate or negative values stop the
  load before anything is written. Every load is recorded in `ingest_log`.
- **Tested off Databricks:** the Spark logic is in `src/carbon_forecast/lakehouse.py`, and
  `tests/test_lakehouse.py` runs it on local Spark with Delta Lake in CI (including the MERGE cases: insert,
  fill in, revise, re-run, null never overwrites).

## Set up (about 20 minutes, then it runs every day by itself)

### 1. Workspace and token
1. Sign up for **Databricks Free Edition** (databricks.com/learn/free-edition). You get one workspace with a
   `workspace` catalog and serverless compute.
2. Copy the workspace URL from the browser (`https://<something>.cloud.databricks.com`).
3. **User settings → Developer → Access tokens → Generate new token** (lifetime 90 days). Copy it.

### 2. Secrets in GitHub
Repo **Settings → Secrets and variables → Actions → New repository secret**:
- `DATABRICKS_HOST`: the workspace URL
- `DATABRICKS_TOKEN`: the token

### 3. First load and first model (once)
1. **Actions → Databricks daily → Run workflow**, days `365`. This lands a year of history (creating the
   `workspace.carbon` schema and `raw` volume), deploys the bundle and runs the daily job. The **ingest** task
   builds `intensity_halfhourly`; the **forecast** task fails this first time because no model is
   registered yet. That is expected.
2. In the workspace, open **Jobs & Pipelines → [dev yourname] carbon-forecaster retrain → Run now**. It runs the
   ablation grid and the GBM sweep as MLflow runs (about an hour; if Free Edition's daily quota stops it, run it
   again the next day, finished runs stay logged), then registers the best model as
   `workspace.carbon.carbon_forecaster@champion`.
3. Re-run **Databricks daily** (days `16`). All tasks should now be green.

From then on the workflow runs every morning at 07:37 UTC. The token lasts 90 days: renew it and update the
secret before it expires.

### Optional: from your laptop
```bash
brew tap databricks/tap && brew install databricks     # or see docs.databricks.com/dev-tools/cli/install
databricks configure                                    # host + token
databricks bundle validate                              # checks databricks.yml against your workspace
databricks bundle deploy && databricks bundle run carbon_daily
```

## Where to look (and what to screenshot for the README)

| What | Where |
| --- | --- |
| Experiment runs, ablation comparison | **Experiments → carbon-forecaster** → tick the ablation runs → **Compare** → chart `mae_by_horizon_hour` |
| Registered model, aliases, lineage | **Catalog → workspace → carbon → Models → carbon_forecaster** |
| Daily job history | **Jobs & Pipelines → carbon-forecaster daily → Runs** (the run graph shows ingest → forecast) |
| Loads | `SELECT * FROM workspace.carbon.ingest_log ORDER BY loaded_at DESC` |
| Live accuracy by horizon | `SELECT * FROM workspace.carbon.forecast_accuracy` |

Save screenshots as `docs/databricks_job.png` (job run graph), `docs/databricks_runs.png` (experiments) and
`docs/databricks_registry.png` (model with champion alias), then add them to the README.

## What each notebook does

| Notebook | In job | What it does |
| --- | --- | --- |
| `00_setup_and_ingest` | daily | Reads the landed CSV, runs quality checks (blocking on duplicates or negatives), Delta MERGE, logs the load |
| `03_batch_forecast` | daily | Forecasts 24 hours with `@champion`, appends to `forecasts`, writes `forecast_accuracy` by model version and horizon |
| `01_experiments` | retrain | Ablations and GBM sweep as nested MLflow runs: params, MAE at each horizon hour, charts |
| `02_register_champion` | retrain | Refits the best 6-fold run, registers it in Unity Catalog, promotes to `champion` only if it beats the current one |
