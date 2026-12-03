"""Fetch recent carbon intensity from the NESO API and land it in a Unity Catalog volume.

Databricks Free Edition's serverless compute cannot reach the API, so this runs outside Databricks (the daily
GitHub Action) and writes the file where notebook 00 picks it up:

    /Volumes/<catalog>/<schema>/raw/landing/latest.csv

    python scripts/land_to_databricks.py --days 16        # daily: the last 16 days (overlap is merged, not duplicated)
    python scripts/land_to_databricks.py --days 365       # first run: a year of history

    python scripts/land_to_databricks.py --days 16 --package dist/carbon_forecast-0.1.0-py3-none-any.whl
                                                          # also upload the package wheel the notebooks install

Needs DATABRICKS_HOST and DATABRICKS_TOKEN in the environment (pip install -e ".[databricks]").
Creates the schema and volume if they do not exist, so the first run needs no clicking in the workspace.
"""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger("land_to_databricks")


def to_csv_bytes(raw: pd.DataFrame) -> bytes:
    """The same format train.py writes (index 'from' in UTC, columns actual and forecast)."""
    if raw.empty:
        raise ValueError("no rows fetched from the Carbon Intensity API")
    return raw[["actual", "forecast"]].to_csv(index_label="from").encode()


def ensure_volume(client, catalog: str, schema: str, volume: str = "raw") -> None:
    from databricks.sdk.errors import AlreadyExists, ResourceAlreadyExists
    from databricks.sdk.service.catalog import VolumeType

    for create in (
        lambda: client.schemas.create(name=schema, catalog_name=catalog),
        lambda: client.volumes.create(catalog_name=catalog, schema_name=schema, name=volume,
                                      volume_type=VolumeType.MANAGED),
    ):
        try:
            create()
        except (AlreadyExists, ResourceAlreadyExists):
            pass


def land(client, data: bytes, catalog: str, schema: str, name: str = "latest.csv") -> str:
    path = f"/Volumes/{catalog}/{schema}/raw/landing/{name}"
    client.files.upload(path, io.BytesIO(data), overwrite=True)
    return path


def upload_package(client, wheel: Path, catalog: str, schema: str) -> str:
    """Upload the package wheel to raw/packages/ and delete any older wheels, so exactly one is installed."""
    folder = f"/Volumes/{catalog}/{schema}/raw/packages"
    target = f"{folder}/{wheel.name}"
    with wheel.open("rb") as fh:
        client.files.upload(target, fh, overwrite=True)
    try:
        existing = list(client.files.list_directory_contents(folder))
    except Exception:  # folder listing not available yet: nothing old to remove
        existing = []
    for entry in existing:
        if entry.path.endswith(".whl") and entry.path != target:
            client.files.delete(entry.path)
    return target


def main() -> None:
    from databricks.sdk import WorkspaceClient

    from carbon_forecast.data import fetch_recent

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--days", type=int, default=16)
    p.add_argument("--catalog", default="workspace")
    p.add_argument("--schema", default="carbon")
    p.add_argument("--package", type=Path, help="package wheel to upload for the notebooks to install")
    a = p.parse_args()

    raw = fetch_recent(a.days)
    data = to_csv_bytes(raw)
    client = WorkspaceClient()  # reads DATABRICKS_HOST / DATABRICKS_TOKEN
    ensure_volume(client, a.catalog, a.schema)
    path = land(client, data, a.catalog, a.schema)
    log.info("Landed %d half-hours (%s to %s) at %s", len(raw), raw.index.min(), raw.index.max(), path)
    if a.package:
        log.info("Uploaded package %s", upload_package(client, a.package, a.catalog, a.schema))


if __name__ == "__main__":
    main()
