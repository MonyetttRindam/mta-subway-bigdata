# Batch ELT pipeline (MTA Subway Hourly Ridership)

Implements the batch path of the week 9 design: SODA API → MinIO (`bronze` → `silver` → `gold`, Parquet)
→ PostgreSQL, with DuckDB as the transformation engine.

| Step | Module | What it does |
|---|---|---|
| Extract and load | `ingest.py` | Compares each day's server fingerprint (`count(*)`, `sum(ridership)`, `sum(transfers)`, `max(:updated_at)`) with `ingest_day` and copies changed days as they are to `bronze/ridership/YYYY-MM/YYYY-MM-DD.parquet`. |
| Transform | `transform.py`, `quality.py` | Checks the 12 quality rules per month (a blocking violation stops the run before anything is written), repairs station mode and negative transfers, flags DST hours, and writes `silver` per month and the `gold` marts. |
| Load | `load.py` | Replaces each changed month in the `fact_*` tables in one transaction (safe to rerun), reloads `dim_station`, `dim_date`, and `mart_station_hour_profile`, and refreshes the GTFS stop-to-complex bridge `dim_gtfs_stop` from `5f5g-n3cz`. |
| Bookkeeping | `db.py` | `pipeline_run` (one row per run), `ingest_day`, `silver_month`, `quality_month`. |
| Check | `verify.py` | Daily ridership in PostgreSQL must equal the server totals stored in `ingest_day`. |
| Model | `train.py` | Weekly (CronJob `mta-train`): trains a HistGradientBoosting (Poisson) model of hourly ridership per station from the last 365 days of silver, computes per-station K-Means clusters (`k=3`) and 80th-percentile peak thresholds, and stores them in MinIO (`models/ridership/`), `ml_model`, and `mart_station_cluster`. |
| App | `app/streamlit_app.py` | Streamlit dashboard and prediction (Deployment `mta-app`), reading PostgreSQL with the read-only account in the Secret `mta-app-db`. Includes ridership overview, station map with K-Means clusters, hourly heatmap, real-time GTFS-RT delays and ridership correlation (via `dim_gtfs_stop`), hourly prediction with peak-hour status, and pipeline status. The viewer picks the data source: `public`, `etl`, or `elt` (`?sumber=etl` or `?sumber=elt`). |

The read-only account also needs access to the new `public` tables (`dim_gtfs_stop`, `mart_station_cluster`) and the notebook schemas, granted once by their owner (role `mta`):

```sql
GRANT USAGE ON SCHEMA public, etl, elt TO mta_grafana;
GRANT SELECT ON ALL TABLES IN SCHEMA public, etl, elt TO mta_grafana;
ALTER DEFAULT PRIVILEGES IN SCHEMA public, etl, elt GRANT SELECT ON TABLES TO mta_grafana;
```

## Run

In the cluster it runs as the CronJob `mta-batch-elt` (01:00 UTC daily) in the `mta-pipeline` namespace:

```bash
sh k8s/deploy.sh                                   # publish the code (ConfigMaps), the CronJobs, and the app
kubectl -n mta-pipeline create job --from=cronjob/mta-batch-elt mta-batch-elt-manual
kubectl -n mta-pipeline logs -f job/mta-batch-elt-manual
```

Options: `--limit-days N` fetches only the N most recent changed days (tests); `--rebuild` rebuilds every month
from bronze, for example after a rule change.

Locally, against a local directory instead of MinIO:

```bash
LAKE=/tmp/lake PGHOST=127.0.0.1 PGUSER=mta PGDATABASE=mta PGPASSWORD=... uv run python -m mta_pipeline --limit-days 3
```

Credentials come from the Kubernetes Secrets `mta-minio` and `mta-postgres`; they are never stored in this repository.
