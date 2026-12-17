"""Incremental Azure Blob merge, 10-year sliding-window pruning, and daily state summary builder.

Pipeline responsibilities:
  1. Merge newly fetched incremental JSON records (data/raw/incremental/page_*.json)
     into ONLY the affected year's `data_{YYYY}.parquet` blob in container `crops-data`,
     deduplicating on (state, district, market, commodity, variety, arrival_date).
  2. Enforce a strict 10-year sliding window (`current_year - 9` through `current_year`)
     by deleting any `data_{year}.parquet` older than `current_year - 9` from `crops-data`.
  3. Build/update `daily_state_prices.parquet` grouped by (state, commodity, arrival_date)
     with min/max/modal/mean prices, market_count, and record_count, and upload to
     `crops-data/daily_state_prices.parquet`.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobServiceClient, ContainerClient
from dotenv import load_dotenv

from src.data.json_to_parquet import PARQUET_SCHEMA, clean_records, load_json_page

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("azure").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INCREMENTAL_DIR = PROJECT_ROOT / "data" / "raw" / "incremental"
LOCAL_PARQUET_DIR = PROJECT_ROOT / "data" / "parquet"

CONTAINER_NAME = "crops-data"
DAILY_SUMMARY_BLOB = "daily_state_prices.parquet"
YEAR_BLOB_RE = re.compile(r"^data_(\d{4})\.parquet$")

DEDUPE_KEYS = ["state", "district", "market", "commodity", "variety", "arrival_date"]

DAILY_SUMMARY_SCHEMA = pa.schema([
    ("state",        pa.string()),
    ("commodity",    pa.string()),
    ("arrival_date", pa.date32()),
    ("year",         pa.int16()),
    ("month",        pa.int8()),
    ("min_price",    pa.float32()),
    ("max_price",    pa.float32()),
    ("modal_price",  pa.float32()),
    ("mean_price",   pa.float32()),
    ("market_count", pa.int32()),
    ("record_count", pa.int32()),
])


def _get_container_client() -> ContainerClient:
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    if not conn_str:
        raise RuntimeError(
            "AZURE_STORAGE_CONNECTION_STRING is not set. Configure it in .env or GitHub Secrets."
        )
    service = BlobServiceClient.from_connection_string(conn_str)
    container = service.get_container_client(CONTAINER_NAME)
    if not container.exists():
        container.create_container()
    return container


def load_incremental_records(incremental_dir: Path) -> dict[int, pd.DataFrame]:
    """Load, clean, and group incremental JSON pages by arrival year."""
    if not incremental_dir.exists():
        logger.info("Incremental folder %s does not exist — 0 new records.", incremental_dir)
        return {}

    pages = sorted(incremental_dir.glob("page_*.json"))
    if not pages:
        logger.info("No incremental JSON pages found in %s — 0 new records.", incremental_dir)
        return {}

    frames: list[pd.DataFrame] = []
    for page_path in pages:
        records = load_json_page(page_path)
        if records:
            df_clean = clean_records(records)
            if not df_clean.empty:
                frames.append(df_clean)

    if not frames:
        logger.info("Incremental pages contained 0 valid records.")
        return {}

    combined = pd.concat(frames, ignore_index=True)
    grouped: dict[int, pd.DataFrame] = {}
    for yr, df_year in combined.groupby("year"):
        grouped[int(yr)] = df_year.reset_index(drop=True)
    return grouped


def _align_yearly_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure columns and dtypes match PARQUET_SCHEMA cleanly before Parquet write."""
    out = df.copy()
    out["arrival_date"] = pd.to_datetime(out["arrival_date"]).dt.date
    for col in ("state", "district", "market", "commodity", "commodity_code", "variety", "grade", "season"):
        if col in out.columns:
            out[col] = out[col].astype(str)
        else:
            out[col] = ""
    for col in ("min_price", "max_price", "modal_price"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
    out["year"] = out["year"].astype("int16")
    out["month"] = out["month"].astype("int8")
    out["week"] = out["week"].astype("int8")
    out["quarter"] = out["quarter"].astype("int8")
    ordered_cols = [field.name for field in PARQUET_SCHEMA]
    return out[ordered_cols]


def _write_yearly_parquet(df: pd.DataFrame, dest: Path) -> Path:
    aligned = _align_yearly_frame(df)
    table = pa.Table.from_pandas(aligned, schema=PARQUET_SCHEMA, preserve_index=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        dest,
        compression="snappy",
        use_dictionary=True,
        write_statistics=True,
    )
    return dest


def _download_blob_to_path(container: ContainerClient, blob_name: str, dest: Path) -> bool:
    """Download a blob to dest. Returns True if downloaded, False if not found."""
    blob_client = container.get_blob_client(blob_name)
    try:
        stream = blob_client.download_blob()
    except ResourceNotFoundError:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        for chunk in stream.chunks():
            f.write(chunk)
    return True


def _upload_path_to_blob(container: ContainerClient, src: Path, blob_name: str) -> None:
    size_mb = src.stat().st_size / 1_048_576
    logger.info("Uploading %s (%.2f MB) -> %s/%s ...", src.name, size_mb, CONTAINER_NAME, blob_name)
    with open(src, "rb") as data:
        container.upload_blob(name=blob_name, data=data, overwrite=True)


def list_year_blobs(container: ContainerClient) -> dict[int, str]:
    """Return mapping {year: blob_name} for all data_{YYYY}.parquet blobs in crops-data."""
    found: dict[int, str] = {}
    for blob in container.list_blobs(name_starts_with="data_"):
        m = YEAR_BLOB_RE.match(blob.name)
        if m:
            found[int(m.group(1))] = blob.name
    return dict(sorted(found.items()))


def prune_old_years(
    container: ContainerClient,
    min_year: int,
    dry_run: bool = False,
) -> list[int]:
    """Delete any data_{YYYY}.parquet older than min_year from crops-data."""
    year_blobs = list_year_blobs(container)
    pruned: list[int] = []
    for yr, blob_name in year_blobs.items():
        if yr < min_year:
            if dry_run:
                logger.info("[DRY-RUN] Would prune stale blob: %s/%s (older than %d)", CONTAINER_NAME, blob_name, min_year)
            else:
                logger.info("Pruning stale blob: %s/%s (older than %d)", CONTAINER_NAME, blob_name, min_year)
                container.delete_blob(blob_name)
            pruned.append(yr)
    return pruned


def aggregate_daily_state_from_parquet(parquet_path: Path) -> pd.DataFrame:
    """Compute state-level daily aggregates from a single yearly Parquet file using DuckDB."""
    conn = duckdb.connect(":memory:")
    try:
        df = conn.execute(
            """
            SELECT
                state,
                commodity,
                CAST(arrival_date AS DATE)                          AS arrival_date,
                CAST(EXTRACT(YEAR FROM arrival_date) AS SMALLINT)   AS year,
                CAST(EXTRACT(MONTH FROM arrival_date) AS TINYINT)   AS month,
                CAST(MIN(min_price) AS FLOAT)                       AS min_price,
                CAST(MAX(max_price) AS FLOAT)                       AS max_price,
                CAST(MEDIAN(modal_price) AS FLOAT)                  AS modal_price,
                CAST(AVG(modal_price) AS FLOAT)                     AS mean_price,
                CAST(COUNT(DISTINCT market) AS INTEGER)             AS market_count,
                CAST(COUNT(*) AS INTEGER)                           AS record_count
            FROM read_parquet(?)
            GROUP BY state, commodity, arrival_date
            ORDER BY state, commodity, arrival_date
            """,
            [parquet_path.as_posix()],
        ).df()
    finally:
        conn.close()
    return df


def _write_daily_summary_parquet(df: pd.DataFrame, dest: Path) -> Path:
    out = df.copy()
    if not out.empty:
        out["arrival_date"] = pd.to_datetime(out["arrival_date"]).dt.date
        out["state"] = out["state"].astype(str)
        out["commodity"] = out["commodity"].astype(str)
        out["year"] = out["year"].astype("int16")
        out["month"] = out["month"].astype("int8")
        for col in ("min_price", "max_price", "modal_price", "mean_price"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float32")
        for col in ("market_count", "record_count"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("int32")
        out = out.sort_values(["state", "commodity", "arrival_date"]).reset_index(drop=True)

    ordered_cols = [field.name for field in DAILY_SUMMARY_SCHEMA]
    out = out[ordered_cols] if not out.empty else pd.DataFrame(columns=ordered_cols)
    table = pa.Table.from_pandas(out, schema=DAILY_SUMMARY_SCHEMA, preserve_index=False)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        dest,
        compression="snappy",
        use_dictionary=True,
        write_statistics=True,
    )
    return dest


def merge_year_incremental(
    container: ContainerClient,
    year: int,
    new_df: pd.DataFrame,
    work_dir: Path,
    dry_run: bool = False,
) -> Path:
    """Download ONLY `data_{year}.parquet`, merge + deduplicate, and upload back."""
    blob_name = f"data_{year}.parquet"
    local_merged = work_dir / blob_name

    existing_downloaded = _download_blob_to_path(container, blob_name, local_merged)
    if existing_downloaded:
        existing_df = pd.read_parquet(local_merged)
        before_rows = len(existing_df)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        before_rows = 0
        combined = new_df.copy()

    combined["arrival_date"] = pd.to_datetime(combined["arrival_date"]).dt.date
    deduped = (
        combined
        .drop_duplicates(subset=DEDUPE_KEYS, keep="last")
        .sort_values("arrival_date")
        .reset_index(drop=True)
    )
    after_rows = len(deduped)
    logger.info(
        "[%d] Merged %s incremental rows into %s (%s -> %s rows after dedup)",
        year,
        f"{len(new_df):,}",
        blob_name,
        f"{before_rows:,}",
        f"{after_rows:,}",
    )

    _write_yearly_parquet(deduped, local_merged)
    if dry_run:
        logger.info("[DRY-RUN] Skipping upload of %s/%s (local file ready: %s)", CONTAINER_NAME, blob_name, local_merged)
    else:
        _upload_path_to_blob(container, local_merged, blob_name)
    return local_merged


def update_daily_state_summary(
    container: ContainerClient,
    min_year: int,
    max_year: int,
    updated_local_parquets: dict[int, Path],
    pruned_years: list[int],
    work_dir: Path,
    rebuild: bool = False,
    dry_run: bool = False,
    save_local: bool = False,
) -> Optional[Path]:
    """Incrementally update or build `daily_state_prices.parquet` and upload to crops-data."""
    summary_path = work_dir / DAILY_SUMMARY_BLOB
    existing_summary = False if rebuild else _download_blob_to_path(container, DAILY_SUMMARY_BLOB, summary_path)

    if existing_summary and not updated_local_parquets and not pruned_years:
        logger.info("%s already up to date in %s — skipping rebuild.", DAILY_SUMMARY_BLOB, CONTAINER_NAME)
        if save_local:
            dest = LOCAL_PARQUET_DIR / DAILY_SUMMARY_BLOB
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(summary_path.read_bytes())
        return summary_path

    frames: list[pd.DataFrame] = []

    if existing_summary:
        logger.info("Incrementally updating existing %s ...", DAILY_SUMMARY_BLOB)
        prev_df = pd.read_parquet(summary_path)
        exclude_years = set(updated_local_parquets.keys()) | set(pruned_years)
        kept = prev_df[(prev_df["year"] >= min_year) & (prev_df["year"] <= max_year) & (~prev_df["year"].isin(exclude_years))]
        if not kept.empty:
            frames.append(kept)

        for yr, pq_path in sorted(updated_local_parquets.items()):
            logger.info("Aggregating updated year %d for %s ...", yr, DAILY_SUMMARY_BLOB)
            frames.append(aggregate_daily_state_from_parquet(pq_path))
    else:
        logger.info("Building full 10-year %s (%d-%d) ...", DAILY_SUMMARY_BLOB, min_year, max_year)
        year_blobs = list_year_blobs(container)
        active_years = [yr for yr in year_blobs if min_year <= yr <= max_year]
        for yr in active_years:
            if yr in updated_local_parquets:
                pq_path = updated_local_parquets[yr]
            else:
                local_candidate = LOCAL_PARQUET_DIR / f"year={yr}" / "data.parquet"
                if local_candidate.exists() and dry_run:
                    pq_path = local_candidate
                else:
                    pq_path = work_dir / f"data_{yr}.parquet"
                    if not _download_blob_to_path(container, year_blobs[yr], pq_path):
                        continue
            logger.info("Aggregating year %d -> %s ...", yr, DAILY_SUMMARY_BLOB)
            frames.append(aggregate_daily_state_from_parquet(pq_path))
            # Delete downloaded historical temp file immediately to keep disk footprint tiny
            if yr not in updated_local_parquets and pq_path.parent == work_dir and pq_path.exists():
                pq_path.unlink()

    if not frames:
        logger.warning("No yearly data available in %d-%d to build %s.", min_year, max_year, DAILY_SUMMARY_BLOB)
        return None

    combined = pd.concat(frames, ignore_index=True)
    _write_daily_summary_parquet(combined, summary_path)
    size_mb = summary_path.stat().st_size / 1_048_576
    logger.info("Built %s (%s rows, %.2f MB)", DAILY_SUMMARY_BLOB, f"{len(combined):,}", size_mb)

    if save_local:
        local_dest = LOCAL_PARQUET_DIR / DAILY_SUMMARY_BLOB
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        local_dest.write_bytes(summary_path.read_bytes())
        logger.info("Saved local copy -> %s", local_dest)

    if dry_run:
        logger.info("[DRY-RUN] Skipping upload of %s/%s", CONTAINER_NAME, DAILY_SUMMARY_BLOB)
    else:
        _upload_path_to_blob(container, summary_path, DAILY_SUMMARY_BLOB)

    return summary_path


def run_sync(
    incremental_dir: Path = DEFAULT_INCREMENTAL_DIR,
    current_year: Optional[int] = None,
    window_years: int = 10,
    rebuild_daily_summary: bool = False,
    dry_run: bool = False,
    save_local: bool = False,
) -> dict:
    """Execute incremental merge, 10-year window pruning, and daily summary sync."""
    target_year = current_year or datetime.now().year
    min_year = target_year - (window_years - 1)
    max_year = target_year

    logger.info(
        "Azure 10-year sliding window: %d-%d (dry_run=%s)",
        min_year,
        max_year,
        dry_run,
    )
    container = _get_container_client()

    # 1. Merge incremental records into affected year(s) within [min_year, max_year]
    grouped_new = load_incremental_records(incremental_dir)
    updated_local_parquets: dict[int, Path] = {}

    with tempfile.TemporaryDirectory(prefix="crop_azure_sync_") as tmp:
        work_dir = Path(tmp)
        for yr, df_new in sorted(grouped_new.items()):
            if yr < min_year or yr > max_year:
                logger.info("Skipping %d incremental rows outside window %d-%d", len(df_new), min_year, max_year)
                continue
            merged_path = merge_year_incremental(container, yr, df_new, work_dir, dry_run=dry_run)
            updated_local_parquets[yr] = merged_path

            if save_local and yr == target_year:
                local_year_path = LOCAL_PARQUET_DIR / f"year={yr}" / "data.parquet"
                local_year_path.parent.mkdir(parents=True, exist_ok=True)
                local_year_path.write_bytes(merged_path.read_bytes())

        # 2. Enforce strict 10-year sliding window
        pruned_years = prune_old_years(container, min_year=min_year, dry_run=dry_run)

        # 3. Build / update compact daily_state_prices.parquet
        summary_path = update_daily_state_summary(
            container=container,
            min_year=min_year,
            max_year=max_year,
            updated_local_parquets=updated_local_parquets,
            pruned_years=pruned_years,
            work_dir=work_dir,
            rebuild=rebuild_daily_summary,
            dry_run=dry_run,
            save_local=save_local,
        )

        summary_rows = pq.read_metadata(summary_path).num_rows if summary_path and summary_path.exists() else 0
        summary_mb = round(summary_path.stat().st_size / 1_048_576, 2) if summary_path and summary_path.exists() else 0.0

    result = {
        "window": f"{min_year}-{max_year}",
        "merged_years": sorted(updated_local_parquets.keys()),
        "pruned_years": pruned_years,
        "daily_summary_rows": summary_rows,
        "daily_summary_mb": summary_mb,
        "dry_run": dry_run,
    }
    logger.info("Sync finished: %s", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Incrementally merge new records into Azure, prune >10yr blobs, and build daily_state_prices.parquet"
    )
    parser.add_argument(
        "--incremental-dir",
        type=Path,
        default=DEFAULT_INCREMENTAL_DIR,
        help="Folder containing incremental page_*.json dumps",
    )
    parser.add_argument(
        "--current-year",
        type=int,
        default=None,
        help="Override current year for window calculation (default: current calendar year)",
    )
    parser.add_argument(
        "--rebuild-daily-summary",
        action="store_true",
        help="Force full rebuild of daily_state_prices.parquet across the 10-year window",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run merge and summary locally without uploading or deleting Azure blobs",
    )
    parser.add_argument(
        "--save-local",
        action="store_true",
        help="Save daily_state_prices.parquet (and merged current year) under data/parquet/",
    )
    args = parser.parse_args()

    run_sync(
        incremental_dir=args.incremental_dir,
        current_year=args.current_year,
        rebuild_daily_summary=args.rebuild_daily_summary,
        dry_run=args.dry_run,
        save_local=args.save_local,
    )


if __name__ == "__main__":
    main()
