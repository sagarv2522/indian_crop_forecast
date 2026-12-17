"""Download mandi price JSON dumps from data.gov.in using requests."""

from __future__ import annotations

import argparse
import calendar
import json
import logging
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ==========================================================
# CONFIG
# ==========================================================

LIMIT = 10000
REQUEST_TIMEOUT_SECONDS = 30
START_YEAR = 2016
START_MONTH = 1

TODAY = datetime.now()
END_YEAR = TODAY.year
END_MONTH = TODAY.month

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INCREMENTAL_DIR = RAW_DIR / "incremental"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


def _get_api_config() -> tuple[str, str]:
    """Read and validate data.gov.in credentials from environment variables."""
    api_key = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
    if "DATA_GOV_IN_RESOURCE_ID" in os.environ:
        resource_id = os.getenv("DATA_GOV_IN_RESOURCE_ID", "").strip()
    else:
        resource_id = os.getenv("DATA_GOV_RESOURCE_ID", "").strip()

    missing = []
    if not api_key:
        missing.append("DATA_GOV_IN_API_KEY")
    if not resource_id:
        missing.append("DATA_GOV_IN_RESOURCE_ID")

    if missing:
        raise RuntimeError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in .env or GitHub Secrets before running download_data."
        )
    return api_key, resource_id


def _build_session() -> requests.Session:
    """Create a requests.Session with exponential backoff and browser-like headers."""
    session = requests.Session()
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        status=4,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


# ==========================================================
# MONTH HELPERS
# ==========================================================


def generate_months(start_year: int, start_month: int, end_year: int, end_month: int):
    year = start_year
    month = start_month

    while year < end_year or (year == end_year and month <= end_month):
        yield year, month
        month += 1
        if month > 12:
            month = 1
            year += 1


def get_month_range(year: int, month: int) -> tuple[str, str]:
    first_day = f"{year}-{month:02d}-01"
    last_day_num = calendar.monthrange(year, month)[1]
    last_day = f"{year}-{month:02d}-{last_day_num:02d}"
    return first_day, last_day


# ==========================================================
# HTTP REQUESTS
# ==========================================================


def fetch_page(
    start_date: str,
    end_date: str,
    offset: int,
    session: Optional[requests.Session] = None,
) -> dict:
    """Fetch a single paginated JSON response from data.gov.in."""
    api_key, resource_id = _get_api_config()
    base_url = f"https://api.data.gov.in/resource/{resource_id}"
    params = {
        "api-key": api_key,
        "format": "json",
        "limit": str(LIMIT),
        "offset": str(offset),
        "range[Arrival_Date][gte]": start_date,
        "range[Arrival_Date][lte]": end_date,
    }

    own_session = session is None
    sess = session or _build_session()
    try:
        resp = sess.get(base_url, params=params, timeout=REQUEST_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        logger.error("Request error from %s: %s", base_url, exc)
        raise RuntimeError(f"data.gov.in request failed: {exc}") from exc
    finally:
        if own_session:
            sess.close()

    body_preview = (resp.text or "")[:300]
    if resp.status_code != 200:
        logger.error(
            "HTTP %s from %s (offset=%s) | body[:300]=%r",
            resp.status_code,
            base_url,
            offset,
            body_preview,
        )
        raise RuntimeError(
            f"data.gov.in returned HTTP {resp.status_code}: {body_preview}"
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        logger.error(
            "Invalid JSON response (HTTP %s) from %s | body[:300]=%r",
            resp.status_code,
            base_url,
            body_preview,
        )
        raise RuntimeError(f"Invalid JSON from data.gov.in: {body_preview}") from exc

    if not isinstance(payload, dict) or "total" not in payload:
        logger.error(
            "Unexpected payload (HTTP %s) from %s | body[:300]=%r",
            resp.status_code,
            base_url,
            body_preview,
        )
        raise RuntimeError(f"Unexpected payload from data.gov.in: {body_preview}")

    return payload


# ==========================================================
# SAVE PAGE
# ==========================================================


def save_page(data: dict, target_folder: Path, offset: int) -> Path:
    target_folder.mkdir(parents=True, exist_ok=True)
    output_file = target_folder / f"page_{offset:07d}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return output_file


# ==========================================================
# DOWNLOAD MODES
# ==========================================================


def download_date_range(
    start_date: str,
    end_date: str,
    target_folder: Path,
    resume: bool = True,
    session: Optional[requests.Session] = None,
) -> int:
    """Download all pages for [start_date, end_date] into target_folder."""
    target_folder.mkdir(parents=True, exist_ok=True)

    first_page = fetch_page(start_date, end_date, offset=0, session=session)
    total = int(first_page["total"])
    logger.info("Date range %s -> %s | Total Records: %s", start_date, end_date, f"{total:,}")

    if total == 0:
        logger.info("No records found for %s -> %s", start_date, end_date)
        return 0

    save_page(first_page, target_folder, offset=0)
    pages = math.ceil(total / LIMIT)
    logger.info("Pages Required: %d", pages)

    for page in range(1, pages):
        offset = page * LIMIT
        output_file = target_folder / f"page_{offset:07d}.json"
        if resume and output_file.exists():
            logger.info("SKIP offset=%s", offset)
            continue

        data = fetch_page(start_date, end_date, offset, session=session)
        save_page(data, target_folder, offset)
        logger.info("Saved offset=%s", f"{offset:,}")

    return total


def download_month(
    year: int,
    month: int,
    session: Optional[requests.Session] = None,
) -> int:
    logger.info("Downloading %04d-%02d", year, month)
    start_date, end_date = get_month_range(year, month)
    month_folder = RAW_DIR / f"{year}_{month:02d}"
    return download_date_range(start_date, end_date, month_folder, resume=True, session=session)


def download_incremental(days: int, session: Optional[requests.Session] = None) -> int:
    """Fetch only the last N days of mandi records into data/raw/incremental/."""
    if days < 1:
        raise ValueError("--incremental-days must be >= 1")

    # Validate credentials before clearing previous incremental pages
    _get_api_config()

    if INCREMENTAL_DIR.exists():
        for old_file in INCREMENTAL_DIR.glob("page_*.json"):
            old_file.unlink()
    INCREMENTAL_DIR.mkdir(parents=True, exist_ok=True)

    end_dt = datetime.now().date()
    start_dt = end_dt - timedelta(days=days)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date = end_dt.strftime("%Y-%m-%d")

    logger.info("Incremental fetch: last %d day(s) (%s -> %s)", days, start_date, end_date)
    return download_date_range(
        start_date,
        end_date,
        INCREMENTAL_DIR,
        resume=False,
        session=session,
    )


# ==========================================================
# MAIN
# ==========================================================


def main(
    start_year: int,
    start_month: int,
    end_year: int,
    end_month: int,
    incremental_days: Optional[int] = None,
    allow_fetch_failure: bool = False,
) -> int:
    start = datetime.now()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    try:
        _get_api_config()
        with _build_session() as session:
            if incremental_days is not None:
                download_incremental(incremental_days, session=session)
            else:
                for year, month in generate_months(start_year, start_month, end_year, end_month):
                    download_month(year, month, session=session)
    except Exception as exc:
        if allow_fetch_failure:
            logger.warning(
                "Fetch failed with --allow-fetch-failure enabled; exiting 0 so downstream "
                "steps can proceed with existing Azure data. Reason: %s",
                exc,
            )
            return 0
        logger.error("Download failed: %s", exc)
        return 1

    end = datetime.now()
    logger.info("Completed in %s", end - start)
    return 0


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download mandi price JSON dumps from data.gov.in"
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=START_YEAR,
        help=f"First year to download (default: {START_YEAR})",
    )
    parser.add_argument(
        "--start-month",
        type=int,
        default=START_MONTH,
        help=f"First month to download, 1-12 (default: {START_MONTH})",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=END_YEAR,
        help=f"Last year to download (default: {END_YEAR})",
    )
    parser.add_argument(
        "--end-month",
        type=int,
        default=END_MONTH,
        help=f"Last month to download, 1-12 (default: {END_MONTH})",
    )
    parser.add_argument(
        "--incremental-days",
        type=int,
        default=None,
        help="Fetch only the last N days of records (e.g., --incremental-days 14)",
    )
    parser.add_argument(
        "--allow-fetch-failure",
        action="store_true",
        help="Log a clear warning and exit 0 if fetching fails (for CI resilience)",
    )
    args = parser.parse_args()
    sys.exit(
        main(
            args.start_year,
            args.start_month,
            args.end_year,
            args.end_month,
            incremental_days=args.incremental_days,
            allow_fetch_failure=args.allow_fetch_failure,
        )
    )
