"""
src/utils/duckdb_client.py
───────────────────────────
Single DuckDB connection that reads Parquet partitions as `prices` and
prefers the compact pre-aggregated `daily_state_prices.parquet` view
for state-level historical queries and charts when available.
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PARQUET_DIR = Path("data/parquet")
LOCAL_GLOB = str(PARQUET_DIR / "year=*" / "*.parquet")
LOCAL_DAILY_SUMMARY = PARQUET_DIR / "daily_state_prices.parquet"

DAILY_SUMMARY_BLOB = "daily_state_prices.parquet"
YEAR_BLOB_RE = re.compile(r"^data_(\d{4})\.parquet$")

_CURRENT_YEAR = datetime.now().year
_DEFAULT_YEAR_START = _CURRENT_YEAR - 9
_DEFAULT_YEAR_END = _CURRENT_YEAR

# ── Azure Blob config (read from .env / environment) ──────────────────────
DATA_SOURCE = os.getenv("DATA_SOURCE", "auto")          # "azure" | "local" | "auto"
AZURE_BASE_URL = os.getenv("AZURE_BLOB_BASE_URL", "").rstrip("/")
AZURE_SAS_TOKEN = os.getenv("AZURE_SAS_TOKEN", "").lstrip("?")
AZURE_YEAR_START = int(os.getenv("AZURE_YEAR_START", str(_DEFAULT_YEAR_START)))
AZURE_YEAR_END = int(os.getenv("AZURE_YEAR_END", str(_DEFAULT_YEAR_END)))

_SERIES_CACHE: dict[tuple[str, str, str], pd.Series] = {}


def _norm(s: str) -> str:
    """Normalise whitespace and title-case a commodity / market name."""
    return re.sub(r"\s+", " ", s.strip().title())


class DuckDBClient:
    """
    Thin wrapper around a DuckDB in-process connection.

    Prefers `daily_state_prices.parquet` for state-level queries and charts
    when present, and registers yearly `prices` partitions lazily so queries
    that only touch state-level aggregates avoid downloading yearly files.
    """

    def __init__(self, db_path: str = ":memory:", threads: int = 4, source: Optional[str] = None):
        self.conn = duckdb.connect(db_path)
        self.conn.execute(f"SET threads={threads}")
        self.has_daily_state_prices = False
        self._prices_registered = False
        self._prices_view_sql: Optional[str] = None

        chosen = source or DATA_SOURCE
        use_azure = (
            chosen == "azure"
            or (chosen == "auto" and bool(AZURE_BASE_URL and AZURE_SAS_TOKEN))
        )

        if use_azure:
            self._init_azure()
        else:
            self._init_local()

    def _discover_azure_blobs(self) -> tuple[bool, list[str]]:
        """Discover daily_state_prices.parquet and available data_{YYYY}.parquet URLs."""
        list_url = f"{AZURE_BASE_URL}?restype=container&comp=list&{AZURE_SAS_TOKEN}"
        try:
            resp = requests.get(list_url, timeout=10)
            if resp.status_code == 200:
                root = ET.fromstring(resp.text)
                names = [el.text for el in root.findall(".//Blob/Name") if el.text]
                has_daily = DAILY_SUMMARY_BLOB in names
                year_blobs: list[tuple[int, str]] = []
                for name in names:
                    m = YEAR_BLOB_RE.match(name)
                    if m:
                        yr = int(m.group(1))
                        if AZURE_YEAR_START <= yr <= AZURE_YEAR_END:
                            year_blobs.append((yr, name))
                urls = [
                    f"{AZURE_BASE_URL}/{name}?{AZURE_SAS_TOKEN}"
                    for _, name in sorted(year_blobs)
                ]
                return has_daily, urls
        except Exception as exc:
            logger.debug("Azure container list probe failed, falling back to HEAD checks: %s", exc)

        # Fallback if SAS token only grants read ('r') without list ('l')
        has_daily = False
        daily_url = f"{AZURE_BASE_URL}/{DAILY_SUMMARY_BLOB}?{AZURE_SAS_TOKEN}"
        try:
            head_resp = requests.head(daily_url, timeout=5)
            has_daily = head_resp.status_code == 200
        except Exception:
            has_daily = False

        urls = [
            f"{AZURE_BASE_URL}/data_{year}.parquet?{AZURE_SAS_TOKEN}"
            for year in range(AZURE_YEAR_START, AZURE_YEAR_END + 1)
        ]
        return has_daily, urls

    def _init_azure(self) -> None:
        if not (AZURE_BASE_URL and AZURE_SAS_TOKEN):
            raise RuntimeError(
                "Azure source selected but AZURE_BLOB_BASE_URL / AZURE_SAS_TOKEN "
                "are not set. Check your .env file."
            )

        self.conn.execute("INSTALL httpfs;")
        self.conn.execute("LOAD httpfs;")
        self.conn.execute("SET enable_http_metadata_cache=true;")
        self.conn.execute("SET http_keep_alive=true;")

        has_daily, urls = self._discover_azure_blobs()

        if has_daily:
            daily_url = f"{AZURE_BASE_URL}/{DAILY_SUMMARY_BLOB}?{AZURE_SAS_TOKEN}"
            self.conn.execute(f"""
                CREATE OR REPLACE VIEW daily_state_prices AS
                SELECT * FROM read_parquet('{daily_url}')
            """)
            self.has_daily_state_prices = True
            logger.info("DuckDB ready — Azure daily_state_prices.parquet registered")

        if urls:
            url_list_sql = ", ".join(f"'{u}'" for u in urls)
            self._prices_view_sql = f"""
                CREATE OR REPLACE VIEW prices AS
                SELECT * FROM read_parquet([{url_list_sql}])
            """
            if not self.has_daily_state_prices:
                self._ensure_prices_view()
                logger.info(
                    "DuckDB ready — Azure Blob source, %d yearly file(s) (%d-%d)",
                    len(urls), AZURE_YEAR_START, AZURE_YEAR_END,
                )
        elif not self.has_daily_state_prices:
            raise FileNotFoundError(
                f"No Parquet blobs found at {AZURE_BASE_URL} for years {AZURE_YEAR_START}-{AZURE_YEAR_END}."
            )

    def _init_local(self) -> None:
        """Register views from local data/parquet/."""
        if not PARQUET_DIR.exists():
            raise FileNotFoundError(
                f"Parquet directory not found: {PARQUET_DIR.resolve()}\n"
                "Run  python -m src.data.json_to_parquet  first, "
                "or set DATA_SOURCE=azure in .env to use Azure Blob."
            )

        if LOCAL_DAILY_SUMMARY.exists():
            self.conn.execute(f"""
                CREATE OR REPLACE VIEW daily_state_prices AS
                SELECT * FROM read_parquet('{LOCAL_DAILY_SUMMARY.as_posix()}')
            """)
            self.has_daily_state_prices = True
            logger.info("DuckDB ready — local daily_state_prices.parquet registered")

        parts = list(PARQUET_DIR.glob("year=*/*.parquet"))
        if parts:
            self._prices_view_sql = f"""
                CREATE OR REPLACE VIEW prices AS
                SELECT *
                FROM read_parquet(
                    '{LOCAL_GLOB}',
                    hive_partitioning = true
                )
            """
            if not self.has_daily_state_prices:
                self._ensure_prices_view()
                logger.info(
                    "DuckDB ready — local source, %d partition file(s) registered as view 'prices'",
                    len(parts),
                )
        elif not self.has_daily_state_prices:
            raise FileNotFoundError(
                f"No Parquet files found in {PARQUET_DIR.resolve()}\n"
                "Run  python -m src.data.json_to_parquet  first, "
                "or set DATA_SOURCE=azure in .env to use Azure Blob."
            )

    def _ensure_prices_view(self) -> None:
        """Lazily register the full `prices` view only when a query needs it."""
        if self._prices_registered:
            return
        if not self._prices_view_sql:
            raise RuntimeError("Yearly `prices` Parquet partitions are not configured or available.")
        self.conn.execute(self._prices_view_sql)
        self._prices_registered = True

    @property
    def state_source_table(self) -> str:
        """Table/view name used for state-level queries."""
        return "daily_state_prices" if self.has_daily_state_prices else "prices"

    # ── Core query methods ─────────────────────────────────────────────────

    def query(self, sql: str, params: Optional[list] = None) -> pd.DataFrame:
        """Execute SQL and return a pandas DataFrame."""
        if re.search(r"\bprices\b", sql, flags=re.IGNORECASE):
            self._ensure_prices_view()
        if params is not None:
            return self.conn.execute(sql, params).df()
        return self.conn.execute(sql).df()

    def scalar(self, sql: str, params: Optional[list] = None):
        """Execute SQL that returns a single value."""
        if re.search(r"\bprices\b", sql, flags=re.IGNORECASE):
            self._ensure_prices_view()
        if params is not None:
            return self.conn.execute(sql, params).fetchone()[0]
        return self.conn.execute(sql).fetchone()[0]

    # ── Catalogue helpers ──────────────────────────────────────────────────

    def distinct_crops(self) -> list[str]:
        """Return sorted distinct commodities (prefers daily_state_prices when available)."""
        table = self.state_source_table
        df = self.query(f"SELECT DISTINCT commodity AS crop FROM {table} ORDER BY crop")
        return df["crop"].tolist()

    def distinct_states(self) -> list[str]:
        """Return sorted distinct states (prefers daily_state_prices when available)."""
        table = self.state_source_table
        df = self.query(f"SELECT DISTINCT state FROM {table} ORDER BY state")
        return df["state"].tolist()

    def overview(self) -> dict:
        """High-level stats across the full dataset."""
        self._ensure_prices_view()
        row = self.conn.execute("""
            SELECT
                COUNT(*)                            AS total_rows,
                COUNT(DISTINCT commodity)           AS unique_crops,
                COUNT(DISTINCT market)              AS unique_markets,
                COUNT(DISTINCT state)               AS unique_states,
                MIN(arrival_date)                   AS date_from,
                MAX(arrival_date)                   AS date_to,
                ROUND(AVG(modal_price), 2)          AS avg_modal_price,
                ROUND(MEDIAN(modal_price), 2)       AS median_modal_price
            FROM prices
        """).fetchone()
        keys = [
            "total_rows", "unique_crops", "unique_markets",
            "unique_states", "date_from", "date_to",
            "avg_modal_price", "median_modal_price",
        ]
        return dict(zip(keys, row))

    def list_crops(self, min_records: int = 100) -> pd.DataFrame:
        """Return all commodities with at least min_records records."""
        self._ensure_prices_view()
        return self.query(f"""
            SELECT
                commodity,
                COUNT(*)                      AS records,
                COUNT(DISTINCT market)        AS markets,
                COUNT(DISTINCT state)         AS states,
                ROUND(MEDIAN(modal_price), 2) AS median_price
            FROM prices
            GROUP BY commodity
            HAVING COUNT(*) >= {int(min_records)}
            ORDER BY records DESC
        """)

    def list_state(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """List states for a commodity ordered by record count."""
        params: list = []
        where = ""
        if commodity:
            where = "WHERE commodity = ?"
            params.append(_norm(commodity))

        if self.has_daily_state_prices:
            return self.query(
                f"""
                SELECT
                    state,
                    SUM(record_count) AS records,
                    MIN(arrival_date) AS first_date,
                    MAX(arrival_date) AS last_date
                FROM daily_state_prices
                {where}
                GROUP BY state
                ORDER BY records DESC
                """,
                params,
            )

        self._ensure_prices_view()
        return self.query(
            f"""
            SELECT
                state,
                COUNT(*)          AS records,
                MIN(arrival_date) AS first_date,
                MAX(arrival_date) AS last_date
            FROM prices
            {where}
            GROUP BY state
            ORDER BY records DESC
            """,
            params,
        )

    # ── Time-series extraction ─────────────────────────────────────────────

    def crop_series(
        self,
        commodity: str,
        state: str,
        freq: str = "W",
    ) -> pd.Series:
        """
        Extract a modal_price time series for one commodity-state pair.
        Prefers `daily_state_prices.parquet` when available.
        """
        nc = _norm(commodity)
        ns = _norm(state)

        cache_key = (nc, ns, freq)
        if cache_key in _SERIES_CACHE:
            return _SERIES_CACHE[cache_key].copy()

        if self.has_daily_state_prices:
            df = self.query(
                """
                SELECT arrival_date, modal_price
                FROM daily_state_prices
                WHERE commodity = ? AND state = ?
                ORDER BY arrival_date
                """,
                [nc, ns],
            )
        else:
            self._ensure_prices_view()
            df = self.query(
                """
                SELECT
                    arrival_date,
                    MEDIAN(modal_price) AS modal_price
                FROM prices
                WHERE
                    commodity = ?
                    AND state = ?
                GROUP BY arrival_date
                ORDER BY arrival_date
                """,
                [nc, ns],
            )

        if df.empty:
            raise ValueError(
                f"No data found for commodity='{nc}', state='{ns}'.\n"
                f"Check  db.list_state('{nc}')  for valid state names."
            )

        series = (
            df.set_index(pd.to_datetime(df["arrival_date"]))["modal_price"]
            .asfreq("D")
            .ffill()
            .resample(freq)
            .median()
            .dropna()
        )
        series.name = "modal_price"
        _SERIES_CACHE[cache_key] = series.copy()
        logger.info(
            "Series loaded (%s): %s @ %s — %d %s-frequency points (%s → %s)",
            self.state_source_table,
            nc, ns, len(series), freq,
            series.index[0].date(), series.index[-1].date(),
        )
        return series

    def state_summary(self, year: Optional[int] = None) -> pd.DataFrame:
        """Median price per state. Optionally filter by year."""
        self._ensure_prices_view()
        where = f"WHERE year = {int(year)}" if year else ""
        return self.query(f"""
            SELECT
                state,
                COUNT(DISTINCT commodity)     AS crops,
                COUNT(DISTINCT market)        AS markets,
                COUNT(*)                      AS records,
                ROUND(MEDIAN(modal_price), 2) AS median_price,
                ROUND(STDDEV(modal_price), 2) AS price_stddev
            FROM prices
            {where}
            GROUP BY state
            ORDER BY records DESC
        """)

    def seasonal_avg(self, commodity: str) -> pd.DataFrame:
        """Monthly average price for one commodity across all years."""
        nc = _norm(commodity)
        if self.has_daily_state_prices:
            return self.query(
                """
                SELECT
                    month,
                    ROUND(SUM(mean_price * record_count) / NULLIF(SUM(record_count), 0), 2) AS avg_price,
                    ROUND(MEDIAN(modal_price), 2)                                           AS median_price,
                    ROUND(STDDEV(modal_price), 2)                                           AS price_stddev,
                    SUM(record_count)                                                       AS records
                FROM daily_state_prices
                WHERE regexp_replace(commodity, '\\s+', ' ') = ?
                GROUP BY month
                ORDER BY month
                """,
                [nc],
            )

        self._ensure_prices_view()
        return self.query(
            """
            SELECT
                month,
                ROUND(AVG(modal_price),    2) AS avg_price,
                ROUND(MEDIAN(modal_price), 2) AS median_price,
                ROUND(STDDEV(modal_price), 2) AS price_stddev,
                COUNT(*)                      AS records
            FROM prices
            WHERE regexp_replace(commodity, '\\s+', ' ') = ?
            GROUP BY month
            ORDER BY month
            """,
            [nc],
        )

    def yearly_trend(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """Year-on-year median price trend."""
        params: list = []
        where = ""
        if commodity:
            where = "WHERE regexp_replace(commodity, '\\s+', ' ') = ?"
            params.append(_norm(commodity))

        if self.has_daily_state_prices:
            return self.query(
                f"""
                SELECT
                    year,
                    ROUND(MEDIAN(modal_price), 2)                                           AS median_price,
                    ROUND(SUM(mean_price * record_count) / NULLIF(SUM(record_count), 0), 2) AS avg_price,
                    SUM(record_count)                                                       AS records
                FROM daily_state_prices
                {where}
                GROUP BY year
                ORDER BY year
                """,
                params,
            )

        self._ensure_prices_view()
        return self.query(
            f"""
            SELECT
                year,
                ROUND(MEDIAN(modal_price), 2) AS median_price,
                ROUND(AVG(modal_price),    2) AS avg_price,
                COUNT(*)                      AS records
            FROM prices
            {where}
            GROUP BY year
            ORDER BY year
            """,
            params,
        )

    def top_volatile_markets(
        self, commodity: str, top_n: int = 10
    ) -> pd.DataFrame:
        """Markets with highest price volatility for a given commodity."""
        nc = _norm(commodity)
        self._ensure_prices_view()
        return self.query(
            f"""
            SELECT
                market,
                state,
                ROUND(STDDEV(modal_price), 2)                    AS volatility,
                ROUND(MEDIAN(modal_price), 2)                    AS median_price,
                ROUND(STDDEV(modal_price) / AVG(modal_price), 3) AS cv,
                COUNT(*)                                         AS records
            FROM prices
            WHERE regexp_replace(commodity, '\\s+', ' ') = ?
            GROUP BY market, state
            HAVING COUNT(*) >= 52
            ORDER BY volatility DESC
            LIMIT {int(top_n)}
            """,
            [nc],
        )

    def price_correlation(self, commodity: str) -> pd.DataFrame:
        """Monthly median price correlation between states."""
        nc = _norm(commodity)
        if self.has_daily_state_prices:
            return self.query(
                """
                SELECT
                    year,
                    month,
                    state,
                    ROUND(MEDIAN(modal_price), 2) AS median_price
                FROM daily_state_prices
                WHERE regexp_replace(commodity, '\\s+', ' ') = ?
                GROUP BY year, month, state
                ORDER BY year, month, state
                """,
                [nc],
            )

        self._ensure_prices_view()
        return self.query(
            """
            SELECT
                year,
                month,
                state,
                ROUND(MEDIAN(modal_price), 2) AS median_price
            FROM prices
            WHERE regexp_replace(commodity, '\\s+', ' ') = ?
            GROUP BY year, month, state
            ORDER BY year, month, state
            """,
            [nc],
        )

    def close(self) -> None:
        self.conn.close()
        logger.info("DuckDB connection closed.")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
