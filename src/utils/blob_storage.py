from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

_CURRENT_YEAR = datetime.now().year
BASE_URL = os.getenv("AZURE_BLOB_BASE_URL", "").rstrip("/")
SAS_TOKEN = os.getenv("AZURE_SAS_TOKEN", "").lstrip("?")
YEAR_START = int(os.getenv("AZURE_YEAR_START", str(_CURRENT_YEAR - 9)))
YEAR_END = int(os.getenv("AZURE_YEAR_END", str(_CURRENT_YEAR)))


def parquet_url(year: int) -> str:
    token_str = f"?{SAS_TOKEN}" if SAS_TOKEN else ""
    return f"{BASE_URL}/data_{year}.parquet{token_str}"


def daily_state_prices_url() -> str:
    token_str = f"?{SAS_TOKEN}" if SAS_TOKEN else ""
    return f"{BASE_URL}/daily_state_prices.parquet{token_str}"


def all_parquet_urls():
    return [
        parquet_url(year)
        for year in range(YEAR_START, YEAR_END + 1)
    ]
