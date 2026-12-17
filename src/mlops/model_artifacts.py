"""Utilities for locating and materializing forecasting model artifacts."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from src.models.arima_model import ARIMAForecaster
from src.models.ensemble_forecaster import EnsemblePriceForecaster
from src.models.lstm_forecaster import LSTMPriceForecaster
from src.models.tabular_forecaster import XGBoostPriceForecaster
from src.utils.duckdb_client import DuckDBClient

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def artifact_path(model: str, crop: str, state: str) -> Path:
    """Return the canonical artifact path for a model/crop/state combination."""
    tag = f"{crop.lower().replace(' ', '_')}_{state.lower().replace(' ', '_')}"
    if model == "arima":
        return MODELS_DIR / f"arima_{tag}.pkl"
    if model == "xgb":
        return MODELS_DIR / f"xgb_{tag}.pkl"
    if model == "lstm":
        return MODELS_DIR / f"lstm_{tag}.pt"
    if model == "ensemble":
        return MODELS_DIR / f"ensemble_{tag}.pkl"
    raise ValueError(f"Unknown model type: {model}")


def _try_download_from_azure(artifact: Path) -> bool:
    """Try downloading `crops-models/latest/<artifact.name>` if Azure connection string is set."""
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING", "").strip()
    if not conn_str:
        return False
    try:
        from azure.core.exceptions import ResourceNotFoundError
        from azure.storage.blob import BlobServiceClient

        blob_name = f"latest/{artifact.name}"
        service = BlobServiceClient.from_connection_string(conn_str)
        blob = service.get_container_client("crops-models").get_blob_client(blob_name)
        stream = blob.download_blob()
        artifact.parent.mkdir(parents=True, exist_ok=True)
        with open(artifact, "wb") as f:
            for chunk in stream.chunks():
                f.write(chunk)
        logger.info("Downloaded model artifact from crops-models/%s", blob_name)
        return True
    except ResourceNotFoundError:
        return False
    except Exception as exc:
        logger.debug("Could not fetch %s from Azure crops-models: %s", artifact.name, exc)
        return False


def ensure_model_artifact(model_name: str, crop: str, state: str) -> tuple[object, Path]:
    """Load an existing model (local or Azure latest/) or train and save one if missing."""
    artifact = artifact_path(model_name, crop, state)
    if not artifact.exists():
        _try_download_from_azure(artifact)

    if artifact.exists():
        if model_name == "arima":
            return ARIMAForecaster.load(str(artifact)), artifact
        if model_name == "xgb":
            return XGBoostPriceForecaster.load(str(artifact)), artifact
        if model_name == "ensemble":
            return EnsemblePriceForecaster.load(str(artifact)), artifact
        return LSTMPriceForecaster.load(str(artifact)), artifact

    db = DuckDBClient()
    series = db.crop_series(crop, state, freq="D")

    if model_name == "arima":
        model = ARIMAForecaster(crop=crop, state=state, order=(1, 1, 1))
    elif model_name == "xgb":
        model = XGBoostPriceForecaster(crop=crop, state=state)
    elif model_name == "ensemble":
        model = EnsemblePriceForecaster(crop=crop, state=state)
    else:
        model = LSTMPriceForecaster(crop=crop, state=state)

    model.fit(series)
    model.save(str(artifact))
    return model, artifact
