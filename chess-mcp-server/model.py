"""Load the persisted rating model and run inference. Used by app.py (live serving)."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib

from features import FEATURE_NAMES

# The model is trained on a pandas DataFrame (named columns) but served with a plain
# list here to avoid a pandas dependency in the live request path; sklearn warns about
# the missing feature names on every prediction, which is harmless — silence it.
warnings.filterwarnings(
    "ignore", message="X does not have valid feature names", category=UserWarning
)

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "rating_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


class ModelNotTrainedError(RuntimeError):
    """Raised when rating_model.joblib doesn't exist yet — run train.py first."""


_cached_bundle: dict | None = None


def load_model() -> dict:
    """Load and cache the {'model', 'feature_names', 'time_class'} bundle for this process."""
    global _cached_bundle
    if _cached_bundle is not None:
        return _cached_bundle

    if not MODEL_PATH.exists():
        raise ModelNotTrainedError(
            f"No trained model found at {MODEL_PATH}. Run train.py first to train one."
        )

    _cached_bundle = joblib.load(MODEL_PATH)
    return _cached_bundle


def predict_rating(features: dict[str, float]) -> float:
    """Predict a rating from a computed feature dict, using the model's stored feature order."""
    bundle = load_model()
    feature_names = bundle.get("feature_names", FEATURE_NAMES)
    vector = [[features[name] for name in feature_names]]
    prediction = bundle["model"].predict(vector)
    return float(prediction[0])


def load_metadata() -> dict | None:
    """Return parsed model_metadata.json, or None if it doesn't exist yet."""
    if not METADATA_PATH.exists():
        return None
    with open(METADATA_PATH) as f:
        return json.load(f)
