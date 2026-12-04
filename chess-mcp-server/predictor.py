"""Shared prediction logic used by both the website (web.py) and the MCP server (app.py).

One call to predict(username) fetches a player's chess.com data once and returns:
  - their current rapid rating,
  - the strength model's estimate (from results and opponents only, never their rating),
  - the calibrated 30-day "normal range" — the target to beat — if the range model exists.

Everything a user could see as an error is raised as PredictionError with a readable message.
"""

from __future__ import annotations

import re
import time

import joblib
import pandas as pd

import chess_client
import features
import forecast
import model
from chess_client import ChessComAPIError
from model import ModelNotTrainedError

TIME_CLASS = "rapid"  # both models were trained on rapid games only
MAX_GAMES = 200  # same cap the models were trained with
PARALLEL_FETCHES = 4  # months fetched at once; keeps a 24-month scan to a few seconds

# chess.com usernames: letters, digits, underscores and hyphens, 3-25 characters.
# Validating also stops anything odd from being inserted into the API URL.
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,25}$")


class PredictionError(Exception):
    """A problem worth showing to the user as-is (unknown player, too few games, ...)."""


def normalize_username(raw: str) -> str:
    username = (raw or "").strip().lstrip("@").lower()
    if not username:
        raise PredictionError("Enter a chess.com username.")
    if not _USERNAME_RE.fullmatch(username):
        raise PredictionError(
            "That doesn't look like a chess.com username "
            "(3-25 letters, numbers, underscores or hyphens)."
        )
    return username


def _api_error_message(exc: ChessComAPIError, username: str) -> str:
    if exc.status_code == 404:
        return f"No chess.com player named '{username}'."
    if exc.status_code == 429:
        return "chess.com is rate-limiting requests right now. Please try again in a minute."
    return "Couldn't reach chess.com. Please try again in a moment."


_range_model: dict | None = None


def _load_range_model() -> dict | None:
    global _range_model
    if _range_model is None and forecast.RANGE_MODEL_PATH.exists():
        _range_model = joblib.load(forecast.RANGE_MODEL_PATH)
    return _range_model


def _forecast_range(records: list[dict], stats: dict, now: float) -> dict | None:
    """30-day normal range in rating points, or None if it can't be computed for this player."""
    range_model = _load_range_model()
    if range_model is None or len(records) < forecast.MIN_HISTORY:
        return None

    row = forecast.forecast_features(records, now, stats)
    if not set(range_model["feature_cols"]) <= set(row):
        # forecast_features() changed since the model was saved; re-run
        # `python forecast.py --range --save` rather than predicting with mismatched inputs.
        return None

    low, high = forecast.predict_range(range_model, pd.DataFrame([row]))
    base = records[-1]["my_rating"]  # the range model predicts change from the latest game's rating
    return {
        "low": round(base + float(low[0])),
        "high": round(base + float(high[0])),
        "coverage": range_model["coverage"],
        "horizon_days": range_model.get("horizon_days", 30),
    }


def predict(raw_username: str) -> dict:
    """Run both models for one player. Raises PredictionError with a user-facing message."""
    username = normalize_username(raw_username)

    try:
        stats = chess_client.get_player_stats(username)
        games = chess_client.get_recent_games(
            username, max_games=MAX_GAMES, time_class=TIME_CLASS, rated_only=True, parallel=PARALLEL_FETCHES
        )
    except ChessComAPIError as exc:
        raise PredictionError(_api_error_message(exc, username)) from exc

    current = stats.get(f"chess_{TIME_CLASS}", {}).get("last", {}).get("rating")
    if current is None:
        raise PredictionError(f"'{username}' hasn't played any rated {TIME_CLASS} games.")

    strength_features = features.compute_features(games, username)
    if strength_features is None:
        raise PredictionError(
            f"'{username}' needs at least {features.MIN_GAMES} rated {TIME_CLASS} games "
            "in the last two years for a prediction."
        )

    try:
        estimated = model.predict_rating(strength_features)
    except ModelNotTrainedError as exc:
        raise PredictionError("The prediction model isn't available right now.") from exc

    records = sorted(
        (r for r in features.extract_own_game_records(games, username) if r["end_time"]),
        key=lambda r: r["end_time"],
    )
    metadata = model.load_metadata() or {}

    return {
        "username": username,
        "time_class": TIME_CLASS,
        "current_rating": current,
        "estimated_strength": round(estimated),
        "games_used": int(strength_features["games_count"]),
        "strength_model_mae": metadata.get("mae"),
        "forecast": _forecast_range(records, stats, time.time()),
    }
