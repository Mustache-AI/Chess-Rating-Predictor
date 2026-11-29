"""MCP server exposing chess.com data and rating-prediction tools.

Claude (running in Claude Desktop, Claude Code, or another MCP client) is the
brain that decides when to call these tools — this server never calls the
Claude API itself, it just wraps chess.com's public API and a locally trained
regression model.
"""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

import chess_client
import features
import model
from chess_client import ChessComAPIError
from model import ModelNotTrainedError

mcp = MCPServer("chess-rating-predictor")


def _error(message: str) -> str:
    return json.dumps({"error": message})


@mcp.tool()
def fetch_player_stats(username: str) -> str:
    """Fetch a chess.com player's public profile and rating stats.

    Returns JSON with profile info (title, name, country, followers) and, for
    each time class the player has played (blitz, rapid, bullet, daily), their
    last/best rating and win/loss/draw record. Returns {"error": ...} if the
    username doesn't exist or chess.com is unreachable.
    """
    try:
        profile = chess_client.get_player_profile(username)
        stats = chess_client.get_player_stats(username)
    except ChessComAPIError as exc:
        return _error(str(exc))

    return json.dumps({"profile": profile, "stats": stats})


@mcp.tool()
def fetch_player_games(username: str, count: int = 20, time_class: str = "rapid") -> str:
    """Fetch a chess.com player's most recent rated games for one time class.

    time_class is one of "blitz", "rapid", "bullet", "daily" (default "rapid").
    count is clamped to 1-100. Returns a JSON list of simplified game summaries
    (end_time, color, result, my_rating, opponent_username, opponent_rating,
    url) — PGN is omitted to keep the payload small. Returns {"error": ...} on
    an unknown username or API failure.
    """
    count = max(1, min(count, 100))

    try:
        games = chess_client.get_recent_games(username, max_games=count, time_class=time_class, rated_only=True)
    except ChessComAPIError as exc:
        return _error(str(exc))

    records = features.extract_own_game_records(games, username)
    summaries = [
        {
            "end_time": r["end_time"],
            "color": r["color"],
            "result": r["result"],
            "my_rating": r["my_rating"],
            "opponent_rating": r["opponent_rating"],
        }
        for r in records
    ]
    return json.dumps(summaries)


@mcp.tool()
def predict_rating(username: str, time_class: str = "rapid") -> str:
    """Predict a chess.com player's current rating from their recent game history.

    Estimates strength purely from results and opponents (score rate, opponent
    ratings, Elo performance rating, recent form). The model never sees the
    player's own rating, so actual_current_rating is a genuine check on the
    prediction. time_class is one of "blitz",
    "rapid", "bullet", "daily" (default "rapid"). Returns JSON: {username,
    time_class, predicted_rating, actual_current_rating, num_games_used,
    model_mae_at_training}. Returns {"error": ...} if the username is unknown,
    if too few rated games exist in that time class, or if no model has been
    trained yet (run train.py first).
    """
    try:
        stats = chess_client.get_player_stats(username)
        games = chess_client.get_recent_games(username, max_games=200, time_class=time_class, rated_only=True)
    except ChessComAPIError as exc:
        return _error(str(exc))

    row_features = features.compute_features(games, username)
    if row_features is None:
        return _error(
            f"Not enough rated {time_class} games found for '{username}' "
            f"(need at least {features.MIN_GAMES})."
        )

    try:
        predicted = model.predict_rating(row_features)
    except ModelNotTrainedError as exc:
        return _error(f"{exc} (run train.py to train one)")

    stats_key = f"chess_{time_class}"
    actual = stats.get(stats_key, {}).get("last", {}).get("rating")

    metadata = model.load_metadata() or {}

    return json.dumps(
        {
            "username": username,
            "time_class": time_class,
            "predicted_rating": round(predicted),
            "actual_current_rating": actual,
            "num_games_used": int(row_features["games_count"]),
            "model_mae_at_training": metadata.get("mae"),
        }
    )


@mcp.tool()
def model_info() -> str:
    """Return metadata about the currently loaded rating-prediction model.

    Includes training date, target time_class, number of training samples,
    feature list, and test-set MAE/R^2. Returns {"error": ...} if no model has
    been trained yet.
    """
    metadata = model.load_metadata()
    if metadata is None:
        return _error("No trained model found. Run train.py first.")
    return json.dumps(metadata)


if __name__ == "__main__":
    mcp.run()
