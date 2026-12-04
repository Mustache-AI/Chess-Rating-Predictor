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
import predictor
from chess_client import ChessComAPIError
from predictor import PredictionError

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
def predict_rating(username: str) -> str:
    """Estimate a chess.com player's rapid playing strength and their 30-day rating range.

    Playing strength is estimated purely from results and opponents (score rate, opponent
    ratings, Elo performance rating, recent form). The model never sees the player's own
    rating, so comparing it with actual_current_rating is meaningful. Rapid only: both
    models were trained on rapid games.

    forecast is the calibrated range the player's rating will most likely end the next
    30 days in (coverage = share of outcomes it contains); finishing above its high end
    suggests real improvement rather than luck. It's null if there aren't enough games.

    Returns JSON: {username, time_class, current_rating, estimated_strength, games_used,
    strength_model_mae, forecast: {low, high, coverage, horizon_days} | null}, or
    {"error": ...} for an unknown username, too few rapid games, or an API failure.
    Same logic as the website (predictor.py).
    """
    try:
        return json.dumps(predictor.predict(username))
    except PredictionError as exc:
        return _error(str(exc))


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
