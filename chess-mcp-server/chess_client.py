"""Thin wrapper around the chess.com public API (https://api.chess.com/pub)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE_URL = "https://api.chess.com/pub"
USER_AGENT = "chess-rating-predictor-mcp/0.1 (+https://github.com/Mustache-AI/Chess-Rating-Predictor)"
TIMEOUT_SECONDS = 10
REQUEST_PAUSE_SECONDS = 0.2
RATE_LIMIT_RETRY_SECONDS = 2.0

_session = requests.Session()
_session.headers.update({"User-Agent": USER_AGENT})


class ChessComAPIError(Exception):
    """Raised for any chess.com API failure.

    status_code is None for network-level errors (timeouts, connection failures).
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _get_json(url: str) -> dict:
    try:
        response = _session.get(url, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise ChessComAPIError(f"Network error fetching {url}: {exc}", status_code=None) from exc

    if response.status_code == 404:
        raise ChessComAPIError(f"Not found: {url}", status_code=404)
    if not response.ok:
        raise ChessComAPIError(
            f"chess.com API error {response.status_code} for {url}", status_code=response.status_code
        )

    time.sleep(REQUEST_PAUSE_SECONDS)
    return response.json()


def get_player_profile(username: str) -> dict:
    return _get_json(f"{BASE_URL}/player/{username}")


def get_player_stats(username: str) -> dict:
    return _get_json(f"{BASE_URL}/player/{username}/stats")


def get_player_archives(username: str) -> list[str]:
    """Returns archive URLs exactly as chess.com returns them (oldest-first)."""
    data = _get_json(f"{BASE_URL}/player/{username}/games/archives")
    return data.get("archives", [])


def get_games_from_archive(archive_url: str) -> list[dict]:
    data = _get_json(archive_url)
    return data.get("games", [])


def _get_archive_with_retry(archive_url: str) -> list[dict]:
    """Fetch one month, retrying once after a pause if chess.com rate-limits (HTTP 429)."""
    try:
        return get_games_from_archive(archive_url)
    except ChessComAPIError as exc:
        if exc.status_code != 429:
            raise
        time.sleep(RATE_LIMIT_RETRY_SECONDS)
        return get_games_from_archive(archive_url)


def get_recent_games(
    username: str,
    max_games: int = 200,
    time_class: str | None = None,
    rated_only: bool = True,
    max_months: int = 24,
    parallel: int = 1,
) -> list[dict]:
    """Walk a player's monthly archives newest-to-oldest, collecting up to max_games raw games.

    Optionally filters by time_class and rated status. Stops as soon as max_games are
    collected, OR after scanning max_months archive months — whichever comes first.
    The month cap matters as much as the game cap: a player with years of archives but
    little recent activity in the target time_class would otherwise force scanning their
    entire history one HTTP call per month to look for a handful of matching games.

    parallel > 1 fetches that many months at once (used by the website, where a serial
    24-month scan can take ~20s). chess.com may rate-limit parallel requests, so keep it
    small; rate-limited months are retried once. The result is identical to parallel=1:
    months are processed in the same newest-to-oldest order.
    """
    archives = get_player_archives(username)
    months = list(reversed(archives[-max_months:] if max_months else archives))
    collected: list[dict] = []
    batch_size = max(1, parallel)

    with ThreadPoolExecutor(max_workers=batch_size) as pool:
        for start in range(0, len(months), batch_size):
            batch = months[start : start + batch_size]
            for games in pool.map(_get_archive_with_retry, batch):  # map preserves order
                for game in games:
                    if time_class is not None and game.get("time_class") != time_class:
                        continue
                    if rated_only and not game.get("rated", False):
                        continue
                    collected.append(game)

            if len(collected) >= max_games:
                break

    return collected[:max_games]


def get_titled_players(title: str) -> list[str]:
    """Returns lowercase usernames for a FIDE title (e.g. 'GM', 'FM', 'CM')."""
    data = _get_json(f"{BASE_URL}/titled/{title}")
    return data.get("players", [])
