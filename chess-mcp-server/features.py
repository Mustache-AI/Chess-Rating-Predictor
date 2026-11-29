"""Feature engineering shared by train.py (offline) and app.py (live serving).

Keeping this as the single source of truth for feature computation guarantees
train/serve parity: the exact same function turns raw chess.com games into the
feature vector the model was trained on.
"""

from __future__ import annotations

import statistics

MIN_GAMES = 10  # players with fewer usable rated games are skipped/rejected
RECENT_WINDOW = 20  # "recent" features look at this many most-recent games

# Deliberately excludes every rating of the player's own. The label is the player's
# current rating, which equals their rating in their latest game almost exactly, so
# any own-rating feature lets the model copy the answer instead of inferring strength
# from results. Everything here is derived from opponents' ratings and game outcomes.
# No wall-clock features (e.g. days since last game): training rows come from a cache
# that may be months old, so they would differ systematically from live requests.
FEATURE_NAMES: list[str] = [
    "games_count",
    "score_rate",
    "draw_rate",
    "avg_opponent_rating",
    "opponent_rating_std",
    "recent_avg_opponent_rating",
    "recent_score_rate",
    "performance_rating",
    "recent_performance_rating",
    "pct_white",
    "timeout_loss_rate",
]


def opening_family(eco_url: str | None) -> str | None:
    """Broad opening name from chess.com's eco URL, e.g.
    ".../openings/Italian-Game-Two-Knights-Modern-Bishops-Opening...6.c3" -> "Italian-Game".

    Keeps the first two words of the name so variations of one opening group together.
    """
    if not eco_url or "/openings/" not in eco_url:
        return None
    name = eco_url.rsplit("/openings/", 1)[1]
    words = []
    for word in name.split("-"):
        if any(ch.isdigit() for ch in word) or "." in word:
            break  # move notation starts here (e.g. "2.Nf3", "6...d5")
        words.append(word)
    return "-".join(words[:2]) or None


def extract_own_game_records(games: list[dict], username: str) -> list[dict]:
    """Normalize raw chess.com game dicts into per-game records from username's perspective.

    Matches against white/black usernames case-insensitively (chess.com preserves
    display casing in game objects but lowercases it in profile/stats endpoints).
    Drops variant games and games missing rating data for either side. Records are returned in the
    same order as the input (assumed chronological, oldest-first within the slice
    the caller provides).
    """
    target = username.lower()
    records: list[dict] = []

    for game in games:
        if game.get("rules", "chess") != "chess":
            continue  # skip variants (chess960, threecheck, ...) that share time classes
        white = game.get("white", {})
        black = game.get("black", {})

        if white.get("username", "").lower() == target:
            mine, opponent, color = white, black, "white"
        elif black.get("username", "").lower() == target:
            mine, opponent, color = black, white, "black"
        else:
            continue

        my_rating = mine.get("rating")
        opponent_rating = opponent.get("rating")
        if my_rating is None or opponent_rating is None:
            continue

        records.append(
            {
                "end_time": game.get("end_time"),
                "my_rating": my_rating,
                "opponent_rating": opponent_rating,
                "result": mine.get("result"),
                "color": color,
                "opening": opening_family(game.get("eco")),
            }
        )

    return records


_WIN_RESULTS = {"win"}
_DRAW_RESULTS = {"agreed", "repetition", "stalemate", "insufficient", "50move", "timevsinsufficient"}
# All other result strings (checkmated, timeout, resigned, abandoned, etc.) count as losses.


def performance_rating(opponent_ratings: list[float], score: float) -> float:
    """Elo performance rating: the rating whose expected score vs these opponents equals score.

    Solved by bisection. Score is clamped half a point away from 0 and n so a perfect
    (or winless) record gives a finite value instead of +/- infinity.
    """
    n = len(opponent_ratings)
    target = min(max(score, 0.5), n - 0.5)
    lo, hi = 0.0, 4000.0
    for _ in range(50):
        mid = (lo + hi) / 2
        expected = sum(1 / (1 + 10 ** ((opp - mid) / 400)) for opp in opponent_ratings)
        if expected < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _score(result: str | None) -> float:
    if result in _WIN_RESULTS:
        return 1.0
    if result in _DRAW_RESULTS:
        return 0.5
    return 0.0


def compute_features(games: list[dict], username: str) -> dict[str, float] | None:
    """Build the feature dict (keys == FEATURE_NAMES) from raw games for one time class.

    Returns None if fewer than MIN_GAMES usable records remain after filtering.
    """
    records = extract_own_game_records(games, username)
    if len(records) < MIN_GAMES:
        return None

    records.sort(key=lambda r: r["end_time"] or 0)
    recent = records[-RECENT_WINDOW:]

    n = len(records)
    scores = [_score(r["result"]) for r in records]
    opponent_ratings = [r["opponent_rating"] for r in records]
    recent_scores = scores[-RECENT_WINDOW:]
    recent_opponent_ratings = [r["opponent_rating"] for r in recent]

    return {
        "games_count": float(n),
        "score_rate": sum(scores) / n,
        "draw_rate": sum(1 for s in scores if s == 0.5) / n,
        "avg_opponent_rating": statistics.fmean(opponent_ratings),
        "opponent_rating_std": statistics.pstdev(opponent_ratings),
        "recent_avg_opponent_rating": statistics.fmean(recent_opponent_ratings),
        "recent_score_rate": statistics.fmean(recent_scores),
        "performance_rating": performance_rating(opponent_ratings, sum(scores)),
        "recent_performance_rating": performance_rating(recent_opponent_ratings, sum(recent_scores)),
        "pct_white": sum(1 for r in records if r["color"] == "white") / n,
        "timeout_loss_rate": sum(1 for r in records if r["result"] == "timeout") / n,
    }
