"""Offline training pipeline: collect chess.com data -> engineer features -> train -> persist.

Not part of the live MCP server request path — run manually/periodically:

    python train.py --target-n 500
    python train.py --cache-only     # retrain from data/raw/ without touching the network
    python train.py --crawl-under 400 --crawl-target 150   # add low-rated players, then retrain

Training data strategy: seed usernames come from data/seed_usernames.txt (user-curated),
falling back to chess.com's titled-player lists only if that file is empty. From each seed,
a BFS crawl over real opponents (found in their game history) expands the candidate pool —
since chess.com pairs similarly-rated opponents, this naturally yields a broad, realistic
rating distribution even from a small hand-picked seed list.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

import chess_client
import features
from chess_client import ChessComAPIError
from model import METADATA_PATH, MODEL_PATH

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SEED_FILE = DATA_DIR / "seed_usernames.txt"
RAW_DIR = DATA_DIR / "raw"
DATASET_PATH = DATA_DIR / "training_dataset.csv"

TITLED_FALLBACK = ["GM", "FM", "CM"]
TITLED_FALLBACK_LIMIT = 15  # usernames pulled per title, only used as a bootstrap fallback


def read_seed_usernames() -> list[str]:
    if SEED_FILE.exists():
        lines = [
            line.strip().lower()
            for line in SEED_FILE.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if lines:
            return lines

    print(f"[train] {SEED_FILE} is empty — falling back to titled-player bootstrap.")
    seeds: list[str] = []
    for title in TITLED_FALLBACK:
        try:
            players = chess_client.get_titled_players(title)
        except ChessComAPIError as exc:
            print(f"[train] Could not fetch titled players for {title}: {exc}")
            continue
        seeds.extend(players[:TITLED_FALLBACK_LIMIT])
    return seeds


def _raw_paths(username: str) -> dict[str, Path]:
    user_dir = RAW_DIR / username
    return {
        "dir": user_dir,
        "profile": user_dir / "profile.json",
        "stats": user_dir / "stats.json",
        "games": user_dir / "games.json",
    }


def fetch_and_cache_user(username: str, time_class: str, refresh_cache: bool) -> dict | None:
    """Fetch (or load cached) stats + recent games for username. Returns {"stats", "games"} or None on failure."""
    paths = _raw_paths(username)

    if not refresh_cache and paths["stats"].exists() and paths["games"].exists():
        stats = json.loads(paths["stats"].read_text())
        games = json.loads(paths["games"].read_text())
        return {"stats": stats, "games": games}

    try:
        profile = chess_client.get_player_profile(username)
        stats = chess_client.get_player_stats(username)
        games = chess_client.get_recent_games(username, max_games=200, time_class=time_class, rated_only=True)
    except ChessComAPIError as exc:
        print(f"[train] Skipping {username}: {exc}")
        return None

    paths["dir"].mkdir(parents=True, exist_ok=True)  # only after a successful fetch, so failures leave no empty dirs
    paths["profile"].write_text(json.dumps(profile))
    paths["stats"].write_text(json.dumps(stats))
    paths["games"].write_text(json.dumps(games))
    return {"stats": stats, "games": games}


def collect_opponents(games: list[dict], username: str) -> set[str]:
    target = username.lower()
    opponents: set[str] = set()
    for game in games:
        white = game.get("white", {}).get("username", "")
        black = game.get("black", {}).get("username", "")
        if white.lower() == target and black:
            opponents.add(black.lower())
        elif black.lower() == target and white:
            opponents.add(white.lower())
    return opponents


def _make_row(username: str, fetched: dict, time_class: str) -> dict | None:
    time_class_stats = fetched["stats"].get(f"chess_{time_class}")
    if not time_class_stats or "last" not in time_class_stats:
        return None

    row_features = features.compute_features(fetched["games"], username)
    if row_features is None:
        return None

    row_features["label"] = time_class_stats["last"]["rating"]
    row_features["username"] = username
    return row_features


def _save_dataset(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=features.FEATURE_NAMES + ["label", "username"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    return df


def build_dataset_from_cache(time_class: str, min_games: int) -> pd.DataFrame:
    """Rebuild the dataset from every user already cached in data/raw/ — no network calls.

    Use after changing feature engineering. Note the cached games were fetched for
    whatever time class the original crawl used; mixing time classes yields no rows.
    """
    features.MIN_GAMES = min_games
    rows: list[dict] = []
    for user_dir in sorted(RAW_DIR.iterdir()) if RAW_DIR.exists() else []:
        paths = _raw_paths(user_dir.name)
        if not (paths["stats"].exists() and paths["games"].exists()):
            continue
        fetched = {
            "stats": json.loads(paths["stats"].read_text()),
            "games": json.loads(paths["games"].read_text()),
        }
        row = _make_row(user_dir.name, fetched, time_class)
        if row is not None:
            rows.append(row)

    print(f"[train] Built {len(rows)} usable rows from cache.")
    return _save_dataset(rows)


def crawl_rating_band(max_rating: int, time_class: str, target_new: int, max_fetches: int, min_games: int) -> None:
    """Add players rated under max_rating to the cache, to fill a thin part of the rating range.

    A normal BFS drifts toward the crowded middle of the rating distribution. This one only
    follows opponents who were rated under max_rating in the game where we saw them, starting
    from opponents of players already cached. Stops after target_new new usable players
    (rated under max_rating, with at least min_games games) or max_fetches attempts.
    Only fills the cache — retrain afterwards with build_dataset_from_cache().
    """
    features.MIN_GAMES = min_games
    cached = {p.parent.name for p in RAW_DIR.glob("*/games.json")}

    def low_rated_opponents(games: list[dict], username: str) -> list[str]:
        found = []
        for game in games:
            for side in ("white", "black"):
                player = game.get(side, {})
                name = player.get("username", "").lower()
                if name and name != username and player.get("rating", max_rating) < max_rating:
                    found.append(name)
        return found

    queue: deque[str] = deque()
    for games_path in sorted(RAW_DIR.glob("*/games.json")):
        queue.extend(low_rated_opponents(json.loads(games_path.read_text()), games_path.parent.name))

    visited = set(cached)
    new_usable = fetches = 0
    print(f"[crawl] Looking for {target_new} new players rated under {max_rating} "
          f"({len(set(queue) - visited)} starting candidates).")

    while queue and new_usable < target_new and fetches < max_fetches:
        username = queue.popleft()
        if username in visited:
            continue
        visited.add(username)
        fetches += 1

        fetched = fetch_and_cache_user(username, time_class, refresh_cache=False)
        if fetched is None:
            continue
        row = _make_row(username, fetched, time_class)
        if row is not None and row["label"] < max_rating:
            new_usable += 1
        queue.extend(low_rated_opponents(fetched["games"], username))

        if fetches % 10 == 0:
            print(f"[crawl] {fetches} fetched, {new_usable} new usable players under {max_rating}.")

    print(f"[crawl] Done: {fetches} fetched, {new_usable} new usable players under {max_rating}.")


def build_dataset(time_class: str, target_n: int, max_depth: int, min_games: int, refresh_cache: bool) -> pd.DataFrame:
    features.MIN_GAMES = min_games  # allow --min-games to override the module default

    seeds = read_seed_usernames()
    if not seeds:
        raise RuntimeError(
            "No seed usernames available (seed file empty and titled-player fallback failed). "
            "Add usernames to data/seed_usernames.txt."
        )

    visited: set[str] = set()
    frontier: set[str] = set(seeds)
    rows: list[dict] = []

    for depth in range(max_depth + 1):
        if not frontier or len(rows) >= target_n:
            break

        next_frontier: set[str] = set()
        print(f"[train] Depth {depth}: {len(frontier)} candidate usernames.")

        for username in frontier:
            if username in visited:
                continue
            visited.add(username)

            fetched = fetch_and_cache_user(username, time_class, refresh_cache)
            if fetched is None:
                continue

            row = _make_row(username, fetched, time_class)
            if row is None:
                continue
            rows.append(row)

            next_frontier |= collect_opponents(fetched["games"], username)

            if len(rows) >= target_n:
                break

        frontier = next_frontier - visited

    print(f"[train] Collected {len(rows)} usable rows from {len(visited)} usernames visited.")
    return _save_dataset(rows)


def _new_model() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1)


def train_and_evaluate(df: pd.DataFrame, time_class: str) -> None:
    X = df[features.FEATURE_NAMES]
    y = df["label"]

    # 5-fold CV rather than a single split: with only a few hundred players, one 20%
    # holdout gives a noisy MAE. The shipped model is then fit on all rows.
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(_new_model(), X, y, cv=cv)
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    # Baselines that, like the model, never see the player's own rating.
    # (Predicting the mean is computed in-sample, which slightly flatters it.)
    baseline_mean_mae = mean_absolute_error(y, [y.mean()] * len(y))
    baseline_opponents_mae = mean_absolute_error(y, X["recent_avg_opponent_rating"])
    baseline_performance_mae = mean_absolute_error(y, X["performance_rating"])

    print(f"[train] CV MAE: {mae:.1f} rating points")
    print(f"[train] CV R^2: {r2:.3f}")
    print(f"[train] Baseline MAE (predict mean): {baseline_mean_mae:.1f}")
    print(f"[train] Baseline MAE (recent avg opponent rating): {baseline_opponents_mae:.1f}")
    print(f"[train] Baseline MAE (Elo performance rating): {baseline_performance_mae:.1f}")

    model = _new_model().fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "feature_names": features.FEATURE_NAMES, "time_class": time_class},
        MODEL_PATH,
        compress=3,  # ~4x smaller; the model is committed so the website can load it
    )

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "time_class": time_class,
        "n_samples": len(df),
        "feature_names": features.FEATURE_NAMES,
        "evaluation": "5-fold cross-validation",
        "mae": mae,
        "r2": r2,
        "baseline_mae_mean": baseline_mean_mae,
        "baseline_mae_recent_avg_opponent_rating": baseline_opponents_mae,
        "baseline_mae_performance_rating": baseline_performance_mae,
        "sklearn_version": sklearn.__version__,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"[train] Model saved to {MODEL_PATH}")
    print(f"[train] Metadata saved to {METADATA_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the chess rating prediction model.")
    parser.add_argument("--time-class", default="rapid", choices=["blitz", "rapid", "bullet", "daily"])
    parser.add_argument("--target-n", type=int, default=500)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--min-games", type=int, default=features.MIN_GAMES)
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument(
        "--cache-only", action="store_true", help="Rebuild from data/raw/ only; no chess.com requests."
    )
    parser.add_argument(
        "--crawl-under", type=int, metavar="RATING",
        help="Targeted crawl for players rated under RATING, then retrain from the full cache.",
    )
    parser.add_argument("--crawl-target", type=int, default=150, help="New usable players to find with --crawl-under.")
    parser.add_argument("--crawl-max-fetches", type=int, default=600, help="Give up after this many fetches.")
    args = parser.parse_args()

    if args.crawl_under is not None:
        crawl_rating_band(args.crawl_under, args.time_class, args.crawl_target, args.crawl_max_fetches, args.min_games)
        df = build_dataset_from_cache(time_class=args.time_class, min_games=args.min_games)
    elif args.cache_only:
        df = build_dataset_from_cache(time_class=args.time_class, min_games=args.min_games)
    else:
        df = build_dataset(
            time_class=args.time_class,
            target_n=args.target_n,
            max_depth=args.max_depth,
            min_games=args.min_games,
            refresh_cache=args.refresh_cache,
        )

    if len(df) < 20:
        raise RuntimeError(
            f"Only {len(df)} usable rows collected — need at least 20 to train a meaningful model. "
            "Add more seed usernames or increase --target-n/--max-depth."
        )

    train_and_evaluate(df, args.time_class)


if __name__ == "__main__":
    main()
