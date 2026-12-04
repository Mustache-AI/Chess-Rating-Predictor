"""Experimental: forecast a player's rating HORIZON_DAYS into the future.

Separate from train.py / the live model. Runs entirely from the cache in data/raw/:

    python forecast.py                  # default: 30-day horizon
    python forecast.py --horizon 14 --max-cutoffs 1
    python forecast.py --range          # calibrated "normal range" model (the target to beat)
    python forecast.py --range --save   # ...and save it to models/forecast_range.joblib

How samples are built ("travelling back in time"): for each player we pick cutoff
moments in their history. Features may only use games played BEFORE the cutoff;
the label is their rating at the end of the window (cutoff, cutoff + horizon].
If they played no games in that window, their rating didn't move, so the label
equals their current rating — that's a real outcome, not missing data.

The model predicts the CHANGE (future - current); we add current back afterwards.
The baseline to beat is "no change" (predict future == current).

Why a range: month-ahead rating movement is almost entirely game-to-game luck, so the
single-number forecast can't meaningfully beat "no change". What IS predictable is how
far a player is likely to move (mostly set by how much they play). The range model gives
a calibrated "normal range": finishing above its top end suggests real improvement
rather than a lucky month — the target players are meant to beat.

YOUR PART: forecast_features() below. Everything else is plumbing.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

import features
from model import MODEL_DIR
from train import RAW_DIR

DAY = 86400
RANGE_MODEL_PATH = MODEL_DIR / "forecast_range.joblib"
MIN_HISTORY = 10  # games required before a cutoff to make a sample


# ---------------------------------------------------------------------------
# YOUR PART: feature engineering
# ---------------------------------------------------------------------------

def forecast_features(history: list[dict], cutoff: float, stats: dict) -> dict[str, float]:
    """Turn the games played before `cutoff` into a feature dict.

    `history` is chronological (oldest first). Each record has:
        end_time (unix seconds), my_rating, opponent_rating, color ("white"/"black"),
        result (chess.com result string: "win", "resigned", "agreed", ...)
        opening (broad family like "Sicilian-Defense", or None if chess.com didn't record one)
    Every record is strictly before `cutoff`, so you can't accidentally leak the future
    as long as you only use `history` and `cutoff`. Never call time.time() here — "now"
    is `cutoff`.

    `stats` is the player's chess.com stats as fetched AFTER the cutoff — it is NOT
    filtered, so anything you read from it must be checked against `cutoff` by date.

    Own ratings ARE fair game in this model (the future isn't known yet).

    The starter below is deliberately minimal so you can see your features move the
    number. Ideas to try (add one at a time and re-run to see if MAE drops):
      TODO rating trend: slope of my_rating over the last 20 games
           (statistics.linear_regression(range(n), ratings).slope does the math)
      TODO activity: games played in the 30 days before cutoff
      TODO peak distance: current_rating - max(my_rating) (players far below their
           peak tend to recover; at their peak tend to fall back)
      DONE volatility: stdev of rating changes between consecutive games
      TODO recent performance: Elo performance rating over the last 20 games
      DONE most common opening: share of games in the player's most frequent opening family
    """
    recent = history[-20:]
    current = history[-1]["my_rating"]
    recent_score = sum(features._score(r["result"]) for r in recent)
    recent_perf = features.performance_rating([r["opponent_rating"] for r in recent], recent_score)

    # Peak puzzle rating, but only if that peak happened before the cutoff — a peak set
    # during the forecast window is information from the future. NaN means "unknown";
    # sklearn's random forest handles NaN natively.
    puzzle_peak = stats.get("tactics", {}).get("highest", {})
    if puzzle_peak.get("date", float("inf")) < cutoff:
        puzzle_peak_rating = float(puzzle_peak["rating"])
    else:
        puzzle_peak_rating = float("nan")

    # Volatility: how much the rating jumps from one game to the next. (The spread of the
    # ratings themselves would mostly measure a trend: a steady climb from 1200 to 1500
    # would look "volatile" even though every game moved it by the usual ~8 points.)
    ratings = [r["my_rating"] for r in history]
    changes = [after - before for before, after in zip(ratings, ratings[1:])]
    volatility = float(statistics.stdev(changes)) if len(changes) >= 2 else float("nan")

    # Most common opening: the SHARE of games (with a recorded opening) in the player's
    # favourite one. A raw count would mostly measure how many games they've played.
    openings = collections.Counter(r["opening"] for r in history if r["opening"] is not None)
    if openings:
        most_common_opening_share = openings.most_common(1)[0][1] / sum(openings.values())
    else:
        most_common_opening_share = float("nan")  # no openings recorded; the model handles NaN

    return {
        "current_rating": float(current),
        "peak distance": float(current - max(r["my_rating"] for r in history)),
        "recent_perf_minus_current": float(recent_perf - current),
        "days_since_last_game": (cutoff - history[-1]["end_time"]) / DAY,
        "games_last_90_days": len([r for r in history if (cutoff - 90 * DAY) <= r["end_time"] < cutoff]),
        "games_last_30_days": len([r for r in history if (cutoff - 30 * DAY) <= r["end_time"] < cutoff]),
        "games_last_7_days": len([r for r in history if (cutoff - 7 * DAY) <= r["end_time"] < cutoff]),
        "volatility": volatility,
        "most common opening": most_common_opening_share,
    }


# ---------------------------------------------------------------------------
# Plumbing: sample construction, baseline, evaluation
# ---------------------------------------------------------------------------

def make_samples(
    games: list[dict], stats: dict, username: str, horizon_days: int, step_days: int, max_cutoffs: int
) -> list[dict]:
    """Build up to max_cutoffs samples for one player, walking cutoffs back from their latest data.

    The newest cutoff is (last game - horizon) so every window lies inside data we actually
    have; older cutoffs step back by step_days. Note the cache holds at most ~200 games per
    player, so "history" means "history we fetched", not their whole career.
    """
    records = [r for r in features.extract_own_game_records(games, username) if r["end_time"]]
    records.sort(key=lambda r: r["end_time"])
    if len(records) <= MIN_HISTORY:
        return []

    times = [r["end_time"] for r in records]
    horizon = horizon_days * DAY
    samples = []

    for k in range(max_cutoffs):
        cutoff = times[-1] - horizon - k * step_days * DAY
        history = [r for r in records if r["end_time"] < cutoff]
        if len(history) < MIN_HISTORY:
            break
        in_window = [r for r in records if cutoff <= r["end_time"] <= cutoff + horizon]

        current = history[-1]["my_rating"]
        future = in_window[-1]["my_rating"] if in_window else current

        row = forecast_features(history, cutoff, stats)
        row.update(
            username=username,
            cutoff=cutoff,
            current=current,
            future=future,
            games_in_window=len(in_window),
            # Not a feature (yours may change); used only to break results down by activity.
            prior_games_30d=sum(1 for r in history if r["end_time"] >= cutoff - 30 * DAY),
        )
        samples.append(row)

    return samples


def load_samples(horizon_days: int, step_days: int, max_cutoffs: int) -> pd.DataFrame:
    rows: list[dict] = []
    for games_path in sorted(RAW_DIR.glob("*/games.json")):
        games = json.loads(games_path.read_text())
        stats_path = games_path.with_name("stats.json")
        stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        rows.extend(make_samples(games, stats, games_path.parent.name, horizon_days, step_days, max_cutoffs))
    return pd.DataFrame(rows)


META_COLUMNS = ["username", "cutoff", "current", "future", "games_in_window", "prior_games_30d"]


def _new_model() -> HistGradientBoostingRegressor:
    # loss="absolute_error" because we're scored on MAE. Rating changes are mostly ~0 with
    # rare big swings; a squared-error model chases those swings and predicts movement for
    # everyone, which costs more MAE than it gains. Also handles NaN features natively.
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=200, learning_rate=0.03, min_samples_leaf=30, random_state=42
    )


def cv_predicted_change(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Out-of-fold predicted rating change for every sample, using only feature_cols."""
    X = df[feature_cols]
    change = (df["future"] - df["current"]).to_numpy()
    predicted = np.zeros(len(df))
    # GroupKFold by username: all of a player's samples land in the same fold, so the
    # model is never tested on a player it trained on.
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X, change, groups=df["username"]):
        model = _new_model().fit(X.iloc[train_idx], change[train_idx])
        predicted[test_idx] = model.predict(X.iloc[test_idx])
    return predicted


def ablation(df: pd.DataFrame, feature_cols: list[str], full_mae: float) -> None:
    """Drop-one-feature test: retrain without each feature and see how much MAE gets worse.

    This is the honest answer to "which features matter": a big positive number means the
    model really relies on that feature; ~0 means it's redundant; negative means the model
    is BETTER without it (it's adding noise — consider removing it).
    """
    current, future = df["current"].to_numpy(), df["future"].to_numpy()
    print("\ndrop-one ablation (MAE increase when the feature is removed; higher = more useful):")
    results = []
    for col in feature_cols:
        others = [c for c in feature_cols if c != col]
        mae = np.mean(np.abs(current + cv_predicted_change(df, others) - future))
        results.append((mae - full_mae, col))
    for delta, col in sorted(results, reverse=True):
        print(f"  {delta:+6.2f}  {col}")


def evaluate(df: pd.DataFrame, run_ablation: bool) -> None:
    feature_cols = [c for c in df.columns if c not in META_COLUMNS]
    X, current, future = df[feature_cols], df["current"].to_numpy(), df["future"].to_numpy()
    change = future - current
    predicted_change = cv_predicted_change(df, feature_cols)

    model_mae = np.mean(np.abs(current + predicted_change - future))
    no_change_mae = np.mean(np.abs(change))
    improvement = 100 * (no_change_mae - model_mae) / no_change_mae

    print(f"samples: {len(df)} from {df['username'].nunique()} players "
          f"({(df['games_in_window'] == 0).mean():.0%} had no games in the window)")
    print(f"features: {feature_cols}")
    print(f"\nbaseline MAE (no change): {no_change_mae:6.1f}")
    print(f"model MAE:                {model_mae:6.1f}   ({improvement:+.1f}% vs baseline)")

    # Where does the model help or hurt? Split by how active the player was in the window.
    df = df.assign(abs_err_model=np.abs(current + predicted_change - future), abs_err_base=np.abs(change))
    bands = pd.cut(df["games_in_window"], [-1, 0, 10, 50, 10_000], labels=["0", "1-10", "11-50", "50+"])
    print("\nby games played in window:")
    print(df.groupby(bands, observed=True)[["abs_err_base", "abs_err_model"]]
          .agg(["count", "mean"]).round(1).iloc[:, [0, 1, 3]]
          .set_axis(["n", "baseline", "model"], axis=1).to_string())

    if run_ablation:
        ablation(df, feature_cols, model_mae)


# ---------------------------------------------------------------------------
# Range model: conformalized quantile regression (CQR)
# ---------------------------------------------------------------------------

def _quantile_model(quantile: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=200, learning_rate=0.03, min_samples_leaf=30, random_state=42
    )


def fit_range_model(X: pd.DataFrame, change: np.ndarray, groups: pd.Series, coverage: float) -> dict:
    """Fit a calibrated range for rating change that should contain `coverage` of outcomes.

    Two steps:
      1. Quantile models predict the low/high ends (e.g. 10th and 90th percentile for 80%).
         On their own these are overconfident: they contained only ~69% of outcomes when
         asked for 80%, because they're fit to the same players they learned from.
      2. Calibration: hold out 25% of players, measure how far outside the raw range their
         real outcomes fell, and widen every range by the amount that makes exactly
         `coverage` of held-out outcomes fit. (If the raw ranges were too wide, the margin
         is negative and they shrink.) This guarantees the coverage on new players,
         assuming they resemble the training players.
    """
    alpha = 1 - coverage
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    fit_idx, cal_idx = next(split.split(X, change, groups))

    low = _quantile_model(alpha / 2).fit(X.iloc[fit_idx], change[fit_idx])
    high = _quantile_model(1 - alpha / 2).fit(X.iloc[fit_idx], change[fit_idx])

    y_cal = change[cal_idx]
    # How far each held-out outcome fell outside its raw range (negative = inside).
    misses = np.maximum(low.predict(X.iloc[cal_idx]) - y_cal, y_cal - high.predict(X.iloc[cal_idx]))
    n = len(misses)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)  # finite-sample correction
    margin = float(np.quantile(misses, level, method="higher"))

    return {"low": low, "high": high, "margin": margin, "coverage": coverage, "feature_cols": list(X.columns)}


def predict_range(range_model: dict, X: pd.DataFrame, calibrated: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Predicted (low, high) rating CHANGE. Add the player's current rating for rating terms."""
    X = X[range_model["feature_cols"]]
    margin = range_model["margin"] if calibrated else 0.0
    low = range_model["low"].predict(X) - margin
    high = range_model["high"].predict(X) + margin
    # The two quantile models are fit separately, so on rare inputs they can cross.
    return np.minimum(low, high), np.maximum(low, high)


def evaluate_range(df: pd.DataFrame, coverage: float) -> None:
    feature_cols = [c for c in df.columns if c not in META_COLUMNS]
    X, groups = df[feature_cols], df["username"]
    change = (df["future"] - df["current"]).to_numpy()
    n = len(df)
    raw_low, raw_high, low, high = (np.zeros(n) for _ in range(4))
    flat_low, flat_high = np.zeros(n), np.zeros(n)

    # Outer GroupKFold: every range is scored on players the model never saw.
    for train_idx, test_idx in GroupKFold(n_splits=5).split(X, change, groups=groups):
        m = fit_range_model(X.iloc[train_idx], change[train_idx], groups.iloc[train_idx], coverage)
        raw_low[test_idx], raw_high[test_idx] = predict_range(m, X.iloc[test_idx], calibrated=False)
        low[test_idx], high[test_idx] = predict_range(m, X.iloc[test_idx])
        # Comparison: one range for everyone, from the training players' outcomes.
        a, b = np.quantile(change[train_idx], [(1 - coverage) / 2, 1 - (1 - coverage) / 2])
        flat_low[test_idx], flat_high[test_idx] = a, b

    def summary(lo, hi):
        inside = (change >= lo) & (change <= hi)
        return inside, hi - lo

    print(f"samples: {n} from {groups.nunique()} players   target coverage: {coverage:.0%}")
    print(f"features: {feature_cols}\n")
    print(f"{'':28s}{'contained':>10s}{'avg width':>11s}")
    for name, (lo, hi) in {
        "same range for everyone": (flat_low, flat_high),
        "per-player, uncalibrated": (raw_low, raw_high),
        "per-player, calibrated": (low, high),
    }.items():
        inside, width = summary(lo, hi)
        print(f"{name:28s}{inside.mean():>10.0%}{width.mean():>8.0f} pts")

    inside, width = summary(low, high)
    bands = pd.cut(df["prior_games_30d"], [-1, 0, 10, 30, 10_000], labels=["0", "1-10", "11-30", "31+"])
    table = (pd.DataFrame({"contained": inside, "avg_width": width})
             .groupby(bands, observed=True)
             .agg(n=("contained", "size"), contained=("contained", "mean"), avg_width=("avg_width", "mean")))
    table.index.name = "games in prior 30 days"
    print("\ncalibrated, by how much the player had been playing:")
    print(table.round(2).to_string())
    print("(coverage is only guaranteed overall; per-group numbers can drift, and small groups are noisy)")

    # What a player would see, for a few examples.
    print("\nexamples (calibrated, out-of-fold):")
    for i in df.sort_values("prior_games_30d").index[:: max(1, n // 4)][:4]:
        r = df.loc[i]
        print(f"  {r['username']:<20s} played {int(r['prior_games_30d']):3d} games last 30d  "
              f"rating {int(r['current'])}  normal range {int(r['current'] + low[i])}-{int(r['current'] + high[i])}  "
              f"actual {int(r['future'])}  {'inside' if inside[i] else 'OUTSIDE'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a future-rating forecaster on cached data.")
    parser.add_argument("--horizon", type=int, default=30, help="days ahead to forecast")
    parser.add_argument("--step", type=int, default=30, help="days between a player's cutoffs")
    parser.add_argument("--max-cutoffs", type=int, default=3, help="max samples per player")
    parser.add_argument("--ablation", action="store_true", help="also run the drop-one-feature test")
    parser.add_argument("--range", action="store_true", help="evaluate the calibrated range model instead")
    parser.add_argument("--coverage", type=float, default=0.8, help="share of outcomes the range should contain")
    parser.add_argument("--save", action="store_true", help="with --range: fit on all data and save the model")
    args = parser.parse_args()

    df = load_samples(args.horizon, args.step, args.max_cutoffs)
    if df.empty:
        raise SystemExit("No samples — is data/raw/ populated? Run train.py first.")
    if not args.range:
        evaluate(df, args.ablation)
        return

    evaluate_range(df, args.coverage)
    if args.save:
        feature_cols = [c for c in df.columns if c not in META_COLUMNS]
        change = (df["future"] - df["current"]).to_numpy()
        range_model = fit_range_model(df[feature_cols], change, df["username"], args.coverage)
        range_model["horizon_days"] = args.horizon
        RANGE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(range_model, RANGE_MODEL_PATH, compress=3)
        print(f"\nsaved range model to {RANGE_MODEL_PATH} (calibration margin {range_model['margin']:+.1f} pts)")


if __name__ == "__main__":
    main()
