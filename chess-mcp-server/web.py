"""Website: enter a chess.com username, get a rating prediction.

Run locally:
    .venv/bin/streamlit run web.py
"""

from __future__ import annotations

import streamlit as st

import predictor
from predictor import PredictionError

st.set_page_config(page_title="Chess Rating Predictor", page_icon="♟️", layout="centered")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=1000)
def cached_predict(username: str) -> dict:
    # Only successful results are cached (Streamlit never caches exceptions), so a
    # temporary chess.com outage isn't remembered for an hour. Repeat lookups of the
    # same player within the hour are instant and don't hit chess.com again.
    return predictor.predict(username)


st.title("♟️ Chess Rating Predictor")
st.write(
    "Enter a chess.com username to see how strong your recent **rapid** games say you are, "
    "and the rating range to beat over the next 30 days."
)

with st.form("lookup"):
    raw_username = st.text_input("chess.com username", placeholder="e.g. hikaru")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    try:
        username = predictor.normalize_username(raw_username)
        with st.spinner(f"Fetching {username}'s games from chess.com…"):
            result = cached_predict(username)
    except PredictionError as exc:
        st.error(str(exc))
        st.stop()

    current = result["current_rating"]
    strength = result["estimated_strength"]
    gap = strength - current
    profile_url = f"https://www.chess.com/member/{result['username']}"

    st.subheader(f"[{result['username']}]({profile_url})")

    # --- Playing strength -------------------------------------------------
    left, right = st.columns(2)
    left.metric("Current rapid rating", current)
    right.metric(
        "Playing strength",
        strength,
        delta=f"{gap:+d} vs rating" if gap else "matches rating",
        delta_color="normal" if gap else "off",
    )

    mae = result.get("strength_model_mae")
    typical_error = f" It's typically within about ±{round(mae)} points." if mae else ""
    st.caption(
        f"Playing strength is estimated only from the results of your last {result['games_used']} "
        "rated rapid games and your opponents' ratings — the model never sees your own rating."
        + typical_error
    )

    # --- 30-day target ----------------------------------------------------
    st.divider()
    forecast = result["forecast"]
    if forecast is None:
        st.info("Not enough recent rapid games to forecast the next 30 days.")
    else:
        low, high = forecast["low"], forecast["high"]
        days, coverage = forecast["horizon_days"], round(forecast["coverage"] * 100)

        st.subheader(f"Next {days} days")
        c1, c2, c3 = st.columns(3)
        c1.metric("Low end", low)
        c2.metric("Expected", current)
        c3.metric("🎯 Target to beat", high)

        st.write(
            f"If you keep playing the way you have been, your rating will most likely end the "
            f"next {days} days between **{low}** and **{high}** ({coverage}% of months like yours do)."
        )
        st.success(
            f"**Finish above {high}** and that's very likely real improvement, not just a lucky month."
        )
        st.caption(
            "Ratings move a lot from game-to-game luck, so the range shows normal ups and downs. "
            "Playing more games widens it in both directions — only playing better moves you above it."
        )

st.divider()
st.caption(
    "Rapid games only. Data from chess.com's public API, refreshed at most once an hour per player. "
    "Not affiliated with chess.com."
)
