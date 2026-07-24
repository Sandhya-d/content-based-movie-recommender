"""
Data loading for the content-based movie recommendation engine.

Only movies.csv and tags.csv are loaded in full — both are small
(86K movies, 2.3M tags). ratings.csv is intentionally NOT loaded in
full: at 33.8M rows / ~900MB it's needed only to look up one specific
user's own rating history on demand, so it's streamed in chunks
(see get_user_ratings below) rather than held in memory as a whole.
This is one of the practical advantages of content-based filtering —
it doesn't require the full collaborative ratings matrix at all.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_movies(path: Path) -> pd.DataFrame:
    """Load movies.csv (movieId, title, genres)."""
    movies = pd.read_csv(path)
    movies["genres_clean"] = movies["genres"].apply(
        lambda g: "" if g == "(no genres listed)" else g.replace("|", " ")
    )
    return movies


def load_tags(path: Path) -> pd.DataFrame:
    """Load tags.csv (userId, movieId, tag, timestamp)."""
    return pd.read_csv(path, usecols=["userId", "movieId", "tag"])


def build_content_soup(movies: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """
    Combine each movie's genres with all user-submitted tags into one
    "content soup" string per movie — the text TF-IDF will be fit on.
    Movies with no tags simply use genres alone.
    """
    tags_per_movie = (
        tags.dropna(subset=["tag"])
        .groupby("movieId")["tag"]
        .apply(lambda vals: " ".join(str(v) for v in vals))
    )
    movies = movies.merge(
        tags_per_movie.rename("tags_text"), on="movieId", how="left"
    )
    movies["tags_text"] = movies["tags_text"].fillna("")
    movies["content_soup"] = (movies["genres_clean"] + " " + movies["tags_text"]).str.strip()
    return movies


def get_user_ratings(ratings_path: Path, user_id: int, chunksize: int = 2_000_000) -> pd.DataFrame:
    """
    Stream ratings.csv in chunks and collect only the rows for one
    specific user, without ever holding the full 33.8M-row file in
    memory. A single user typically has anywhere from a handful to a
    few thousand ratings, so the result is always small.
    """
    matches = []
    for chunk in pd.read_csv(
        ratings_path, usecols=["userId", "movieId", "rating"], chunksize=chunksize
    ):
        matches.append(chunk[chunk["userId"] == user_id])
    return pd.concat(matches, ignore_index=True) if matches else pd.DataFrame(
        columns=["userId", "movieId", "rating"]
    )


def get_ratings_for_users(ratings_path: Path, user_ids: set[int], chunksize: int = 2_000_000) -> pd.DataFrame:
    """
    Like get_user_ratings, but collects rows for a whole set of users in
    a single pass through the file — used for evaluation, where
    re-scanning the 900MB ratings file once per user would be far too
    slow (33.8M rows x N users).
    """
    matches = []
    for chunk in pd.read_csv(
        ratings_path, usecols=["userId", "movieId", "rating"], chunksize=chunksize
    ):
        subset = chunk[chunk["userId"].isin(user_ids)]
        if not subset.empty:
            matches.append(subset)
    return pd.concat(matches, ignore_index=True) if matches else pd.DataFrame(
        columns=["userId", "movieId", "rating"]
    )


def sample_user_ids(ratings_path: Path, n_users: int, chunksize: int = 2_000_000, random_state: int = 42) -> list[int]:
    """
    Efficiently sample N distinct user IDs by scanning only the userId
    column across chunks, without loading movieId/rating/timestamp.
    """
    seen_ids = set()
    for chunk in pd.read_csv(ratings_path, usecols=["userId"], chunksize=chunksize):
        seen_ids.update(chunk["userId"].unique().tolist())
        if len(seen_ids) > 50_000:  # enough of a pool to sample from; stop scanning early
            break
    import random
    rng = random.Random(random_state)
    return rng.sample(sorted(seen_ids), min(n_users, len(seen_ids)))
