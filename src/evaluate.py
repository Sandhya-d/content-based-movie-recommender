"""
Evaluation for the content-based recommender.

Why Precision@K / Recall@K instead of RMSE/MAE
-------------------------------------------------
RMSE/MAE evaluate *rating prediction accuracy* — but this content-based
model doesn't predict ratings at all; it ranks movies by similarity to
a user's profile. The natural fit here is ranking quality: Precision@K
and Recall@K, which directly measure "of the movies we'd recommend, how
many does the user actually like?" This is also the metric pairing the
task description explicitly allows as an alternative to RMSE/MAE.

Evaluation protocol (leave-some-out per user)
------------------------------------------------
For each sampled user: hold out a portion of their highly-rated movies,
rebuild their profile from the *remaining* liked movies only, then
check whether the held-out movies appear in the top-K recommendations
built from that reduced profile.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from recommender import ContentBasedRecommender


def leave_some_out_split(
    user_ratings: pd.DataFrame, min_rating: float = 4.0, holdout_frac: float = 0.3, random_state: int = 42
) -> dict[int, tuple[set[int], set[int]]]:
    """
    For each user, split their liked (>= min_rating) movies into a
    "profile" set (used to build recommendations) and a "held-out" set
    (used to check whether recommendations found them). Users with
    fewer than 4 liked movies are skipped — too little signal to
    meaningfully evaluate.
    """
    rng = random.Random(random_state)
    splits = {}
    liked = user_ratings[user_ratings["rating"] >= min_rating]

    for user_id, group in liked.groupby("userId"):
        movie_ids = group["movieId"].tolist()
        if len(movie_ids) < 4:
            continue
        rng.shuffle(movie_ids)
        n_holdout = max(1, int(len(movie_ids) * holdout_frac))
        held_out = set(movie_ids[:n_holdout])
        profile_ids = set(movie_ids[n_holdout:])
        splits[user_id] = (profile_ids, held_out)

    return splits


def evaluate_content_based(
    model: ContentBasedRecommender,
    all_user_ratings: pd.DataFrame,
    k: int = 10,
    min_rating: float = 4.0,
    holdout_frac: float = 0.3,
) -> dict:
    """
    Run the leave-some-out evaluation across all users present in
    all_user_ratings and return averaged Precision@K / Recall@K.
    """
    splits = leave_some_out_split(all_user_ratings, min_rating, holdout_frac)

    precisions, recalls = [], []
    for user_id, (profile_ids, held_out_ids) in splits.items():
        profile_rows = [model.movie_id_to_row[m] for m in profile_ids if m in model.movie_id_to_row]
        if not profile_rows:
            continue

        profile_vector = np.asarray(model.tfidf_matrix[profile_rows].mean(axis=0))
        distances, indices = model.nn_model.kneighbors(profile_vector, n_neighbors=k + len(profile_rows))

        already_seen = profile_ids  # exclude profile movies themselves from recs
        recommended_ids = []
        for idx, _dist in zip(indices[0], distances[0]):
            movie_id = model.row_to_movie_id[idx]
            if movie_id in already_seen:
                continue
            recommended_ids.append(movie_id)
            if len(recommended_ids) == k:
                break

        hits = len(set(recommended_ids) & held_out_ids)
        precisions.append(hits / k)
        recalls.append(hits / len(held_out_ids))

    return {
        "precision_at_k": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "k": k,
        "min_rating": min_rating,
        "holdout_frac": holdout_frac,
        "n_users_evaluated": len(precisions),
    }
