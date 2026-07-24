"""
Content-Based Movie Recommender.

Recommends movies based on similarity between movie *attributes*
(genres + user-submitted tags) rather than other users' behavior —
the key distinction from collaborative filtering. Two query modes:

  1. similar_movies(movie_title, top_n)
       "Movies similar to X" — nearest neighbors in TF-IDF space
       built from genres + tags.

  2. recommend_for_user(user_id, ratings_path, top_n)
       "Movies this user is likely to enjoy" — builds a content
       *profile* from the movies this specific user rated highly
       (their own history only, never other users' data), then finds
       the movies most similar to that profile.

Why TF-IDF + Nearest Neighbors instead of a full similarity matrix
--------------------------------------------------------------------
There are 86,537 movies. A full pairwise similarity matrix would be
86,537 x 86,537 ≈ 7.5 billion entries — tens of gigabytes, completely
impractical. Instead, `NearestNeighbors` with cosine distance computes
similarity to a single query vector on demand, which is fast and uses
almost no extra memory regardless of catalog size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from data_loader import get_user_ratings


class ContentBasedRecommender:
    def __init__(self):
        self.movies: pd.DataFrame | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.nn_model: NearestNeighbors | None = None
        self.movie_id_to_row: dict[int, int] = {}
        self.row_to_movie_id: dict[int, int] = {}

    # ----------------------------------------------------------------
    def fit(self, movies_with_soup: pd.DataFrame) -> "ContentBasedRecommender":
        self.movies = movies_with_soup.reset_index(drop=True)

        self.vectorizer = TfidfVectorizer(
            token_pattern=r"[a-zA-Z0-9\-]+", min_df=2, max_features=50_000
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.movies["content_soup"])

        self.movie_id_to_row = {mid: i for i, mid in enumerate(self.movies["movieId"])}
        self.row_to_movie_id = {i: mid for mid, i in self.movie_id_to_row.items()}

        self.nn_model = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn_model.fit(self.tfidf_matrix)

        return self

    # ----------------------------------------------------------------
    def similar_movies(self, movie_title: str, top_n: int = 10) -> pd.DataFrame:
        """Return the top-N movies most similar to the given title by content."""
        matches = self.movies[self.movies["title"].str.contains(movie_title, case=False, regex=False)]
        if matches.empty:
            raise ValueError(f"No movie found matching '{movie_title}'.")
        row = matches.index[0]

        distances, indices = self.nn_model.kneighbors(
            self.tfidf_matrix[row], n_neighbors=top_n + 1
        )
        result_rows = [i for i in indices[0] if i != row][:top_n]
        result_distances = [d for i, d in zip(indices[0], distances[0]) if i != row][:top_n]

        result = self.movies.iloc[result_rows][["movieId", "title", "genres"]].copy()
        result["similarity"] = 1 - np.array(result_distances)
        return result.reset_index(drop=True)

    # ----------------------------------------------------------------
    def recommend_for_user(
        self,
        user_id: int,
        ratings_path: Path,
        top_n: int = 10,
        min_rating: float = 4.0,
    ) -> pd.DataFrame:
        """
        Build a content profile from movies this user rated >= min_rating
        (their own history only — no other users' data is used, which
        is what keeps this content-based rather than collaborative),
        then recommend the most similar unrated movies to that profile.
        """
        user_ratings = get_user_ratings(ratings_path, user_id)
        if user_ratings.empty:
            raise ValueError(f"user_id {user_id} has no ratings in {ratings_path}.")

        liked = user_ratings[user_ratings["rating"] >= min_rating]
        if liked.empty:
            raise ValueError(
                f"user_id {user_id} has no ratings >= {min_rating}; cannot build a content profile."
            )

        liked_rows = [self.movie_id_to_row[m] for m in liked["movieId"] if m in self.movie_id_to_row]
        if not liked_rows:
            raise ValueError(f"None of user {user_id}'s liked movies are in the content catalog.")

        # Rating-weighted average TF-IDF vector across the user's liked movies.
        weights = liked.set_index("movieId").loc[
            [self.row_to_movie_id[r] for r in liked_rows], "rating"
        ].values
        profile_vector = np.asarray(
            self.tfidf_matrix[liked_rows].multiply(weights.reshape(-1, 1)).mean(axis=0)
        )

        distances, indices = self.nn_model.kneighbors(profile_vector, n_neighbors=top_n + len(liked_rows))

        already_rated_ids = set(user_ratings["movieId"])
        recommendations = []
        for idx, dist in zip(indices[0], distances[0]):
            movie_id = self.row_to_movie_id[idx]
            if movie_id in already_rated_ids:
                continue
            recommendations.append((movie_id, 1 - dist))
            if len(recommendations) == top_n:
                break

        rec_ids = [r[0] for r in recommendations]
        rec_scores = [r[1] for r in recommendations]
        result = self.movies.set_index("movieId").loc[rec_ids][["title", "genres"]].copy()
        result["profile_similarity"] = rec_scores
        return result.reset_index().rename(columns={"movieId": "movie_id"})
